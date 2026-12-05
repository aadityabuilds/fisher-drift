"""Model loading, flat-parameter indexing, delta checkpoints, and LoRA adapters."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_STUDENT = "Qwen/Qwen3-1.7B"
DEFAULT_TEACHER = "Qwen/Qwen3-4B-Instruct-2507"
LORA_PROJECTIONS = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
}


class FlatParams:
    """Maps a model's unique trainable parameters onto a single 1D coordinate axis."""

    def __init__(self, model: nn.Module) -> None:
        self.params: list[nn.Parameter] = []
        self.offsets: list[int] = []
        self.names: list[str] = []
        seen: set[int] = set()
        offset = 0
        for name, param in model.named_parameters():
            if id(param) in seen or not param.requires_grad:
                continue
            seen.add(id(param))
            self.params.append(param)
            self.names.append(name)
            self.offsets.append(offset)
            offset += param.numel()
        self.numel = offset

    def add_grads_to(self, buf: torch.Tensor, square: bool = False, scale: float = 1.0) -> None:
        """Accumulate gradients (or squared gradients) into a flat float32 buffer."""
        for param, off in zip(self.params, self.offsets):
            if param.grad is None:
                continue
            g = param.grad.reshape(-1)
            if square:
                buf[off : off + g.numel()].addcmul_(g, g, value=scale)
            else:
                buf[off : off + g.numel()].add_(g, alpha=scale)

    def zero_grads(self) -> None:
        for param in self.params:
            param.grad = None

    def segments(self) -> list[tuple[str, int, int]]:
        """Return (name, start, end) intervals for every parameter tensor."""
        return [
            (name, off, off + param.numel())
            for name, off, param in zip(self.names, self.offsets, self.params)
        ]


def load_tokenizer(model_name: str = DEFAULT_STUDENT):
    """Load the HuggingFace tokenizer for the student or teacher model."""
    return AutoTokenizer.from_pretrained(model_name)


def load_model(
    model_name: str = DEFAULT_STUDENT,
    delta_path: str | Path | None = None,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device | None = None,
) -> AutoModelForCausalLM:
    """Load base weights and optionally add a flat float32 parameter delta in-place."""
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    if delta_path is not None and str(delta_path):
        apply_delta(model, Path(delta_path))
    if device is not None:
        model = model.to(device)
    return model


@torch.no_grad()
def apply_delta(model: nn.Module, delta_path: Path) -> None:
    """Add a saved flat float32 parameter delta to `model` in-place."""
    flat = FlatParams(model)
    expected_bytes = flat.numel * 4
    actual_bytes = delta_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"Delta {delta_path} has {actual_bytes} bytes; expected {expected_bytes}"
        )
    delta = np.memmap(delta_path, dtype=np.float32, mode="r", shape=(flat.numel,))
    for param, off in zip(flat.params, flat.offsets):
        chunk = torch.from_numpy(np.array(delta[off : off + param.numel()], copy=True))
        param.add_(chunk.view_as(param).to(device=param.device, dtype=param.dtype))


@torch.no_grad()
def save_delta(
    out_path: Path,
    flat: FlatParams,
    reference_flat: FlatParams | None = None,
    adapters: dict[int, "LowRankUpdate"] | None = None,
) -> None:
    """Save parameter update (trained - reference, or merged LoRA B @ A) as flat float32."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if reference_flat is not None and flat.names != reference_flat.names:
        raise ValueError("Trained and reference model parameter layouts differ.")
    rows = np.memmap(out_path, dtype=np.float32, mode="w+", shape=(flat.numel,))
    adapters = adapters or {}
    for idx, (param, off) in enumerate(zip(flat.params, flat.offsets)):
        target = rows[off : off + param.numel()]
        if reference_flat is not None:
            diff = param.detach() - reference_flat.params[idx].detach()
        elif id(param) in adapters:
            adapter = adapters[id(param)]
            diff = adapter.b.weight @ adapter.a.weight
        else:
            target[:] = 0.0
            continue
        target[:] = diff.float().cpu().reshape(-1).numpy()
    rows.flush()


def verify_delta(
    delta_path: Path,
    expected_numel: int,
    mask_indices: np.ndarray | None = None,
) -> str:
    """Verify a delta file is finite, nonzero, and zero outside `mask_indices`; return SHA-256."""
    if delta_path.stat().st_size != expected_numel * 4:
        raise ValueError(f"{delta_path} has unexpected size.")
    data = np.memmap(delta_path, dtype=np.float32, mode="r", shape=(expected_numel,))
    sha = hashlib.sha256()
    nonzero = 0
    block_size = 2**21
    for off in range(0, expected_numel, block_size):
        block = data[off : off + block_size]
        if not np.isfinite(block).all():
            raise ValueError(f"Non-finite value in {delta_path} near offset {off}")
        count = int(np.count_nonzero(block))
        if mask_indices is not None:
            i = int(np.searchsorted(mask_indices, off, side="left"))
            j = int(np.searchsorted(mask_indices, off + len(block), side="left"))
            if int(np.count_nonzero(block[mask_indices[i:j] - off])) != count:
                raise ValueError(f"Frozen coordinates modified in {delta_path} near offset {off}")
        sha.update(block.tobytes())
        nonzero += count
    if nonzero == 0:
        raise ValueError(f"{delta_path} contains all zeros.")
    return sha.hexdigest()


def export_checkpoint(
    model_name: str,
    delta_path: Path | None,
    export_dir: Path,
) -> Path:
    """Materialize a bf16 HuggingFace checkpoint directory for fast vLLM generation."""
    export_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(model_name, delta_path=delta_path, dtype=torch.bfloat16)
    model.save_pretrained(export_dir)
    load_tokenizer(model_name).save_pretrained(export_dir)
    del model
    return export_dir


class LowRankUpdate(nn.Module):
    """Rank-r LoRA side-branch with alpha=r, zero-initialized B, and no dropout."""

    def __init__(self, projection: nn.Linear, rank: int) -> None:
        super().__init__()
        self.a = nn.Linear(
            projection.in_features, rank, bias=False, device=projection.weight.device
        )
        self.b = nn.Linear(
            rank, projection.out_features, bias=False, device=projection.weight.device
        )
        nn.init.zeros_(self.b.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.b(self.a(inputs))


def _add_adapter_hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
    return output + module.lora_update(inputs[0])


def install_lora_adapters(model: nn.Module, rank: int = 64) -> dict[int, LowRankUpdate]:
    """Freeze base weights and attach rank-r LoRA branches to all attention & MLP projections."""
    projections = [
        (name, mod)
        for name, mod in model.named_modules()
        if name.split(".")[-1] in LORA_PROJECTIONS
    ]
    n_layers = model.config.num_hidden_layers
    for proj in LORA_PROJECTIONS:
        if sum(name.endswith("." + proj) for name, _ in projections) != n_layers:
            raise ValueError(f"Expected one {proj} per transformer layer ({n_layers}).")
    model.requires_grad_(False)
    adapters: dict[int, LowRankUpdate] = {}
    for name, module in projections:
        if not isinstance(module, nn.Linear):
            raise ValueError(f"Unsupported non-linear projection: {name}")
        update = LowRankUpdate(module, rank)
        module.add_module("lora_update", update)
        module.register_forward_hook(_add_adapter_hook)
        adapters[id(module.weight)] = update
    return adapters


def microbatches(lengths: Sequence[int], token_budget: int) -> list[list[int]]:
    """Pack sequence indices into length-sorted microbatches bounded by `token_budget`."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i], reverse=True)
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_max = 0
    for idx in order:
        seq_len = lengths[idx]
        next_max = max(cur_max, seq_len)
        if cur and next_max * (len(cur) + 1) > token_budget:
            batches.append(cur)
            cur = [idx]
            cur_max = seq_len
        else:
            cur.append(idx)
            cur_max = next_max
    if cur:
        batches.append(cur)
    return batches


def batch_sequences(
    seqs: Sequence[tuple[Sequence[int], Sequence[int]]],
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad (prompt_ids, response_ids) pairs into (input_ids, attention_mask)."""
    max_len = max(len(p) + len(r) for p, r in seqs)
    ids = torch.zeros((len(seqs), max_len), dtype=torch.long)
    att = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for b, (p, r) in enumerate(seqs):
        full = list(p) + list(r)
        ids[b, : len(full)] = torch.tensor(full, dtype=torch.long)
        att[b, : len(full)] = 1
    return ids.to(device), att.to(device)


def response_logprobs(
    model: nn.Module,
    seqs: Sequence[tuple[Sequence[int], Sequence[int]]],
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Compute per-token log-probabilities for all response tokens in `seqs`."""
    dev = device or next(model.parameters()).device
    ids, att = batch_sequences(seqs, dev)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
        logits = model(input_ids=ids, attention_mask=att).logits
    pieces: list[torch.Tensor] = []
    for b, (p, r) in enumerate(seqs):
        if not r:
            continue
        start = len(p) - 1
        end = start + len(r)
        row_lp = torch.log_softmax(logits[b, start:end].float(), dim=-1)
        tok = torch.tensor(r, dtype=torch.long, device=dev)
        pieces.append(row_lp.gather(1, tok[:, None]).squeeze(1))
    return torch.cat(pieces) if pieces else torch.zeros(0, device=dev)
