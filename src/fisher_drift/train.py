"""Unified post-training runner: masked SFT, full SFT, LoRA, KL replay, and OPD."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from fisher_drift.eval.kl import exact_kl_rows, response_rows
from fisher_drift.modeling import (
    DEFAULT_STUDENT,
    FlatParams,
    batch_sequences,
    install_lora_adapters,
    load_model,
    microbatches,
    response_logprobs,
    save_delta,
    verify_delta,
)


@dataclass
class TrainConfig:
    method: str  # masked_sft | full_sft | lora | replay | opd
    lr: float
    seed: int = 0
    student_model: str = DEFAULT_STUDENT
    teacher_model: str = "Qwen/Qwen3-4B-Instruct-2507"
    updates: int = 20
    batch_size: int = 512
    token_budget: int = 8192
    grad_clip: float = 1.0
    mask_path: str | None = None
    lora_rank: int = 64
    replay_weight: float = 20.0
    replay_token_budget: int = 1024


def _replay_backward(
    model: torch.nn.Module,
    reference: torch.nn.Module,
    contexts: Sequence[tuple[Sequence[int], Sequence[int]]],
    weight: float,
    token_budget: int,
    device: str | torch.device,
) -> float:
    """Backpropagate weight * mean-response-token KL(pi_0 || pi_theta) on chat contexts."""
    total_tokens = sum(len(resp) for _, resp in contexts)
    if total_tokens == 0:
        raise ValueError("Replay batch has zero response tokens.")
    kl_sum = 0.0
    for mb in microbatches([len(p) + len(r) for p, r in contexts], token_budget):
        batch = [contexts[i] for i in mb]
        ids, att = batch_sequences(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
            with torch.no_grad():
                ref_logits = reference(input_ids=ids, attention_mask=att).logits
            cur_logits = model(input_ids=ids, attention_mask=att).logits
        ref_rows = response_rows(ref_logits, batch)
        cur_rows = response_rows(cur_logits, batch)
        loss_tok = sum(
            checkpoint(exact_kl_rows, z0, z1, 128, use_reentrant=False).sum()
            for z0, z1 in zip(ref_rows, cur_rows)
        )
        (weight * loss_tok / total_tokens).backward()
        kl_sum += float(loss_tok.detach().item())
        del loss_tok, ref_rows, cur_rows, ref_logits, cur_logits
    return kl_sum / total_tokens


def train_sft(
    cfg: TrainConfig,
    train_sequences: Sequence[tuple[Sequence[int], Sequence[int]]],
    out_delta: Path,
    out_log: Path,
    replay_contexts: Sequence[tuple[Sequence[int], Sequence[int]]] | None = None,
    device: str = "cuda",
) -> dict:
    """Run 20-step AdamW SFT (masked, full, LoRA, or KL-replay) and save a flat float32 delta."""
    torch.manual_seed(cfg.seed)
    model = load_model(cfg.student_model, dtype=torch.float32, device=device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    flat = FlatParams(model)

    mask_indices: np.ndarray | None = None
    param_masks: list[torch.Tensor] | None = None
    adapters = None
    reference = None
    reference_flat = None

    if cfg.method == "masked_sft":
        if not cfg.mask_path:
            raise ValueError("masked_sft requires mask_path.")
        mask_indices = np.sort(np.load(cfg.mask_path).astype(np.int64))
        sel = torch.zeros(flat.numel, dtype=torch.bool, device=device)
        sel[torch.from_numpy(mask_indices).to(device)] = True
        param_masks = [sel[o : o + p.numel()].view_as(p) for p, o in zip(flat.params, flat.offsets)]
        reference_flat = FlatParams(load_model(cfg.student_model, dtype=torch.float32))
    elif cfg.method == "full_sft":
        reference_flat = FlatParams(load_model(cfg.student_model, dtype=torch.float32))
    elif cfg.method == "lora":
        adapters = install_lora_adapters(model, rank=cfg.lora_rank)
    elif cfg.method == "replay":
        if not replay_contexts:
            raise ValueError("replay requires chat replay_contexts.")
        reference = load_model(cfg.student_model, dtype=torch.float32, device=device).eval()
        reference.requires_grad_(False)
        reference_flat = FlatParams(reference)
    else:
        raise ValueError(f"Unsupported SFT method: {cfg.method}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=cfg.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        fused=(device == "cuda"),
    )

    order = list(range(len(train_sequences)))
    random.Random(cfg.seed).shuffle(order)
    per_update = min(cfg.batch_size, len(order) // cfg.updates)
    replay_list = list(replay_contexts) if replay_contexts else []
    if replay_list:
        random.Random(78151 + cfg.seed).shuffle(replay_list)

    history = []
    for step in range(cfg.updates):
        t0 = time.monotonic()
        step_ids = order[step * per_update : (step + 1) * per_update]
        seqs = [train_sequences[i] for i in step_ids]
        n_tok = sum(len(r) for _, r in seqs)
        nll = 0.0

        for mb in microbatches([len(p) + len(r) for p, r in seqs], cfg.token_budget):
            lp = response_logprobs(model, [seqs[i] for i in mb], device=device)
            loss = -lp.sum() / n_tok
            loss.backward()
            nll += float(loss.detach().item())
            del lp, loss

        record: dict = {
            "step": step + 1,
            "n_seqs": len(seqs),
            "n_tok": n_tok,
            "nll_tok": nll,
        }

        if cfg.method == "replay":
            a = len(replay_list) * step // cfg.updates
            b = len(replay_list) * (step + 1) // cfg.updates
            record["replay_kl"] = _replay_backward(
                model, reference, replay_list[a:b], cfg.replay_weight, cfg.replay_token_budget, device
            )

        if param_masks is not None:
            for p, mk in zip(flat.params, param_masks):
                if p.grad is not None:
                    p.grad.mul_(mk)

        gnorm = torch.nn.utils.clip_grad_norm_(
            trainable, cfg.grad_clip, error_if_nonfinite=True
        ).item()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        record["grad_norm"] = float(gnorm)
        record["seconds"] = round(time.monotonic() - t0, 2)
        history.append(record)

    save_delta(out_delta, flat, reference_flat=reference_flat, adapters=adapters)
    sha256 = verify_delta(out_delta, flat.numel, mask_indices=mask_indices)
    summary = {
        "config": asdict(cfg),
        "n_params": flat.numel,
        "trainable_params": int(mask_indices.size) if mask_indices is not None else sum(p.numel() for p in trainable),
        "delta_sha256": sha256,
        "history": history,
    }
    out_log.parent.mkdir(parents=True, exist_ok=True)
    with open(out_log, "w") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def train_opd_masked(
    cfg: TrainConfig,
    prompts_and_samples: Sequence[tuple[Sequence[int], Sequence[int]]],
    out_delta: Path,
    out_log: Path,
    device: str = "cuda",
) -> dict:
    """Masked on-policy distillation (token-level reverse KL to teacher; Appendix B.3)."""
    if not cfg.mask_path:
        raise ValueError("OPD reference-domain swap requires mask_path.")
    torch.manual_seed(cfg.seed)
    student = load_model(cfg.student_model, dtype=torch.float32, device=device)
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student.train()
    teacher = load_model(cfg.teacher_model, dtype=torch.bfloat16, device=device).eval()
    teacher.requires_grad_(False)

    flat = FlatParams(student)
    reference_flat = FlatParams(load_model(cfg.student_model, dtype=torch.float32))
    mask_indices = np.sort(np.load(cfg.mask_path).astype(np.int64))
    sel = torch.zeros(flat.numel, dtype=torch.bool, device=device)
    sel[torch.from_numpy(mask_indices).to(device)] = True
    param_masks = [sel[o : o + p.numel()].view_as(p) for p, o in zip(flat.params, flat.offsets)]

    trainable = [p for p in student.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, fused=(device == "cuda")
    )

    order = list(range(len(prompts_and_samples)))
    random.Random(cfg.seed).shuffle(order)
    per_update = min(cfg.batch_size, len(order) // cfg.updates)
    history = []

    for step in range(cfg.updates):
        t0 = time.monotonic()
        seqs = [prompts_and_samples[i] for i in order[step * per_update : (step + 1) * per_update]]
        n_tok = sum(len(r) for _, r in seqs)
        rev_kl_total = 0.0

        for mb in microbatches([len(p) + len(r) for p, r in seqs], cfg.token_budget):
            batch = [seqs[i] for i in mb]
            ids, att = batch_sequences(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
                s_logits = student(input_ids=ids, attention_mask=att).logits
                with torch.no_grad():
                    t_logits = teacher(input_ids=ids, attention_mask=att).logits
            s_rows = response_rows(s_logits, batch)
            t_rows = response_rows(t_logits, batch)
            # Token-level reverse KL: KL(student || teacher)
            loss_tok = sum(
                (
                    F.log_softmax(zs.float(), dim=-1).exp()
                    * (F.log_softmax(zs.float(), dim=-1) - F.log_softmax(zt.float(), dim=-1))
                ).sum()
                for zs, zt in zip(s_rows, t_rows)
            )
            (loss_tok / n_tok).backward()
            rev_kl_total += float(loss_tok.detach().item())
            del loss_tok, s_logits, t_logits

        for p, mk in zip(flat.params, param_masks):
            if p.grad is not None:
                p.grad.mul_(mk)
        gnorm = torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip, error_if_nonfinite=True).item()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        history.append(
            {
                "step": step + 1,
                "n_tok": n_tok,
                "reverse_kl_tok": rev_kl_total / n_tok,
                "grad_norm": float(gnorm),
                "seconds": round(time.monotonic() - t0, 2),
            }
        )

    save_delta(out_delta, flat, reference_flat=reference_flat)
    sha256 = verify_delta(out_delta, flat.numel, mask_indices=mask_indices)
    summary = {"config": asdict(cfg), "delta_sha256": sha256, "history": history}
    out_log.parent.mkdir(parents=True, exist_ok=True)
    with open(out_log, "w") as fh:
        json.dump(summary, fh, indent=2)
    return summary
