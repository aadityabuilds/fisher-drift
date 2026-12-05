"""Token-level forward KL divergence on fixed prompt+response prefixes (Eq. 1)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from fisher_drift.modeling import batch_sequences, microbatches


def exact_kl_rows(z0: torch.Tensor, z1: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    """Compute exact per-token forward KL(p_0 || p_1) over the full vocabulary in float64."""
    out = []
    for start in range(0, z0.shape[0], chunk):
        l0 = F.log_softmax(z0[start : start + chunk].float(), dim=-1)
        l1 = F.log_softmax(z1[start : start + chunk].float(), dim=-1)
        out.append((l0.exp() * (l0 - l1)).sum(dim=-1).double())
    return torch.cat(out) if out else torch.zeros(0, dtype=torch.float64)


def response_rows(
    logits: torch.Tensor,
    seqs: Sequence[tuple[Sequence[int], Sequence[int]]],
) -> list[torch.Tensor]:
    """Slice logits (B, L, V) to the positions predicting each sequence's response tokens."""
    return [logits[b, len(p) - 1 : len(p) - 1 + len(r)] for b, (p, r) in enumerate(seqs)]


@torch.no_grad()
def measure_kl_drift(
    base_model: torch.nn.Module,
    updated_model: torch.nn.Module,
    contexts: Sequence[tuple[Sequence[int], Sequence[int]]],
    token_budget: int = 8192,
    device: str | torch.device = "cuda",
) -> dict:
    """Measure exact token-level forward KL(pi_0 || pi_updated) averaged over response tokens."""
    per_seq_kl: list[np.ndarray | None] = [None] * len(contexts)
    for mb in microbatches([len(p) + len(r) for p, r in contexts], token_budget):
        batch = [contexts[i] for i in mb]
        ids, att = batch_sequences(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
            z0 = base_model(input_ids=ids, attention_mask=att).logits
            z1 = updated_model(input_ids=ids, attention_mask=att).logits
        for idx, r0, r1 in zip(mb, response_rows(z0, batch), response_rows(z1, batch)):
            per_seq_kl[idx] = exact_kl_rows(r0, r1).cpu().numpy()
        del z0, z1

    n_tok = np.array([len(x) for x in per_seq_kl], dtype=np.int64)
    kl_sums = np.array([float(np.sum(x, dtype=np.float64)) for x in per_seq_kl])
    total_tok = int(n_tok.sum())
    return {
        "kl_tok": float(kl_sums.sum() / total_tok),
        "kl_seq_mean": float(kl_sums.mean()),
        "n_seq": int(len(n_tok)),
        "n_tok": total_tok,
        "per_seq": {"n_tok": n_tok.tolist(), "kl_sum": kl_sums.tolist()},
    }
