"""Diagonal Fisher information estimation, split-half stability, and Fisher shares."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from fisher_drift.modeling import FlatParams, response_logprobs


def estimate_diagonal_fisher(
    model: torch.nn.Module,
    contexts: Sequence[tuple[Sequence[int], Sequence[int]]],
    out_path: Path,
    device: str | torch.device = "cuda",
) -> dict[str, float | int]:
    """Estimate diagonal Fisher E[(d/dtheta log p(y|x))^2] over sampled responses.

    Each context is a (prompt_ids, response_ids) pair sampled from the initial model.
    Saves the flat float32 Fisher vector to `out_path` and returns summary metadata.
    """
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    flat = FlatParams(model)
    buf = torch.zeros(flat.numel, dtype=torch.float32, device=device)

    for prompt_ids, resp_ids in contexts:
        lp = response_logprobs(model, [(prompt_ids, resp_ids)], device=device)
        lp.sum().backward()
        flat.add_grads_to(buf, square=True)
        flat.zero_grads()
        del lp

    buf.div_(len(contexts))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf.cpu().numpy().astype(np.float32).tofile(out_path)
    return {
        "n_params": flat.numel,
        "n_seq": len(contexts),
        "n_tok": int(sum(len(r) for _, r in contexts)),
        "trace": float(buf.double().sum().item()),
    }


def split_half_top_overlap(
    fisher_half_a: np.ndarray,
    fisher_half_b: np.ndarray,
    fraction: float = 0.01,
) -> float:
    """Compute top-`fraction` coordinate overlap between two disjoint Fisher estimates."""
    if fisher_half_a.shape != fisher_half_b.shape:
        raise ValueError("Fisher vectors must have matching shapes.")
    n = fisher_half_a.size
    k = int(fraction * n)
    top_a = np.argpartition(fisher_half_a, n - k)[n - k :]
    top_b = np.argpartition(fisher_half_b, n - k)[n - k :]
    return float(np.isin(top_a, top_b, assume_unique=True).mean())


def fisher_share(fisher_vec: np.ndarray, mask_indices: np.ndarray) -> float:
    """Compute s_D(M) = sum_{i in M} F_i^D / sum_i F_i^D in float64 precision."""
    total = float(fisher_vec.sum(dtype=np.float64))
    if total <= 0.0:
        raise ValueError("Fisher vector must have positive total mass.")
    return float(fisher_vec[mask_indices].sum(dtype=np.float64) / total)
