"""Bootstrap confidence intervals for paired item-level accuracy and KL drift ratios."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def paired_bootstrap_diff(
    scores_a: Sequence[float] | np.ndarray,
    scores_b: Sequence[float] | np.ndarray,
    n_resamples: int = 2000,
    confidence: float = 0.90,
    scale: float = 100.0,
    seed: int = 0,
) -> dict[str, float | list[float]]:
    """Paired bootstrap CI for `scale * mean(scores_a - scores_b)` over items."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("Paired score arrays must have identical shapes.")
    diff = scale * (a - b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_resamples, diff.size))
    boot = diff[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.percentile(boot, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return {
        "mean": round(float(diff.mean()), 3),
        "ci": [round(float(lo), 3), round(float(hi), 3)],
        "confidence": confidence,
    }


def paired_bootstrap_kl_ratio(
    kl_sums_num: Sequence[float] | np.ndarray,
    kl_sums_den: Sequence[float] | np.ndarray,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float | list[float]]:
    """Paired bootstrap CI for the token-weighted KL ratio sum(kl_num) / sum(kl_den)."""
    num = np.asarray(kl_sums_num, dtype=np.float64)
    den = np.asarray(kl_sums_den, dtype=np.float64)
    if num.shape != den.shape:
        raise ValueError("KL sum arrays must have identical shapes.")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, num.size, size=(n_resamples, num.size))
    boot = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.percentile(boot, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return {
        "ratio": round(float(num.sum() / den.sum()), 4),
        "ci": [round(float(lo), 4), round(float(hi), 4)],
        "confidence": confidence,
    }
