"""Mask construction and pre-training Fisher-share drift forecasts.

Implements:
  - Controlled five-mask family (Table 1): Protect, Low band, High band, Layout, Anti
    All five masks share 1% trainable weights, the top-10% math-Fisher candidate pool,
    and identical per-matrix trainable counts.
  - Matched-gain random baselines (Table 2): same-pool random and data-free random.
  - Reference-domain swap masks (Appendix B.3): Chat-Protect vs. GSM8K-Protect.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from fisher_drift.fisher import fisher_share


def _top_k_indices(values: np.ndarray, k: int) -> np.ndarray:
    n = values.size
    return np.sort(np.argpartition(values, n - k)[n - k :]).astype(np.int64)


def build_protect_mask(
    f_task: np.ndarray,
    f_ref: np.ndarray,
    trainable_fraction: float = 0.01,
    candidate_fraction: float = 0.10,
    eps_rel: float = 1e-3,
) -> np.ndarray:
    """Build Protect mask: top-1% by F_task / (F_ref + eps) inside top-10% of F_task."""
    n_params = f_task.size
    k_cand = int(candidate_fraction * n_params)
    k_mask = int(trainable_fraction * n_params)
    cand = _top_k_indices(f_task, k_cand)
    eps = eps_rel * float(f_ref.sum(dtype=np.float64)) / n_params
    score = f_task[cand].astype(np.float64) / (f_ref[cand].astype(np.float64) + eps)
    top_local = np.argpartition(score, cand.size - k_mask)[cand.size - k_mask :]
    return np.sort(cand[top_local]).astype(np.int64)


def build_controlled_five_masks(
    f_math: np.ndarray,
    f_chat_build: np.ndarray,
    segments: Sequence[tuple[str, int, int]],
    trainable_fraction: float = 0.01,
    candidate_fraction: float = 0.10,
    eps_rel: float = 1e-3,
    band_targets: tuple[float, float] = (0.134, 0.31),
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Construct the five controlled masks with identical per-matrix counts.

    Within each parameter matrix (segment), candidates are ranked descending by
    score = F_math / (F_chat_build + eps), and `n_c` weights are selected matching
    Protect's exact per-matrix budget:
      - protect   : rank band q = 0.0 (highest score in every matrix)
      - low_band  : rank band q chosen by bisection to hit band_targets[0]
      - high_band : rank band q chosen by bisection to hit band_targets[1]
      - layout    : uniform random `n_c` candidates within each matrix
      - anti      : rank band q = 1.0 (lowest score in every matrix)
    """
    n_params = f_math.size
    k_cand = int(candidate_fraction * n_params)
    k_mask = int(trainable_fraction * n_params)
    starts = np.array([seg[1] for seg in segments], dtype=np.int64)
    n_cells = len(segments)

    cand = _top_k_indices(f_math, k_cand)
    eps = eps_rel * float(f_chat_build.sum(dtype=np.float64)) / n_params
    score = f_math[cand].astype(np.float64) / (f_chat_build[cand].astype(np.float64) + eps)

    # Global Protect defines the per-matrix budget n_c.
    top_local = np.argpartition(score, cand.size - k_mask)[cand.size - k_mask :]
    protect = np.sort(cand[top_local]).astype(np.int64)
    n_per_cell = np.bincount(
        np.searchsorted(starts, protect, side="right") - 1, minlength=n_cells
    )

    cell = np.searchsorted(starts, cand, side="right") - 1
    order = np.lexsort((-score, cell))
    cand_ordered = cand[order]
    cell_ordered = cell[order]
    n_cand_cell = np.bincount(cell_ordered, minlength=n_cells)
    base = np.concatenate([[0], np.cumsum(n_cand_cell)[:-1]])

    if not (n_per_cell <= n_cand_cell).all():
        raise ValueError("Per-matrix Protect budget exceeds candidate count.")

    def select_band(q: float) -> np.ndarray:
        s = np.minimum(np.floor(q * n_cand_cell).astype(np.int64), n_cand_cell - n_per_cell)
        live = n_per_cell > 0
        offsets = np.arange(n_per_cell.sum(), dtype=np.int64) - np.repeat(
            np.cumsum(n_per_cell[live]) - n_per_cell[live], n_per_cell[live]
        )
        pos = np.repeat(base[live] + s[live], n_per_cell[live]) + offsets
        return np.sort(cand_ordered[pos]).astype(np.int64)

    total_math = float(f_math.sum(dtype=np.float64))
    total_chat = float(f_chat_build.sum(dtype=np.float64))

    def build_ratio(ix: np.ndarray) -> float:
        return (float(f_chat_build[ix].sum(dtype=np.float64)) / total_chat) / (
            float(f_math[ix].sum(dtype=np.float64)) / total_math
        )

    def bisect_band(target: float) -> np.ndarray:
        lo, hi = 0.0, 1.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if build_ratio(select_band(mid)) < target:
                lo = mid
            else:
                hi = mid
        return select_band(0.5 * (lo + hi))

    # Layout control: random n_c weights from each matrix's candidates.
    rng = np.random.default_rng(seed)
    layout_parts = []
    for c in range(n_cells):
        nc = int(n_per_cell[c])
        if nc == 0:
            continue
        pool_c = cand_ordered[base[c] : base[c] + n_cand_cell[c]]
        chosen = rng.choice(pool_c, size=nc, replace=False)
        layout_parts.append(chosen)
    layout = np.sort(np.concatenate(layout_parts)).astype(np.int64)

    return {
        "protect": protect,
        "low_band": bisect_band(band_targets[0]),
        "high_band": bisect_band(band_targets[1]),
        "layout": layout,
        "anti": select_band(1.0),
    }


def build_random_baselines(
    f_math: np.ndarray,
    trainable_fraction: float = 0.01,
    candidate_fraction: float = 0.10,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Build Table 2 random masks: same-pool random and data-free random."""
    n_params = f_math.size
    k_cand = int(candidate_fraction * n_params)
    k_mask = int(trainable_fraction * n_params)
    rng = np.random.default_rng(seed)
    cand = _top_k_indices(f_math, k_cand)
    same_pool = np.sort(rng.choice(cand, size=k_mask, replace=False)).astype(np.int64)
    data_free = np.sort(rng.choice(n_params, size=k_mask, replace=False)).astype(np.int64)
    return {"same_pool_random": same_pool, "data_free_random": data_free}


def forecast_relative_drift(
    masks: dict[str, np.ndarray],
    f_math_eval: np.ndarray,
    f_chat_eval: np.ndarray,
    reference_mask: str = "layout",
) -> dict[str, dict[str, float]]:
    """Compute held-out Fisher shares and pre-training relative drift forecasts (Eq. 4)."""
    shares = {
        name: {
            "math_share": fisher_share(f_math_eval, ix),
            "chat_share": fisher_share(f_chat_eval, ix),
        }
        for name, ix in masks.items()
    }
    ref_chat = shares[reference_mask]["chat_share"]
    ref_math = shares[reference_mask]["math_share"]
    out: dict[str, dict[str, float]] = {}
    for name, sh in shares.items():
        out[name] = {
            "math_share": sh["math_share"],
            "chat_share": sh["chat_share"],
            "predicted_chat_drift_vs_ref": sh["chat_share"] / ref_chat,
            "predicted_math_move_vs_ref": sh["math_share"] / ref_math,
        }
    return out


def save_masks(masks: dict[str, np.ndarray], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, ix in masks.items():
        np.save(out_dir / f"{name}.npy", ix.astype(np.int64))
