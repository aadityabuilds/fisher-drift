"""Step 3: Build the five controlled masks, random baselines, and pre-training drift forecast."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fisher_drift.data import save_json
from fisher_drift.masks import (
    build_controlled_five_masks,
    build_protect_mask,
    build_random_baselines,
    forecast_relative_drift,
    save_masks,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--trainable_fraction", type=float, default=0.01)
    ap.add_argument("--candidate_fraction", type=float, default=0.10)
    ap.add_argument("--eps_rel", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    vec_dir = args.work / "fisher"
    mask_dir = args.work / "masks"
    meta = json.load(open(vec_dir / "meta.json"))
    segments = [tuple(s) for s in meta["segments"]]

    f_math = np.fromfile(vec_dir / "F_math_build.f32", dtype=np.float32)
    f_chat_build = np.fromfile(vec_dir / "F_uf_build.f32", dtype=np.float32)
    f_math_eval = np.fromfile(vec_dir / "F_math_eval.f32", dtype=np.float32)
    f_chat_eval = np.fromfile(vec_dir / "F_uf_eval.f32", dtype=np.float32)

    five_masks = build_controlled_five_masks(
        f_math=f_math,
        f_chat_build=f_chat_build,
        segments=segments,
        trainable_fraction=args.trainable_fraction,
        candidate_fraction=args.candidate_fraction,
        eps_rel=args.eps_rel,
        seed=args.seed,
    )
    random_masks = build_random_baselines(
        f_math=f_math,
        trainable_fraction=args.trainable_fraction,
        candidate_fraction=args.candidate_fraction,
        seed=args.seed,
    )

    all_masks = {**five_masks, **random_masks}
    # Optional Appendix B.3 reference-domain swap mask (GSM8K-Protect).
    gsm_path = vec_dir / "F_gsm8k_eval.f32"
    if gsm_path.exists():
        f_gsm = np.fromfile(gsm_path, dtype=np.float32)
        all_masks["gsm8k_protect"] = build_protect_mask(
            f_task=f_math,
            f_ref=f_gsm,
            trainable_fraction=args.trainable_fraction,
            candidate_fraction=args.candidate_fraction,
            eps_rel=args.eps_rel,
        )

    save_masks(all_masks, mask_dir)

    forecast = forecast_relative_drift(
        masks=five_masks,
        f_math_eval=f_math_eval,
        f_chat_eval=f_chat_eval,
        reference_mask="layout",
    )
    save_json(mask_dir / "forecast.json", forecast)
    print(json.dumps(forecast, indent=2))


if __name__ == "__main__":
    main()
