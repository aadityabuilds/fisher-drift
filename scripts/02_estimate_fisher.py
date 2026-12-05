"""Step 2: Estimate diagonal Fisher vectors on math, chat, and held-out evaluation contexts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fisher_drift.data import save_json
from fisher_drift.fisher import estimate_diagonal_fisher, split_half_top_overlap
from fisher_drift.modeling import DEFAULT_STUDENT, FlatParams, load_model

CONTEXT_SETS = ("math_build", "math_eval", "uf_build", "uf_eval", "gsm8k_eval")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--student", default=DEFAULT_STUDENT)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split_half", action="store_true", help="Also verify split-half top-1% overlap.")
    args = ap.parse_args()

    ctx_dir = args.work / "contexts"
    vec_dir = args.work / "fisher"
    vec_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(args.student, dtype=torch.float32, device=args.device)
    flat = FlatParams(model)
    meta = {"student": args.student, "n_params": flat.numel, "segments": flat.segments(), "sets": {}}

    for name in CONTEXT_SETS:
        ctx_path = ctx_dir / f"{name}.json"
        if not ctx_path.exists():
            continue
        contexts = json.load(open(ctx_path))["contexts"]
        info = estimate_diagonal_fisher(model, contexts, vec_dir / f"F_{name}.f32", device=args.device)
        meta["sets"][name] = info
        print(f"F_{name}: {info}")

        if args.split_half and name in ("math_build", "uf_build"):
            mid = len(contexts) // 2
            estimate_diagonal_fisher(model, contexts[:mid], vec_dir / f"F_{name}_h0.f32", device=args.device)
            estimate_diagonal_fisher(model, contexts[mid:], vec_dir / f"F_{name}_h1.f32", device=args.device)
            fa = np.fromfile(vec_dir / f"F_{name}_h0.f32", dtype=np.float32)
            fb = np.fromfile(vec_dir / f"F_{name}_h1.f32", dtype=np.float32)
            ov = split_half_top_overlap(fa, fb, fraction=0.01)
            meta["sets"][name]["split_half_top1_overlap"] = round(ov, 4)
            print(f"Split-half top-1% overlap ({name}): {ov:.4f}")

    save_json(vec_dir / "meta.json", meta)


if __name__ == "__main__":
    main()
