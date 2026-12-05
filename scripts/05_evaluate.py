"""Step 5: Evaluate checkpoints on KL drift, HARP, Chat MMLU, Harness MMLU, BFCL, and Appendix C."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from fisher_drift.data import load_ultrafeedback_prompts, save_json
from fisher_drift.eval.behavior import (
    evaluate_mmlu_pro,
    evaluate_safety,
    load_mmlu_pro_subset,
    load_safety_prompts,
)
from fisher_drift.eval.bfcl import evaluate_bfcl, load_bfcl_simple
from fisher_drift.eval.harp import evaluate_harp
from fisher_drift.eval.kl import measure_kl_drift
from fisher_drift.eval.mmlu import evaluate_chat_mmlu, evaluate_harness_mmlu
from fisher_drift.modeling import DEFAULT_STUDENT, load_model


def _delta_for(work: Path, name: str) -> Path | None:
    if name == "init":
        return None
    return work / "checkpoints" / f"delta_{name}.f32"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument(
        "--names",
        required=True,
        help="Comma-separated checkpoint names (use 'init' for the untrained student).",
    )
    ap.add_argument(
        "--metrics",
        default="kl,harp,mmlu_chat,mmlu_harness,bfcl",
        help="Comma-separated metrics: kl, harp, mmlu_chat, mmlu_harness, bfcl, mmlu_pro, safety.",
    )
    ap.add_argument("--harp_split", default="confirm", choices=("dev", "confirm", "fresh"))
    ap.add_argument("--bfcl_dir", type=Path, default=None, help="BFCL v3 cache dir (auto-downloads if absent).")
    ap.add_argument("--safety_dir", type=Path, default=None, help="Optional local HarmBench/XSTest CSV dir.")
    ap.add_argument("--student", default=DEFAULT_STUDENT)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    names = [n.strip() for n in args.names.split(",") if n.strip()]
    metrics = {m.strip() for m in args.metrics.split(",") if m.strip()}
    res_dir = args.work / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    if "kl" in metrics:
        ctx_dir = args.work / "contexts"
        kl_sets = {}
        for key in ("uf_eval", "dolly_eval", "math_eval", "gsm8k_eval"):
            p = ctx_dir / f"{key}.json"
            if p.exists():
                kl_sets[key] = json.load(open(p))["contexts"]
        base_model = load_model(args.student, dtype=torch.bfloat16, device=args.device).eval()
        for name in names:
            delta = _delta_for(args.work, name)
            cur_model = (
                base_model
                if delta is None
                else load_model(args.student, delta_path=delta, dtype=torch.bfloat16, device=args.device).eval()
            )
            out = {
                k: measure_kl_drift(base_model, cur_model, seqs, device=args.device)
                for k, seqs in kl_sets.items()
            }
            save_json(res_dir / f"kl_{name}.json", out)
            if cur_model is not base_model:
                del cur_model
                if args.device == "cuda":
                    torch.cuda.empty_cache()
        del base_model
        if args.device == "cuda":
            torch.cuda.empty_cache()

    if "harp" in metrics:
        harp_rows = json.load(open(args.work / "data" / "harp_splits.json"))[args.harp_split]
        for name in names:
            out = evaluate_harp(harp_rows, student_model=args.student, delta_path=_delta_for(args.work, name))
            save_json(res_dir / f"harp_{args.harp_split}_{name}.json", out)

    if "mmlu_chat" in metrics:
        for name in names:
            out = evaluate_chat_mmlu(
                student_model=args.student, delta_path=_delta_for(args.work, name), device=args.device
            )
            save_json(res_dir / f"mmlu_chat_{name}.json", out)

    if "mmlu_harness" in metrics:
        for name in names:
            out = evaluate_harness_mmlu(
                student_model=args.student, delta_path=_delta_for(args.work, name), device=args.device
            )
            save_json(res_dir / f"mmlu_harness_{name}.json", out)

    if "bfcl" in metrics:
        bfcl_dir = args.bfcl_dir or (args.work / "data" / "bfcl")
        items = load_bfcl_simple(bfcl_dir)
        for name in names:
            out = evaluate_bfcl(items, student_model=args.student, delta_path=_delta_for(args.work, name))
            save_json(res_dir / f"bfcl_{name}.json", out)

    if "mmlu_pro" in metrics:
        items = load_mmlu_pro_subset(per_category=100)
        for name in names:
            out = evaluate_mmlu_pro(items, student_model=args.student, delta_path=_delta_for(args.work, name))
            save_json(res_dir / f"mmlu_pro_{name}.json", out)

    if "safety" in metrics:
        rows = load_safety_prompts(args.safety_dir)
        for name in names:
            out = evaluate_safety(rows, student_model=args.student, delta_path=_delta_for(args.work, name))
            save_json(res_dir / f"safety_{name}.json", out)



if __name__ == "__main__":
    main()
