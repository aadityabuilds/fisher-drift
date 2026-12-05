"""Step 6: Aggregate seeds, compute paired bootstrap CIs, and print paper Tables 1 and 2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fisher_drift.data import save_json
from fisher_drift.stats import paired_bootstrap_diff, paired_bootstrap_kl_ratio

TABLE1_MASKS = ("protect", "low_band", "high_band", "layout", "anti")
TABLE2_METHODS = (
    "kl_replay",
    "protect",
    "data_free_random",
    "full_sft",
    "same_pool_random",
    "lora_r64",
)


def _load_seed_items(res_dir: Path, prefix: str, arm: str, seeds: list[int], field: str) -> np.ndarray | None:
    arrs = []
    for s in seeds:
        path = res_dir / f"{prefix}_{arm}_s{s}.json"
        if not path.exists():
            continue
        data = json.load(open(path))
        if prefix == "mmlu_chat":
            arr = np.mean([data["domains"][d]["correct"] for d in data["domains"]], axis=0)
        else:
            arr = np.asarray(data[field], dtype=np.float64)
        arrs.append(arr)
    return np.mean(arrs, axis=0) if arrs else None


def _load_seed_kl(res_dir: Path, arm: str, seeds: list[int], domain: str = "uf_eval") -> np.ndarray | None:
    arrs = []
    for s in seeds:
        path = res_dir / f"kl_{arm}_s{s}.json"
        if not path.exists():
            continue
        arrs.append(np.asarray(json.load(open(path))[domain]["per_seq"]["kl_sum"], dtype=np.float64))
    return np.mean(arrs, axis=0) if arrs else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    res_dir = args.work / "results"
    forecast = json.load(open(args.work / "masks" / "forecast.json"))

    init_chat_mmlu = np.mean(
        [v["correct"] for v in json.load(open(res_dir / "mmlu_chat_init.json"))["domains"].values()],
        axis=0,
    )
    init_bfcl = np.asarray(json.load(open(res_dir / "bfcl_init.json"))["per_item"], dtype=np.float64)
    init_harp = json.load(open(res_dir / "harp_confirm_init.json"))["accuracy"] * 100.0

    # Table 1: Controlled five-mask forecast vs. measured drift and accuracy.
    layout_kl = _load_seed_kl(res_dir, "layout", seeds, "uf_eval")
    table1 = {}
    for mask in TABLE1_MASKS:
        kl_vec = _load_seed_kl(res_dir, mask, seeds, "uf_eval")
        mmlu_vec = _load_seed_items(res_dir, "mmlu_chat", mask, seeds, "correct")
        bfcl_vec = _load_seed_items(res_dir, "bfcl", mask, seeds, "per_item")
        table1[mask] = {
            "math_share_pct": round(100.0 * forecast[mask]["math_share"], 2),
            "chat_share_pct": round(100.0 * forecast[mask]["chat_share"], 2),
            "predicted_uf_drift": round(forecast[mask]["predicted_chat_drift_vs_ref"], 2),
            "measured_uf_drift": (
                paired_bootstrap_kl_ratio(kl_vec, layout_kl, n_resamples=args.n_boot, confidence=0.95)
                if kl_vec is not None and layout_kl is not None
                else None
            ),
            "chat_mmlu_delta": (
                paired_bootstrap_diff(mmlu_vec, init_chat_mmlu, n_resamples=args.n_boot, confidence=0.90)
                if mmlu_vec is not None
                else None
            ),
            "bfcl_delta": (
                paired_bootstrap_diff(bfcl_vec, init_bfcl, n_resamples=args.n_boot, confidence=0.90)
                if bfcl_vec is not None
                else None
            ),
        }

    # Table 2: Matched-gain method comparison + Protect minus each baseline paired 90% CIs.
    table2 = {}
    protect_mmlu = _load_seed_items(res_dir, "mmlu_chat", "protect", seeds, "correct")
    protect_bfcl = _load_seed_items(res_dir, "bfcl", "protect", seeds, "per_item")
    for method in TABLE2_METHODS:
        harp_vals = [
            json.load(open(res_dir / f"harp_confirm_{method}_s{s}.json"))["accuracy"] * 100.0
            for s in seeds
            if (res_dir / f"harp_confirm_{method}_s{s}.json").exists()
        ]
        mmlu_vec = _load_seed_items(res_dir, "mmlu_chat", method, seeds, "correct")
        bfcl_vec = _load_seed_items(res_dir, "bfcl", method, seeds, "per_item")
        entry: dict = {
            "math_gain": round(float(np.mean(harp_vals) - init_harp), 2) if harp_vals else None,
            "chat_mmlu_delta": (
                paired_bootstrap_diff(mmlu_vec, init_chat_mmlu, n_resamples=args.n_boot, confidence=0.90)
                if mmlu_vec is not None
                else None
            ),
            "bfcl_delta": (
                paired_bootstrap_diff(bfcl_vec, init_bfcl, n_resamples=args.n_boot, confidence=0.90)
                if bfcl_vec is not None
                else None
            ),
        }
        if method != "protect" and protect_mmlu is not None and mmlu_vec is not None:
            entry["protect_minus_chat_mmlu"] = paired_bootstrap_diff(
                protect_mmlu, mmlu_vec, n_resamples=args.n_boot, confidence=0.90
            )
        if method != "protect" and protect_bfcl is not None and bfcl_vec is not None:
            entry["protect_minus_bfcl"] = paired_bootstrap_diff(
                protect_bfcl, bfcl_vec, n_resamples=args.n_boot, confidence=0.90
            )
        table2[method] = entry

    summary = {"table1": table1, "table2": table2}
    save_json(res_dir / "paper_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
