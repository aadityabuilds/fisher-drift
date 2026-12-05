"""Step 4: Train any experimental arm (masked SFT, full SFT, LoRA, KL replay, or OPD)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fisher_drift.modeling import DEFAULT_STUDENT, DEFAULT_TEACHER
from fisher_drift.train import TrainConfig, train_opd_masked, train_sft


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--name", required=True, help="Checkpoint identifier (writes delta_<name>.f32).")
    ap.add_argument(
        "--method",
        required=True,
        choices=("masked_sft", "full_sft", "lora", "replay", "opd"),
    )
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mask", default="", help="Mask name in work/masks/ (without .npy) or path.")
    ap.add_argument("--lora_rank", type=int, default=64)
    ap.add_argument("--replay_weight", type=float, default=20.0)
    ap.add_argument("--updates", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--student", default=DEFAULT_STUDENT)
    ap.add_argument("--teacher", default=DEFAULT_TEACHER)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    mask_path = None
    if args.mask:
        candidate = Path(args.mask)
        mask_path = str(candidate if candidate.exists() else args.work / "masks" / f"{args.mask}.npy")

    cfg = TrainConfig(
        method=args.method,
        lr=args.lr,
        seed=args.seed,
        student_model=args.student,
        teacher_model=args.teacher,
        updates=args.updates,
        batch_size=args.batch_size,
        mask_path=mask_path,
        lora_rank=args.lora_rank,
        replay_weight=args.replay_weight,
    )

    ckpt_dir = args.work / "checkpoints"
    out_delta = ckpt_dir / f"delta_{args.name}.f32"
    out_log = ckpt_dir / f"log_{args.name}.json"

    traces = json.load(open(args.work / "data" / "sft_traces.json"))["traces"]
    train_seqs = [(r["prompt_ids"], r["resp_ids"]) for r in traces]

    if args.method == "opd":
        summary = train_opd_masked(cfg, train_seqs, out_delta, out_log, device=args.device)
    else:
        replay_ctx = None
        if args.method == "replay":
            replay_ctx = json.load(open(args.work / "contexts" / "uf_build.json"))["contexts"]
        summary = train_sft(
            cfg,
            train_seqs,
            out_delta,
            out_log,
            replay_contexts=replay_ctx,
            device=args.device,
        )

    print(f"Finished {args.name}: delta={out_delta} sha256={summary['delta_sha256'][:12]}")


if __name__ == "__main__":
    main()
