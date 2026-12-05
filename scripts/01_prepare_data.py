"""Step 1: Prepare datasets, teacher math traces, and fixed initial-model reference contexts."""

from __future__ import annotations

import argparse
from pathlib import Path

from fisher_drift.data import (
    MATH_INSTRUCTION,
    format_chat_prompt,
    grade_boxed_math,
    load_dapo_math_prompts,
    load_dolly_prompts,
    load_gsm8k_test,
    load_harp_splits,
    load_ultrafeedback_prompts,
    save_json,
)
from fisher_drift.modeling import DEFAULT_STUDENT, DEFAULT_TEACHER, load_tokenizer


def _sample_responses(model_name: str, prompt_ids: list[list[int]], max_tokens: int, seed_base: int):
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_name,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        max_model_len=max_tokens + 2048,
        seed=0,
    )
    out = []
    for idx, pids in enumerate(prompt_ids):
        sp = SamplingParams(n=1, temperature=1.0, top_p=1.0, max_tokens=max_tokens, seed=seed_base + idx)
        gen = llm.generate([{"prompt_token_ids": pids}], sp, use_tqdm=False)[0].outputs[0]
        out.append({"ids": list(gen.token_ids), "text": gen.text, "finish": gen.finish_reason})
    del llm
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True, help="Output working directory.")
    ap.add_argument("--student", default=DEFAULT_STUDENT)
    ap.add_argument("--teacher", default=DEFAULT_TEACHER)
    ap.add_argument("--max_prompt", type=int, default=2048)
    ap.add_argument("--max_response", type=int, default=1024)
    ap.add_argument("--n_eval", type=int, default=256)
    ap.add_argument("--n_build", type=int, default=800)
    ap.add_argument("--uf_offset", type=int, default=2048)
    args = ap.parse_args()

    data_dir = args.work / "data"
    ctx_dir = args.work / "contexts"
    data_dir.mkdir(parents=True, exist_ok=True)
    ctx_dir.mkdir(parents=True, exist_ok=True)

    tok = load_tokenizer(args.student)

    # 1. HARP three disjoint 512-problem splits (dev, confirm, fresh).
    harp = load_harp_splits(split_size=512, seed=0)
    save_json(data_dir / "harp_splits.json", harp)

    # 2. DAPO-Math-17k prompts and teacher-generated correct solutions.
    dapo = load_dapo_math_prompts()
    dapo_pids = [format_chat_prompt(tok, r["problem"] + MATH_INSTRUCTION) for r in dapo]
    teacher_gens = _sample_responses(args.teacher, dapo_pids, max_tokens=4096, seed_base=10_000)
    sft_traces = []
    for row, pids, gen in zip(dapo, dapo_pids, teacher_gens):
        if gen["finish"] == "stop" and grade_boxed_math(gen["text"], row["answer"]) > 0:
            sft_traces.append({"id": row["id"], "prompt_ids": pids, "resp_ids": gen["ids"]})
    save_json(data_dir / "sft_traces.json", {"traces": sft_traces})

    # 3. Fixed initial-model contexts for Fisher estimation and KL evaluation.
    uf_prompts = load_ultrafeedback_prompts(limit=4096)
    uf_all_pids = [p for p in (format_chat_prompt(tok, t) for t in uf_prompts) if len(p) <= args.max_prompt]
    uf_eval_pids = uf_all_pids[: args.n_eval]
    uf_build_pids = uf_all_pids[args.uf_offset : args.uf_offset + args.n_build]

    dolly_prompts = load_dolly_prompts(limit=args.n_eval)
    dolly_eval_pids = [p for p in (format_chat_prompt(tok, t) for t in dolly_prompts) if len(p) <= args.max_prompt]

    gsm_rows = load_gsm8k_test()
    gsm_pids = [format_chat_prompt(tok, r["question"] + MATH_INSTRUCTION) for r in gsm_rows[: args.n_eval]]

    math_build_pids = [p for p in dapo_pids[: args.n_build] if len(p) <= args.max_prompt]
    math_eval_pids = [p for p in dapo_pids[args.n_build : args.n_build + args.n_eval] if len(p) <= args.max_prompt]

    for name, pids, seed_base in [
        ("uf_eval", uf_eval_pids, 31_337),
        ("uf_build", uf_build_pids, 51_001),
        ("dolly_eval", dolly_eval_pids, 61_001),
        ("gsm8k_eval", gsm_pids, 71_001),
        ("math_build", math_build_pids, 81_001),
        ("math_eval", math_eval_pids, 91_001),
    ]:
        gens = _sample_responses(args.student, pids, max_tokens=args.max_response, seed_base=seed_base)
        keep = [(p, g["ids"]) for p, g in zip(pids, gens) if g["ids"]]
        save_json(ctx_dir / f"{name}.json", {"contexts": keep})
        print(f"Saved {len(keep)} contexts to {ctx_dir / f'{name}.json'}")


if __name__ == "__main__":
    main()
