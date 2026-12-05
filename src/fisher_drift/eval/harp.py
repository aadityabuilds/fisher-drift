"""HARP math evaluation (dev, confirmation, and fresh splits)."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any, Sequence

from fisher_drift.data import MATH_INSTRUCTION, format_chat_prompt, grade_boxed_math, last_boxed
from fisher_drift.modeling import DEFAULT_STUDENT, export_checkpoint, load_tokenizer


def evaluate_harp(
    problems: Sequence[dict[str, Any]],
    student_model: str = DEFAULT_STUDENT,
    delta_path: Path | None = None,
    max_tokens: int = 16384,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Evaluate a checkpoint on a HARP split (T=1, top-p=1, 16k cap, strict boxed grader)."""
    from vllm import LLM, SamplingParams

    tok = load_tokenizer(student_model)
    prompt_ids = [format_chat_prompt(tok, row["problem"] + MATH_INSTRUCTION) for row in problems]

    with tempfile.TemporaryDirectory() as tmp:
        model_src = (
            str(export_checkpoint(student_model, delta_path, Path(tmp) / "ckpt"))
            if delta_path is not None
            else student_model
        )
        llm = LLM(
            model=model_src,
            dtype="bfloat16",
            gpu_memory_utilization=0.85,
            max_model_len=max_tokens + 2048,
            seed=0,
        )
        per_prompt = []
        for row, pids in zip(problems, prompt_ids):
            seed = int(hashlib.sha256(str(row["id"]).encode()).hexdigest()[:8], 16) % 2_000_000_000
            sp = SamplingParams(n=1, temperature=temperature, top_p=1.0, max_tokens=max_tokens, seed=seed)
            out = llm.generate([{"prompt_token_ids": pids}], sp, use_tqdm=False)[0].outputs[0]
            stopped = out.finish_reason == "stop"
            correct = int(stopped and grade_boxed_math(out.text, row["answer"]) > 0)
            per_prompt.append(
                {
                    "id": row["id"],
                    "correct": correct,
                    "truncated": not stopped,
                    "tokens": len(out.token_ids),
                    "boxed": last_boxed(out.text),
                }
            )

    n = len(per_prompt)
    return {
        "n_prompts": n,
        "accuracy": sum(r["correct"] for r in per_prompt) / n,
        "truncation_rate": sum(r["truncated"] for r in per_prompt) / n,
        "per_prompt": per_prompt,
    }
