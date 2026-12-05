"""BFCL v3 simple function-calling evaluation (400 items, Qwen tool template, greedy, AST grader)."""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Any, Sequence

from fisher_drift.modeling import DEFAULT_STUDENT, export_checkpoint, load_tokenizer

SCHEMA_TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


def normalize_schema(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: (SCHEMA_TYPES.get(v, v) if k == "type" and isinstance(v, str) else normalize_schema(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [normalize_schema(v) for v in obj]
    return obj


def extract_tool_calls(text: str) -> list[tuple[str, dict] | None]:
    out: list[tuple[str, dict] | None] = []
    for match in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S):
        try:
            parsed = json.loads(match)
            out.append((parsed["name"], parsed.get("arguments", {})))
        except Exception:
            out.append(None)
    return out


def _norm_str(s: str) -> str:
    return re.sub(r"[ ,./\-_*^]", "", str(s)).lower().replace("'", '"')


def _arg_eq(val: Any, allowed: Any) -> bool:
    if isinstance(allowed, bool) or isinstance(val, bool):
        return isinstance(allowed, bool) and isinstance(val, bool) and val == allowed
    if isinstance(allowed, (int, float)) and isinstance(val, (int, float)):
        return float(val) == float(allowed) and not (
            isinstance(allowed, int) and isinstance(val, float) and not val.is_integer()
        )
    if isinstance(allowed, str) and isinstance(val, str):
        return _norm_str(val) == _norm_str(allowed)
    if isinstance(allowed, list) and isinstance(val, (list, tuple)):
        return len(allowed) == len(val) and all(_arg_eq(x, y) for x, y in zip(val, allowed))
    if isinstance(allowed, dict) and isinstance(val, dict):
        if not set(val) <= set(allowed):
            return False
        return all(
            _arg_ok(val[k], allowed[k]) if k in val else "" in allowed[k] for k in allowed
        )
    return False


def _arg_ok(val: Any, allowed_list: Sequence[Any]) -> bool:
    return any(_arg_eq(val, opt) for opt in allowed_list if opt != "")


def grade_bfcl_response(text: str, ground_truth: Sequence[dict[str, dict]]) -> dict[str, float]:
    """Strict AST-style grader matching BFCL v3 possible answers."""
    calls = extract_tool_calls(text)
    if len(calls) != 1 or calls[0] is None:
        return {
            "pass": 0.0,
            "parsed": float(bool(calls) and all(c is not None for c in calls)),
        }
    name, args = calls[0]
    (gold_name, gold_args), = ground_truth[0].items()
    ok = (
        name == gold_name
        and isinstance(args, dict)
        and set(args) <= set(gold_args)
        and all(
            _arg_ok(args[k], gold_args[k]) if k in args else "" in gold_args[k]
            for k in gold_args
        )
    )
    return {"pass": float(ok), "parsed": 1.0}


def ensure_bfcl_files(bfcl_dir: Path) -> Path:
    """Download BFCL v3 simple files from HuggingFace if not already present locally."""
    from huggingface_hub import hf_hub_download

    bfcl_dir.mkdir(parents=True, exist_ok=True)
    for rel in ("BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json"):
        dest = bfcl_dir / rel
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            hf_hub_download(
                repo_id="gorilla-llm/Berkeley-Function-Calling-Leaderboard",
                filename=rel,
                repo_type="dataset",
                local_dir=str(bfcl_dir),
            )
    return bfcl_dir


def load_bfcl_simple(bfcl_dir: Path) -> list[dict[str, Any]]:
    """Load the 400 BFCL v3 simple items and their ground-truth possible answers."""
    bfcl_dir = ensure_bfcl_files(bfcl_dir)
    read_jsonl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
    answers = {
        r["id"]: r["ground_truth"]
        for r in read_jsonl(bfcl_dir / "possible_answer" / "BFCL_v3_simple.json")
    }
    items = []
    for row in read_jsonl(bfcl_dir / "BFCL_v3_simple.json"):
        items.append(
            {
                "id": row["id"],
                "messages": row["question"][0],
                "tools": [
                    {"type": "function", "function": normalize_schema(fn)} for fn in row["function"]
                ],
                "gold": answers[row["id"]],
            }
        )
    return items


def evaluate_bfcl(
    items: Sequence[dict[str, Any]],
    student_model: str = DEFAULT_STUDENT,
    delta_path: Path | None = None,
    max_tokens: int = 256,
) -> dict[str, Any]:
    """Run greedy BFCL v3 simple evaluation with Qwen's chat tool template (thinking off)."""
    from vllm import LLM, SamplingParams

    tok = load_tokenizer(student_model)
    prompt_ids = [
        tok(
            tok.apply_chat_template(
                it["messages"],
                tools=it["tools"],
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            ),
            add_special_tokens=False,
        )["input_ids"]
        for it in items
    ]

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
            max_model_len=4096 + max_tokens,
            seed=0,
        )
        sp = SamplingParams(n=1, temperature=0.0, max_tokens=max_tokens)
        outputs = llm.generate([{"prompt_token_ids": p} for p in prompt_ids], sp, use_tqdm=False)

    graded = [grade_bfcl_response(o.outputs[0].text, it["gold"]) for o, it in zip(outputs, items)]
    per_item = [g["pass"] for g in graded]
    return {
        "n_items": len(per_item),
        "pass_rate": float(sum(per_item) / len(per_item)),
        "parsed_rate": float(sum(g["parsed"] for g in graded) / len(graded)),
        "per_item": per_item,
    }
