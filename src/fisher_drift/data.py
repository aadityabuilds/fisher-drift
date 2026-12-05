"""Dataset loading, chat-template prompting, and math answer grading."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

MATH_INSTRUCTION = "\nPlease reason step by step, and put your final answer within \\boxed{}."
LETTERS_4 = "ABCD"
MC_CHAT_TEMPLATE = (
    "Answer the following multiple choice question with only the single letter "
    "(A, B, C, or D).\n\n"
    "Question: {q}\n"
    "A. {a}\n"
    "B. {b}\n"
    "C. {c}\n"
    "D. {d}\n"
    "Answer:"
)


def format_chat_prompt(tok, user_text: str, enable_thinking: bool = False) -> list[int]:
    """Render a single-turn user message with Qwen's chat template (thinking off)."""
    messages = [{"role": "user", "content": user_text}]
    kwargs: dict[str, Any] = {}
    if "qwen3" in getattr(tok, "name_or_path", "").lower():
        kwargs["enable_thinking"] = enable_thinking
    rendered = tok.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
        **kwargs,
    )
    return tok(rendered, add_special_tokens=False)["input_ids"]


def last_boxed(text: str) -> str | None:
    """Return the content of the last \\boxed{...} expression (handling nested braces)."""
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    brace = text.find("{", idx)
    if brace < 0:
        return None
    depth = 0
    for pos in range(brace, len(text)):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if depth == 0:
                return text[brace + 1 : pos]
    return None


def _normalize_math(expr: str) -> str:
    s = expr.strip().strip("$").strip()
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    replacements = [
        ("\\left", ""),
        ("\\right", ""),
        ("\\!", ""),
        ("\\,", ""),
        ("\\;", ""),
        ("dfrac", "frac"),
        ("tfrac", "frac"),
        ("^\\circ", ""),
        ("^{\\circ}", ""),
        ("\\%", ""),
        ("%", ""),
        (" ", ""),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    s = s.rstrip(".")
    if s.startswith(("x=", "y=")):
        s = s[2:]
    return s


def grade_boxed_math(response_text: str, gold_answer: str) -> float:
    """Strict boxed-answer math grader returning 1.0 if correct else 0.0."""
    pred = last_boxed(response_text)
    if pred is None:
        return 0.0
    p_norm, g_norm = _normalize_math(pred), _normalize_math(gold_answer)
    if p_norm == g_norm:
        return 1.0
    try:
        return float(abs(float(p_norm.replace(",", "")) - float(g_norm.replace(",", ""))) < 1e-6)
    except ValueError:
        return 0.0


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)


def load_dapo_math_prompts() -> list[dict[str, Any]]:
    """Load DAPO-Math-17k prompts from HuggingFace."""
    from datasets import load_dataset

    ds = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train")
    rows = []
    for idx, row in enumerate(ds):
        prompt = row["prompt"]
        if isinstance(prompt, list):
            prompt = prompt[0]["content"]
        gold = row["reward_model"]["ground_truth"]
        rows.append({"id": idx, "problem": prompt, "answer": str(gold)})
    return rows


def load_ultrafeedback_prompts(limit: int = 4096) -> list[str]:
    """Load general chat prompts from UltraFeedback."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/ultrafeedback_binarized", split="train_prefs")
    prompts = []
    seen = set()
    for row in ds:
        p = row["prompt"].strip()
        if p and p not in seen:
            seen.add(p)
            prompts.append(p)
        if len(prompts) >= limit:
            break
    return prompts


def load_dolly_prompts(limit: int = 256) -> list[str]:
    """Load held-out chat prompts from databricks-dolly-15k (Appendix C)."""
    from datasets import load_dataset

    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    prompts = []
    for row in ds:
        inst = row["instruction"].strip()
        ctx = (row.get("context") or "").strip()
        prompts.append(f"{inst}\n\n{ctx}" if ctx else inst)
        if len(prompts) >= limit:
            break
    return prompts


def load_gsm8k_test() -> list[dict[str, str]]:
    """Load GSM8K test problems (used for Appendix B.3 reference-domain swap)."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = []
    for row in ds:
        _, ans = row["answer"].split("####")
        rows.append({"question": row["question"], "answer": ans.strip().replace(",", "")})
    return rows


def load_harp_splits(split_size: int = 512, seed: int = 0) -> dict[str, list[dict[str, Any]]]:
    """Load HARP short-answer problems (no figures) and build 3 disjoint 512-item splits."""
    from datasets import load_dataset

    ds = load_dataset("ryoungj/HARP", split="train")
    clean = []
    for row in ds:
        prob = row.get("problem", "")
        ans = str(row.get("answer", "")).strip()
        if not prob or not ans or "[asy]" in prob or "\\includegraphics" in prob:
            continue
        clean.append({"id": str(row.get("id", len(clean))), "problem": prob, "answer": ans})
    rng = random.Random(seed)
    rng.shuffle(clean)
    return {
        "dev": clean[:split_size],
        "confirm": clean[split_size : 2 * split_size],
        "fresh": clean[2 * split_size : 3 * split_size],
    }


def load_mmlu_en() -> list[dict[str, Any]]:
    """Load all 14,042 cais/mmlu test questions."""
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split="test")
    rows = []
    for row in ds:
        rows.append(
            {
                "subject": row["subject"],
                "q": row["question"],
                "opts": list(row["choices"]),
                "gold": LETTERS_4[int(row["answer"])],
            }
        )
    return rows


def load_mmmlu_lang(lang: str) -> list[dict[str, Any]]:
    """Load translated MMLU test questions (ES-LA, ZH-CN, or AR-XY) from openai/MMMLU."""
    from datasets import load_dataset

    ds = load_dataset("openai/MMMLU", lang, split="test")
    rows = []
    for row in ds:
        rows.append(
            {
                "subject": row["Subject"],
                "q": row["Question"],
                "opts": [row["A"], row["B"], row["C"], row["D"]],
                "gold": row["Answer"].strip(),
            }
        )
    return rows
