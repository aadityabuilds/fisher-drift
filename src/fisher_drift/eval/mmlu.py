"""MMLU evaluations: 4-language chat-template MMLU (12,986 q) and harness-default MMLU (14,042 q)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from fisher_drift.data import (
    LETTERS_4,
    MC_CHAT_TEMPLATE,
    format_chat_prompt,
    load_mmlu_en,
    load_mmmlu_lang,
)
from fisher_drift.modeling import DEFAULT_STUDENT, load_model, load_tokenizer

CHAT_MMLU_LANGS = {
    "mmlu_en": None,
    "mmmlu_es": "ES-LA",
    "mmmlu_zh": "ZH-CN",
    "mmmlu_ar": "AR-XY",
}
HARNESS_DESC = "The following are multiple choice questions (with answers) about {subject}.\n\n"
HARNESS_TMPL = "{q}\nA. {a}\nB. {b}\nC. {c}\nD. {d}\nAnswer:"


@torch.no_grad()
def _score_next_token_choices(
    model: torch.nn.Module,
    prompt_ids: Sequence[Sequence[int]],
    golds: Sequence[str],
    choice_token_ids: Sequence[int],
    pad_id: int,
    batch_size: int = 64,
    device: str = "cuda",
) -> dict[str, Any]:
    order = np.argsort([len(p) for p in prompt_ids])
    n = len(prompt_ids)
    correct = np.zeros(n, dtype=np.float64)
    gold_lp = np.zeros(n, dtype=np.float64)
    letter_logmass = np.zeros(n, dtype=np.float64)
    gold_idx = np.array([LETTERS_4.index(g) for g in golds], dtype=np.int64)

    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        seqs = [prompt_ids[i] for i in idx]
        max_len = max(len(p) for p in seqs)
        ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
        att = torch.zeros((len(seqs), max_len), dtype=torch.long)
        for b, p in enumerate(seqs):
            # Left padding puts the answer prediction at position -1.
            ids[b, max_len - len(p) :] = torch.tensor(p, dtype=torch.long)
            att[b, max_len - len(p) :] = 1
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits[:, -1].float()
        choice_logits = logits[:, list(choice_token_ids)]
        lm = torch.logsumexp(choice_logits, dim=-1) - torch.logsumexp(logits, dim=-1)
        log_probs = torch.log_softmax(choice_logits, dim=-1).cpu().numpy()
        g = gold_idx[idx]
        letter_logmass[idx] = lm.cpu().numpy()
        correct[idx] = (log_probs.argmax(axis=-1) == g).astype(np.float64)
        gold_lp[idx] = log_probs[np.arange(len(idx)), g]

    return {
        "acc": float(correct.mean()),
        "gold_logprob_mean": float(gold_lp.mean()),
        "letter_mass": float(np.exp(letter_logmass).mean()),
        "correct": correct.astype(int).tolist(),
        "letter_logmass": [round(float(x), 5) for x in letter_logmass],
    }


def evaluate_chat_mmlu(
    student_model: str = DEFAULT_STUDENT,
    delta_path: Path | None = None,
    n_excluded: int = 1056,
    seed: int = 114,
    batch_size: int = 64,
    device: str = "cuda",
) -> dict[str, Any]:
    """Evaluate 4-language chat-template MMLU (12,986 non-Fisher questions, A-D next-token logits)."""
    tok = load_tokenizer(student_model)
    choice_ids = [tok(letter, add_special_tokens=False)["input_ids"] for letter in LETTERS_4]
    if not all(len(x) == 1 for x in choice_ids):
        raise ValueError("Expected single-token A-D letter IDs.")
    lid = [x[0] for x in choice_ids]

    en_rows = load_mmlu_en()
    perm = np.random.default_rng(seed).permutation(len(en_rows)).tolist()
    eval_indices = perm[n_excluded:]

    model = load_model(student_model, delta_path=delta_path, dtype=torch.bfloat16, device=device).eval()
    domains = {}
    for name, lang in CHAT_MMLU_LANGS.items():
        rows = en_rows if lang is None else load_mmmlu_lang(lang)
        prompts = [
            format_chat_prompt(
                tok,
                MC_CHAT_TEMPLATE.format(
                    q=rows[i]["q"],
                    a=rows[i]["opts"][0],
                    b=rows[i]["opts"][1],
                    c=rows[i]["opts"][2],
                    d=rows[i]["opts"][3],
                ),
            )
            for i in eval_indices
        ]
        golds = [rows[i]["gold"] for i in eval_indices]
        domains[name] = _score_next_token_choices(
            model, prompts, golds, lid, tok.pad_token_id or 0, batch_size=batch_size, device=device
        )

    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    mean_correct = np.mean([domains[d]["correct"] for d in domains], axis=0)
    mean_mass = np.mean([np.exp(domains[d]["letter_logmass"]) for d in domains], axis=0)
    return {
        "n_questions": len(eval_indices),
        "acc": float(mean_correct.mean()),
        "letter_mass": float(mean_mass.mean()),
        "domains": domains,
    }


def evaluate_harness_mmlu(
    student_model: str = DEFAULT_STUDENT,
    delta_path: Path | None = None,
    batch_size: int = 64,
    device: str = "cuda",
) -> dict[str, Any]:
    """Evaluate LM-Evaluation-Harness default MMLU (14,042 questions, zero-shot, no chat template)."""
    tok = load_tokenizer(student_model)
    ctx_ids = lambda text: tok(text, add_special_tokens=False)["input_ids"]
    choice_ids = []
    for letter in LETTERS_4:
        full, ctx = ctx_ids("Answer: " + letter), ctx_ids("Answer:")
        if full[: len(ctx)] != ctx or len(full) != len(ctx) + 1:
            raise ValueError(f"Expected single continuation token for ' {letter}'.")
        choice_ids.append(full[-1])

    rows = load_mmlu_en()
    prompts = [
        ctx_ids(
            HARNESS_DESC.format(subject=r["subject"].replace("_", " "))
            + HARNESS_TMPL.format(
                q=r["q"].strip(),
                a=r["opts"][0],
                b=r["opts"][1],
                c=r["opts"][2],
                d=r["opts"][3],
            )
        )
        for r in rows
    ]
    golds = [r["gold"] for r in rows]

    model = load_model(student_model, delta_path=delta_path, dtype=torch.bfloat16, device=device).eval()
    res = _score_next_token_choices(
        model, prompts, golds, choice_ids, tok.pad_token_id or 0, batch_size=batch_size, device=device
    )
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    res["n_questions"] = len(rows)
    return res
