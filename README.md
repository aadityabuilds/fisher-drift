# Predicting Off-Task Drift with Fisher Information

Reproducible code for **"Predicting Off-Task Drift with Fisher Information"** (Qwen3-1.7B math post-training). Every table in the paper (Tables 1–6 across the main paper and Appendices A–C; the paper contains no figures) is generated from this codebase with pinned dependencies and fixed random seeds.

## Repository Layout

```text
requirements.txt            # Pinned runtime and test dependencies
pyproject.toml              # Package metadata with identical pinned versions
configs/
  paper_defaults.json       # Exact hyperparameters, learning rates, seeds, and eval sizes
src/fisher_drift/
  modeling.py               # Model/tokenizer loading (Qwen3-1.7B), FlatParams, delta I/O, LoRA
  data.py                   # DAPO-Math-17k, UltraFeedback, Dolly, HARP, MMLU/MMMLU, GSM8K loaders
  fisher.py                 # Diagonal Fisher estimation, split-half overlap, Fisher shares
  masks.py                  # Controlled 5-mask family, random baselines, pre-training drift forecast
  train.py                  # Unified trainer: masked SFT, full SFT, LoRA (r=64), KL replay, OPD
  stats.py                  # Paired bootstrap confidence intervals (90% accuracy, 95% KL ratio)
  eval/
    kl.py                   # Exact token-level forward KL(pi_0 || pi_updated) on fixed prefixes
    harp.py                 # HARP math evaluation (dev, confirmation, fresh splits)
    mmlu.py                 # Chat-template 4-language MMLU (12,986 q) & harness MMLU (14,042 q)
    bfcl.py                 # BFCL v3 simple (400 items, auto-downloaded, AST grader)
    behavior.py             # Appendix C: MMLU-Pro and Safety (HarmBench + XSTest)
scripts/
  01_prepare_data.py        # Build splits, teacher math solutions, and fixed reference contexts
  02_estimate_fisher.py     # Estimate diagonal Fisher vectors + split-half overlap diagnostic
  03_build_masks.py         # Construct masks and write pre-training Fisher-share forecast
  04_train.py               # Train any arm (Table 1 masks, Table 2 baselines, Appendix B.3 OPD)
  05_evaluate.py            # Run KL drift, HARP, MMLU, BFCL, MMLU-Pro, and Safety
  06_summarize.py           # Aggregate seeds, compute paired CIs, and output paper tables
  reproduce_all.sh          # One-command reproduction pipeline (main or --full-appendix)
tests/
  test_core.py              # Fast CPU unit tests for core math, masking, grading, and CIs
```

## Setup (Pinned Environment)

Requires Python 3.10–3.12 and a CUDA GPU (40 GB+ recommended, e.g., A100) for training and vLLM evaluation. All datasets (including BFCL v3, MMLU/MMMLU, HARP, UltraFeedback, Dolly, HarmBench, and XSTest) download automatically from HuggingFace.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

Verify the installation with the CPU unit tests (no GPU required):

```bash
pytest -v
```

## Fixed Seeds

Every stochastic stage uses explicit fixed seeds recorded in `configs/paper_defaults.json` and the scripts:

- **HARP 3-way split & mask construction:** `seed = 0`
- **Training arms (Tables 1 & 2):** `seeds = [0, 1, 2]` (replay shuffle seeded at `78151 + seed`)
- **Chat-template MMLU question permutation:** `seed = 114`
- **HARP per-problem decoding:** deterministic SHA-256 hash of problem ID (`T = 1.0`, `top_p = 1.0`)
- **Bootstrap confidence intervals:** `seed = 0`, `2,000` paired resamples

## Reproducing Every Table in the Paper

Run the full main-paper pipeline (Tables 1–2 and core Appendices A, B.1, C):

```bash
WORK=./work bash scripts/reproduce_all.sh
```

Or include all appendix evaluations (Appendix B.3 OPD domain swap and Appendix C MMLU-Pro and Safety):

```bash
WORK=./work bash scripts/reproduce_all.sh --full-appendix
```

### Paper Table Mapping

| Paper Table | Script(s) | Output |
|---|---|---|
| **Table 1** (Five-mask forecast & results) | `03_build_masks.py`, `04_train.py`, `05_evaluate.py`, `06_summarize.py` | `work/results/paper_summary.json` (`table1`) |
| **Table 2** (Matched-gain method comparison) | `04_train.py`, `05_evaluate.py`, `06_summarize.py` | `work/results/paper_summary.json` (`table2`) |
| **Table 3** (Appendix A setup) | `configs/paper_defaults.json`, `02_estimate_fisher.py --split_half` | `work/fisher/meta.json` |
| **Table 4** (Appendix B.1 five-mask CIs) | `05_evaluate.py --metrics kl`, `06_summarize.py` | UF & Dolly KL ratios with 95% CIs |
| **Table 5** (Appendix B.3 domain swap) | `04_train.py --method opd`, `05_evaluate.py --metrics kl` | `work/results/kl_opd_*.json` |
| **Table 6** (Appendix C objective & behavior) | `05_evaluate.py --metrics mmlu_chat,mmlu_harness,bfcl,mmlu_pro,safety` | `work/results/{mmlu_*,bfcl_*,safety_*}.json` |
