#!/usr/bin/env bash
# End-to-end reproduction of "Predicting Off-Task Drift with Fisher Information".
# Usage:
#   WORK=./work bash scripts/reproduce_all.sh                 # Main Tables 1-2 + App. A, B.1, C (core)
#   WORK=./work bash scripts/reproduce_all.sh --full-appendix # Also App. B.3 (OPD swap) & App. C (MMLU-Pro, Safety)
set -euo pipefail

WORK="${WORK:-./work}"
FULL_APPENDIX="${1:-}"

# 1. Download datasets, generate teacher math solutions, and sample fixed reference contexts.
python scripts/01_prepare_data.py --work "$WORK"

# 2. Estimate diagonal Fisher vectors (+ split-half stability check).
python scripts/02_estimate_fisher.py --work "$WORK" --split_half

# 3. Build the five controlled masks, random baselines, domain-swap mask, and pre-training forecast.
python scripts/03_build_masks.py --work "$WORK"

# 4. Train Table 1 five-mask arms (3 seeds, shared lr = 2.7e-5).
for MASK in protect low_band high_band layout anti; do
  for SEED in 0 1 2; do
    python scripts/04_train.py \
      --work "$WORK" --name "${MASK}_s${SEED}" \
      --method masked_sft --mask "$MASK" --lr 2.7e-5 --seed "$SEED"
  done
done

# 5. Train Table 2 matched-gain baselines (3 seeds each).
for SEED in 0 1 2; do
  python scripts/04_train.py --work "$WORK" --name "same_pool_random_s${SEED}" \
    --method masked_sft --mask same_pool_random --lr 2.27e-5 --seed "$SEED"
  python scripts/04_train.py --work "$WORK" --name "data_free_random_s${SEED}" \
    --method masked_sft --mask data_free_random --lr 2.5e-5 --seed "$SEED"
  python scripts/04_train.py --work "$WORK" --name "lora_r64_s${SEED}" \
    --method lora --lora_rank 64 --lr 7.8e-5 --seed "$SEED"
  python scripts/04_train.py --work "$WORK" --name "full_sft_s${SEED}" \
    --method full_sft --lr 8.0e-7 --seed "$SEED"
  python scripts/04_train.py --work "$WORK" --name "kl_replay_s${SEED}" \
    --method replay --replay_weight 20.0 --lr 5.0e-6 --seed "$SEED"
done

# 6. Evaluate init + all trained checkpoints on KL drift, HARP, Chat MMLU, Harness MMLU, and BFCL.
ALL_ARMS="init"
for ARM in protect low_band high_band layout anti same_pool_random data_free_random lora_r64 full_sft kl_replay; do
  for SEED in 0 1 2; do
    ALL_ARMS="${ALL_ARMS},${ARM}_s${SEED}"
  done
done

python scripts/05_evaluate.py \
  --work "$WORK" \
  --names "$ALL_ARMS" \
  --metrics kl,harp,mmlu_chat,mmlu_harness,bfcl \
  --harp_split confirm

# 7. Optional full appendix evaluations (Appendix B.3 OPD swap, Appendix C MMLU-Pro, Safety).
if [[ "$FULL_APPENDIX" == "--full-appendix" ]]; then
  for MASK in protect gsm8k_protect same_pool_random; do
    for SEED in 0 1; do
      python scripts/04_train.py --work "$WORK" --name "opd_${MASK}_s${SEED}" --method opd --mask "$MASK" --lr 2.7e-5 --seed "$SEED"
      python scripts/05_evaluate.py --work "$WORK" --names "opd_${MASK}_s${SEED}" --metrics kl
    done
  done
  SEED0_ARMS="init,protect_s0,same_pool_random_s0,data_free_random_s0,lora_r64_s0,full_sft_s0,kl_replay_s0"
  python scripts/05_evaluate.py --work "$WORK" --names "$SEED0_ARMS" --metrics mmlu_pro,safety
fi

# 8. Aggregate seeds, compute paired bootstrap CIs, and print Tables 1 and 2.
python scripts/06_summarize.py --work "$WORK"
