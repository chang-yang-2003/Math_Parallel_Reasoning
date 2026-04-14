#!/usr/bin/env bash
# ============================================================================
# TRL SFT launcher for Qwen3-4B math graph planner (single-GPU LoRA)
#
# All hyperparameters are overridable via environment variables.
# ============================================================================
set -euo pipefail

export PYTHONUNBUFFERED=1

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-4B}"
TRAIN_FILE="${TRAIN_FILE:-./data/trl_sft/train.parquet}"
VAL_FILE="${VAL_FILE:-./data/trl_sft/val.parquet}"
SAVE_DIR="${SAVE_DIR:-./checkpoints/qwen3_4b_graph_planner_lora}"
MAX_LEN="${MAX_LEN:-3072}"
LR="${LR:-5e-5}"
EPOCHS="${EPOCHS:-2}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-2}"
MAX_STEPS="${MAX_STEPS:--1}"
SAVE_STEPS="${SAVE_STEPS:-500}"
EVAL_STEPS="${EVAL_STEPS:-500}"
LOGGING_STEPS="${LOGGING_STEPS:-100}"

EXTRA_ARGS=("$@")

if [ ! -f "${TRAIN_FILE}" ]; then
  echo "Train parquet does not exist: ${TRAIN_FILE}" >&2
  echo "Run the converter first: python3 tools/convert_graph_json_to_trl_sft.py --input_path ./data --output_dir ./data/trl_sft" >&2
  exit 1
fi

if [ ! -f "${VAL_FILE}" ]; then
  echo "Val parquet does not exist: ${VAL_FILE}" >&2
  exit 1
fi

mkdir -p "${SAVE_DIR}"

cat <<EOF
=========================================
 TRL SFT config
=========================================
  MODEL_NAME=${MODEL_NAME}
  TRAIN_FILE=${TRAIN_FILE}
  VAL_FILE=${VAL_FILE}
  SAVE_DIR=${SAVE_DIR}
  MAX_LEN=${MAX_LEN}
  LR=${LR}
  EPOCHS=${EPOCHS}
  LORA_RANK=${LORA_RANK}
  LORA_ALPHA=${LORA_ALPHA}
  MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE}
  GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS}
  MAX_STEPS=${MAX_STEPS}
  SAVE_STEPS=${SAVE_STEPS}
  EVAL_STEPS=${EVAL_STEPS}
  LOGGING_STEPS=${LOGGING_STEPS}
  EXTRA_ARGS=${EXTRA_ARGS[*]:-<none>}

EOF

python3 scripts/train_sft.py \
  --model_name "${MODEL_NAME}" \
  --train_file "${TRAIN_FILE}" \
  --val_file "${VAL_FILE}" \
  --output_dir "${SAVE_DIR}" \
  --max_length "${MAX_LEN}" \
  --lr "${LR}" \
  --epochs "${EPOCHS}" \
  --lora_rank "${LORA_RANK}" \
  --lora_alpha "${LORA_ALPHA}" \
  --micro_batch_size "${MICRO_BATCH_SIZE}" \
  --grad_accum_steps "${GRAD_ACCUM_STEPS}" \
  --max_steps "${MAX_STEPS}" \
  --save_steps "${SAVE_STEPS}" \
  --eval_steps "${EVAL_STEPS}" \
  --logging_steps "${LOGGING_STEPS}" \
  "${EXTRA_ARGS[@]}"
