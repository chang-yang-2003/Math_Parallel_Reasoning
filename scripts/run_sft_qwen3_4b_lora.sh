#!/usr/bin/env bash
set -euo pipefail

# Local VeRL API notes for this checkout:
# - SFT entrypoint is `verl.trainer.fsdp_sft_trainer`, not `verl.trainer.sft_trainer`.
# - Base model path key is `model.partial_pretrain`, not `model.path`.
# - Multiturn messages key is `data.multiturn.messages_key`, not top-level `data.messages_key`.
# - FSDP backend is selected by `model.strategy=fsdp`.

export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1

NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-4B}"
TRAIN_FILE="${TRAIN_FILE:-./data/verl_sft/train.parquet}"
VAL_FILE="${VAL_FILE:-./data/verl_sft/val.parquet}"
SAVE_DIR="${SAVE_DIR:-./checkpoints/qwen3_4b_graph_planner_lora}"
MAX_LEN="${MAX_LEN:-3072}"
LR="${LR:-5e-5}"
EPOCHS="${EPOCHS:-2}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
MICRO_BATCH_SIZE_PER_GPU="${MICRO_BATCH_SIZE_PER_GPU:-1}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-2}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-true}"
RESUME_MODE="${RESUME_MODE:-disable}"
PROJECT_NAME="${PROJECT_NAME:-graph-planner-sft}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3-4b-planner-lora-1x4090}"

EXTRA_ARGS=("$@")

if ! command -v torchrun >/dev/null 2>&1; then
  echo "torchrun not found in PATH." >&2
  exit 1
fi

# Only check existence for local paths; HF hub IDs (e.g. "Qwen/Qwen3-4B") are resolved at runtime
if [[ "${MODEL_PATH}" == /* || "${MODEL_PATH}" == ./* ]] && [ ! -e "${MODEL_PATH}" ]; then
  echo "Model path does not exist: ${MODEL_PATH}" >&2
  exit 1
fi

if [ ! -f "${TRAIN_FILE}" ]; then
  echo "Train parquet does not exist: ${TRAIN_FILE}" >&2
  exit 1
fi

if [ ! -f "${VAL_FILE}" ]; then
  echo "Val parquet does not exist: ${VAL_FILE}" >&2
  exit 1
fi

if [ $((TRAIN_BATCH_SIZE % NPROC_PER_NODE)) -ne 0 ]; then
  echo "TRAIN_BATCH_SIZE must be divisible by NPROC_PER_NODE." >&2
  exit 1
fi

LOCAL_TRAIN_BATCH_SIZE=$((TRAIN_BATCH_SIZE / NPROC_PER_NODE))
if [ $((LOCAL_TRAIN_BATCH_SIZE % MICRO_BATCH_SIZE_PER_GPU)) -ne 0 ]; then
  echo "After VeRL normalizes by data parallel size, local train batch must be divisible by MICRO_BATCH_SIZE_PER_GPU." >&2
  echo "Computed local train batch: ${LOCAL_TRAIN_BATCH_SIZE}" >&2
  exit 1
fi

mkdir -p "${SAVE_DIR}"

cat <<EOF
Resolved VeRL SFT config
  NPROC_PER_NODE=${NPROC_PER_NODE}
  MODEL_PATH=${MODEL_PATH}
  TRAIN_FILE=${TRAIN_FILE}
  VAL_FILE=${VAL_FILE}
  SAVE_DIR=${SAVE_DIR}
  MAX_LEN=${MAX_LEN}
  LR=${LR}
  EPOCHS=${EPOCHS}
  LORA_RANK=${LORA_RANK}
  LORA_ALPHA=${LORA_ALPHA}
  MICRO_BATCH_SIZE_PER_GPU=${MICRO_BATCH_SIZE_PER_GPU}
  TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE}
  LOCAL_TRAIN_BATCH_SIZE_AFTER_DP=${LOCAL_TRAIN_BATCH_SIZE}
  TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE}
  RESUME_MODE=${RESUME_MODE}
  PROJECT_NAME=${PROJECT_NAME}
  EXPERIMENT_NAME=${EXPERIMENT_NAME}
  ULYSSES_SEQUENCE_PARALLEL_SIZE=1
  USE_REMOVE_PADDING=false
  EXTRA_ARGS=${EXTRA_ARGS[*]:-<none>}
EOF

torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE}" \
  -m verl.trainer.fsdp_sft_trainer \
  data.train_files="${TRAIN_FILE}" \
  data.val_files="${VAL_FILE}" \
  data.multiturn.enable=true \
  data.multiturn.messages_key=messages \
  data.train_batch_size="${TRAIN_BATCH_SIZE}" \
  data.micro_batch_size_per_gpu="${MICRO_BATCH_SIZE_PER_GPU}" \
  data.max_length="${MAX_LEN}" \
  data.truncation=right \
  model.partial_pretrain="${MODEL_PATH}" \
  model.trust_remote_code="${TRUST_REMOTE_CODE}" \
  model.strategy=fsdp \
  model.fsdp_config.model_dtype=bf16 \
  model.enable_gradient_checkpointing=true \
  model.lora_rank="${LORA_RANK}" \
  model.lora_alpha="${LORA_ALPHA}" \
  model.target_modules=all-linear \
  optim.lr="${LR}" \
  trainer.total_epochs="${EPOCHS}" \
  trainer.logger=console \
  trainer.default_local_dir="${SAVE_DIR}" \
  trainer.project_name="${PROJECT_NAME}" \
  trainer.experiment_name="${EXPERIMENT_NAME}" \
  trainer.resume_mode="${RESUME_MODE}" \
  trainer.checkpoint.save_contents=[model,optimizer,extra,hf_model] \
  ulysses_sequence_parallel_size=1 \
  use_remove_padding=false \
  "${EXTRA_ARGS[@]}"
