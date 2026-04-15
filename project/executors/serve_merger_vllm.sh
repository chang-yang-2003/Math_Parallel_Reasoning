#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export PYTHONPATH="$(pwd)${PYTHONPATH:+:${PYTHONPATH}}"

# Merger uses the fully available 0,1 pair by default.
MERGER_MODEL_PATH="${MERGER_MODEL_PATH:-${MODEL_PATH:-/root/autodl-tmp/models/qwen3-4b-instruct}}"
PORT="${PORT:-8103}"
HOST="${HOST:-0.0.0.0}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
DTYPE="${DTYPE:-bfloat16}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-merger}"
REASONING_PARSER="${REASONING_PARSER:-}"

cmd=(
  vllm serve "${MERGER_MODEL_PATH}"
  --host "${HOST}"
  --port "${PORT}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}"
  --max-model-len "${MAX_MODEL_LEN}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
  --dtype "${DTYPE}"
  --trust-remote-code
)

if [[ -n "${REASONING_PARSER}" ]]; then
  cmd+=(--reasoning-parser "${REASONING_PARSER}")
fi

exec "${cmd[@]}"
