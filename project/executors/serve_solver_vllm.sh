#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export PYTHONPATH="$(pwd)${PYTHONPATH:+:${PYTHONPATH}}"

# Solver can use a dedicated model distinct from the planner/verifier base.
SOLVER_MODEL_PATH="${SOLVER_MODEL_PATH:-${MODEL_PATH:-${BASE_MODEL_PATH:-/root/autodl-tmp/models/Qwen3-4B-Thinking-2507}}}"
PORT="${PORT:-8102}"
HOST="${HOST:-0.0.0.0}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
DTYPE="${DTYPE:-bfloat16}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-solver}"
REASONING_PARSER="${REASONING_PARSER:-}"

cmd=(
  vllm serve "${SOLVER_MODEL_PATH}"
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
