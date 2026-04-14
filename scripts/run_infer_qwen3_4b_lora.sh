#!/usr/bin/env bash
# ============================================================================
# LoRA inference launcher for the Qwen3-4B graph planner.
#
# Usage:
#   PROBLEM="..." bash scripts/run_infer_qwen3_4b_lora.sh
#   PROBLEM_FILE=./problem.txt ADAPTER_PATH=/path/to/adapter bash scripts/run_infer_qwen3_4b_lora.sh
# ============================================================================
set -euo pipefail

export PYTHONUNBUFFERED=1

ADAPTER_PATH="${ADAPTER_PATH:-./checkpoints/qwen3_4b_graph_planner_lora}"
BASE_MODEL="${BASE_MODEL:-}"
TOKENIZER_PATH="${TOKENIZER_PATH:-}"
BUDGET="${BUDGET:-mid}"
PROBLEM="${PROBLEM:-}"
PROBLEM_FILE="${PROBLEM_FILE:-}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
TEMPERATURE="${TEMPERATURE:-0.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:-50}"
REPETITION_PENALTY="${REPETITION_PENALTY:-1.0}"
DTYPE="${DTYPE:-auto}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
OUTPUT_FILE="${OUTPUT_FILE:-}"

EXTRA_ARGS=("$@")

if [ ! -d "${ADAPTER_PATH}" ]; then
  echo "Adapter path does not exist: ${ADAPTER_PATH}" >&2
  exit 1
fi

if [ -n "${PROBLEM}" ] && [ -n "${PROBLEM_FILE}" ]; then
  echo "Set only one of PROBLEM or PROBLEM_FILE." >&2
  exit 1
fi

if [ -z "${PROBLEM}" ] && [ -z "${PROBLEM_FILE}" ]; then
  echo "Please set PROBLEM or PROBLEM_FILE." >&2
  exit 1
fi

CMD=(
  python3 scripts/infer_sft_lora.py
  --adapter_path "${ADAPTER_PATH}"
  --budget "${BUDGET}"
  --max_new_tokens "${MAX_NEW_TOKENS}"
  --temperature "${TEMPERATURE}"
  --top_p "${TOP_P}"
  --top_k "${TOP_K}"
  --repetition_penalty "${REPETITION_PENALTY}"
  --dtype "${DTYPE}"
  --device_map "${DEVICE_MAP}"
)

if [ -n "${BASE_MODEL}" ]; then
  CMD+=(--base_model "${BASE_MODEL}")
fi

if [ -n "${TOKENIZER_PATH}" ]; then
  CMD+=(--tokenizer_path "${TOKENIZER_PATH}")
fi

if [ -n "${PROBLEM}" ]; then
  CMD+=(--problem "${PROBLEM}")
else
  CMD+=(--problem_file "${PROBLEM_FILE}")
fi

if [ -n "${OUTPUT_FILE}" ]; then
  CMD+=(--output_file "${OUTPUT_FILE}")
fi

CMD+=("${EXTRA_ARGS[@]}")

cat <<EOF
=========================================
 LoRA inference config
=========================================
  ADAPTER_PATH=${ADAPTER_PATH}
  BASE_MODEL=${BASE_MODEL:-<auto from adapter>}
  TOKENIZER_PATH=${TOKENIZER_PATH:-<auto>}
  BUDGET=${BUDGET}
  PROBLEM=${PROBLEM:+<inline>}
  PROBLEM_FILE=${PROBLEM_FILE:-<none>}
  MAX_NEW_TOKENS=${MAX_NEW_TOKENS}
  TEMPERATURE=${TEMPERATURE}
  TOP_P=${TOP_P}
  TOP_K=${TOP_K}
  REPETITION_PENALTY=${REPETITION_PENALTY}
  DTYPE=${DTYPE}
  DEVICE_MAP=${DEVICE_MAP}
  OUTPUT_FILE=${OUTPUT_FILE:-<stdout only>}
  EXTRA_ARGS=${EXTRA_ARGS[*]:-<none>}
=========================================
EOF

"${CMD[@]}"
