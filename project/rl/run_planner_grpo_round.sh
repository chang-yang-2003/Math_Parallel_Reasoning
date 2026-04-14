#!/usr/bin/env bash
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$(pwd)${PYTHONPATH:+:${PYTHONPATH}}"

ROUND_ID="${ROUND_ID:-1}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-/root/autodl-tmp/models/qwen3-4b-instruct}"
INIT_LORA_PATH="${INIT_LORA_PATH:-}"
TRAIN_FILE="${TRAIN_FILE:-data/processed/planner_rl.parquet}"
VAL_FILE="${VAL_FILE:-${TRAIN_FILE}}"
OUTPUT_DIR="${OUTPUT_DIR:-planner/checkpoints/round_${ROUND_ID}_planner}"
FINAL_CHECKPOINT_DIR="${FINAL_CHECKPOINT_DIR:-${OUTPUT_DIR}/final_adapter}"
GROUP_SIZE="${GROUP_SIZE:-8}"
TRAIN_SAMPLES="${TRAIN_SAMPLES:-1000}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-1024}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-${TRAIN_BATCH_SIZE}}"
PPO_MICRO_BATCH_SIZE_PER_GPU="${PPO_MICRO_BATCH_SIZE_PER_GPU:-1}"
ROLLOUT_LOGPROB_MICRO_BATCH_SIZE_PER_GPU="${ROLLOUT_LOGPROB_MICRO_BATCH_SIZE_PER_GPU:-1}"
REF_LOGPROB_MICRO_BATCH_SIZE_PER_GPU="${REF_LOGPROB_MICRO_BATCH_SIZE_PER_GPU:-1}"
PPO_EPOCHS="${PPO_EPOCHS:-1}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.001}"
TEMPERATURE="${TEMPERATURE:-0.8}"
TOP_P="${TOP_P:-0.95}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.72}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
# Cap vllm rollout's max_model_len to avoid it defaulting to the model's full
# 256K context window. On this 96G setup, 8K gives enough room for longer
# prompts while keeping the rollout cache bounded; override lower on tight GPUs.
ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-8192}"
# CPU offloads for tight 24G GPU budgets. With actor + ref + vllm rollout
# colocated on the same 2 cards, the actor's update_weights step OOMs unless
# the ref model and (optionally) actor params/optimizer are offloaded to CPU.
# Set to "False" to disable when running on bigger cards (A100/H100).
ACTOR_PARAM_OFFLOAD="${ACTOR_PARAM_OFFLOAD:-True}"
ACTOR_OPTIMIZER_OFFLOAD="${ACTOR_OPTIMIZER_OFFLOAD:-True}"
REF_PARAM_OFFLOAD="${REF_PARAM_OFFLOAD:-True}"
# When True, LoRA gets merged into base weights for the vllm rollout, which
# lets vllm sleep at level=2 (releasing weights too) between RL steps. Costs
# extra weight-transfer time per step but eliminates the actor+vllm coexistence
# OOM on 24G cards. Set to "False" on bigger cards to keep faster LoRA-only sync.
LORA_MERGE="${LORA_MERGE:-False}"
SAVE_FREQ="${SAVE_FREQ:-5}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"

if (( PPO_MINI_BATCH_SIZE > TRAIN_BATCH_SIZE )); then
  echo "Clamping PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE} to TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE}" >&2
  PPO_MINI_BATCH_SIZE="${TRAIN_BATCH_SIZE}"
fi

mkdir -p "${OUTPUT_DIR}"

CONFIG_CMD=(
  python3 -m project.rl.build_verl_config
  --output_file "${OUTPUT_DIR}/verl_config.json"
  --round_id "${ROUND_ID}"
  --base_model_path "${BASE_MODEL_PATH}"
  --train_file "${TRAIN_FILE}"
  --val_file "${VAL_FILE}"
  --output_dir "${OUTPUT_DIR}"
  --group_size "${GROUP_SIZE}"
  --train_samples "${TRAIN_SAMPLES}"
  --max_prompt_length "${MAX_PROMPT_LENGTH}"
  --max_response_length "${MAX_RESPONSE_LENGTH}"
  --learning_rate "${LEARNING_RATE}"
  --lora_rank "${LORA_RANK}"
  --lora_alpha "${LORA_ALPHA}"
  --train_batch_size "${TRAIN_BATCH_SIZE}"
  --ppo_mini_batch_size "${PPO_MINI_BATCH_SIZE}"
  --ppo_micro_batch_size_per_gpu "${PPO_MICRO_BATCH_SIZE_PER_GPU}"
  --rollout_log_prob_micro_batch_size_per_gpu "${ROLLOUT_LOGPROB_MICRO_BATCH_SIZE_PER_GPU}"
  --ref_log_prob_micro_batch_size_per_gpu "${REF_LOGPROB_MICRO_BATCH_SIZE_PER_GPU}"
  --ppo_epochs "${PPO_EPOCHS}"
  --kl_loss_coef "${KL_LOSS_COEF}"
  --temperature "${TEMPERATURE}"
  --top_p "${TOP_P}"
  --gpu_memory_utilization "${GPU_MEMORY_UTILIZATION}"
  --max_num_seqs "${MAX_NUM_SEQS}"
  --max_num_batched_tokens "${MAX_NUM_BATCHED_TOKENS}"
  --save_freq "${SAVE_FREQ}"
  --total_epochs "${TOTAL_EPOCHS}"
)
if [[ -n "${INIT_LORA_PATH}" ]]; then
  CONFIG_CMD+=(--init_lora_path "${INIT_LORA_PATH}")
fi
"${CONFIG_CMD[@]}"

CMD=(
  python3 -m verl.trainer.main_ppo
  "data.train_files=${TRAIN_FILE}"
  "data.val_files=${VAL_FILE}"
  "data.prompt_key=prompt"
  "data.reward_fn_key=data_source"
  "data.train_batch_size=${TRAIN_BATCH_SIZE}"
  "data.max_prompt_length=${MAX_PROMPT_LENGTH}"
  "data.max_response_length=${MAX_RESPONSE_LENGTH}"
  "data.shuffle=True"
  "data.return_raw_chat=True"
  "data.return_full_prompt=False"
  "data.filter_overlong_prompts=False"
  "data.truncation=right"
  "data.trust_remote_code=True"
  "actor_rollout_ref.model.path=${BASE_MODEL_PATH}"
  "actor_rollout_ref.model.trust_remote_code=True"
  "+actor_rollout_ref.model.override_config.attn_implementation=sdpa"
  "actor_rollout_ref.model.lora_rank=${LORA_RANK}"
  "actor_rollout_ref.model.lora_alpha=${LORA_ALPHA}"
  "actor_rollout_ref.model.target_modules=all-linear"
  "actor_rollout_ref.model.lora.merge=${LORA_MERGE}"
  "actor_rollout_ref.actor.strategy=fsdp"
  "actor_rollout_ref.actor.fsdp_config.param_offload=${ACTOR_PARAM_OFFLOAD}"
  "actor_rollout_ref.actor.fsdp_config.optimizer_offload=${ACTOR_OPTIMIZER_OFFLOAD}"
  "actor_rollout_ref.ref.fsdp_config.param_offload=${REF_PARAM_OFFLOAD}"
  "actor_rollout_ref.actor.optim.lr=${LEARNING_RATE}"
  "actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}"
  "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU}"
  "actor_rollout_ref.actor.ppo_epochs=${PPO_EPOCHS}"
  "actor_rollout_ref.actor.use_kl_loss=True"
  "actor_rollout_ref.actor.kl_loss_coef=${KL_LOSS_COEF}"
  "actor_rollout_ref.actor.kl_loss_type=low_var_kl"
  "actor_rollout_ref.actor.checkpoint.save_contents=['model','extra']"
  "actor_rollout_ref.rollout.name=vllm"
  "actor_rollout_ref.rollout.temperature=${TEMPERATURE}"
  "actor_rollout_ref.rollout.top_p=${TOP_P}"
  "actor_rollout_ref.rollout.n=${GROUP_SIZE}"
  "actor_rollout_ref.rollout.tensor_model_parallel_size=2"
  "actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}"
  "actor_rollout_ref.rollout.max_num_seqs=${MAX_NUM_SEQS}"
  "actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS}"
  "actor_rollout_ref.rollout.max_model_len=${ROLLOUT_MAX_MODEL_LEN}"
  "actor_rollout_ref.rollout.load_format=safetensors"
  "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${ROLLOUT_LOGPROB_MICRO_BATCH_SIZE_PER_GPU}"
  "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${REF_LOGPROB_MICRO_BATCH_SIZE_PER_GPU}"
  "custom_reward_function.path=$(pwd)/project/reward/planner_reward.py"
  "custom_reward_function.name=compute_score"
  "algorithm.adv_estimator=grpo"
  "algorithm.gamma=1.0"
  "algorithm.lam=1.0"
  "algorithm.use_kl_in_reward=False"
  "trainer.logger=['console']"
  "trainer.project_name=planner_grpo_auto"
  "trainer.experiment_name=round_${ROUND_ID}"
  "trainer.val_before_train=False"
  "trainer.default_local_dir=${OUTPUT_DIR}/run"
  "trainer.default_hdfs_dir=null"
  "trainer.n_gpus_per_node=2"
  "trainer.nnodes=1"
  "trainer.save_freq=${SAVE_FREQ}"
  "trainer.test_freq=-1"
  "trainer.total_epochs=${TOTAL_EPOCHS}"
  "trainer.max_actor_ckpt_to_keep=2"
)

if [[ -n "${INIT_LORA_PATH}" ]]; then
  CMD+=("actor_rollout_ref.model.lora_adapter_path=${INIT_LORA_PATH}")
fi

# Note:
# VeRL CLI keys do change across versions. The overrides above match recent 0.5.x / 0.6.x style builds.
# If your installed version uses different key names, adapt the overrides while keeping the same semantics.
"${CMD[@]}"

mkdir -p "${FINAL_CHECKPOINT_DIR}"

# First try to find a HF-format adapter directly (older verl versions or merged
# checkpoints land here). If absent, fall back to converting verl's native FSDP
# checkpoint via `verl model_merger merge`, which writes adapter_config.json +
# adapter_model.safetensors under <target>/lora_adapter/.
LATEST_ADAPTER_DIR="$(python3 - <<'PY' "${OUTPUT_DIR}/run"
import sys
from pathlib import Path

root = Path(sys.argv[1])
candidates = []
for path in root.rglob("adapter_model.safetensors"):
    candidates.append(path.parent)
if not candidates:
    for path in root.rglob("adapter_config.json"):
        candidates.append(path.parent)
if not candidates:
    print("")
else:
    candidates = sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True)
    print(candidates[0])
PY
)"

if [[ -z "${LATEST_ADAPTER_DIR}" ]]; then
  # No HF-format adapter found. Look for verl's native FSDP checkpoint
  # (model_world_size_*_rank_*.pt under global_step_N/actor) and convert it.
  LATEST_VERL_CHECKPOINT="$(python3 - <<'PY' "${OUTPUT_DIR}/run"
import sys
from pathlib import Path

root = Path(sys.argv[1])
candidates = []
for path in root.glob("global_step_*/actor"):
    if list(path.glob("model_world_size_*_rank_*.pt")):
        candidates.append(path)
if not candidates:
    print("")
else:
    candidates = sorted(candidates, key=lambda p: int(p.parent.name.split("_")[-1]))
    print(candidates[-1])
PY
  )"

  if [[ -z "${LATEST_VERL_CHECKPOINT}" ]]; then
    echo "Could not find a saved planner LoRA adapter under ${OUTPUT_DIR}/run" >&2
    exit 1
  fi

  MERGE_DIR="${OUTPUT_DIR}/merged"
  rm -rf "${MERGE_DIR}"
  echo "Converting verl FSDP checkpoint at ${LATEST_VERL_CHECKPOINT} -> ${MERGE_DIR}"
  python3 -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "${LATEST_VERL_CHECKPOINT}" \
    --target_dir "${MERGE_DIR}"

  if [[ ! -f "${MERGE_DIR}/lora_adapter/adapter_model.safetensors" ]]; then
    echo "model_merger did not produce ${MERGE_DIR}/lora_adapter/adapter_model.safetensors" >&2
    exit 1
  fi

  LATEST_ADAPTER_DIR="${MERGE_DIR}/lora_adapter"
fi

cp -R "${LATEST_ADAPTER_DIR}/." "${FINAL_CHECKPOINT_DIR}/"
# Patch lora_alpha: verl.model_merger writes lora_alpha=0 when lora_train_meta.json
# is missing, which silently makes the adapter a no-op (alpha/rank scaling -> 0).
# Restore lora_alpha from INIT_LORA_PATH's adapter_config.json.
if [[ -n "${INIT_LORA_PATH}" && -f "${INIT_LORA_PATH}/adapter_config.json" ]]; then
  python3 - <<PY
import json, pathlib
init_cfg = json.load(open("${INIT_LORA_PATH}/adapter_config.json"))
init_alpha = int(init_cfg.get("lora_alpha") or 0)
if init_alpha <= 0:
    raise SystemExit(f"INIT adapter lora_alpha is not positive: {init_alpha}")
for cfg_path in [
    pathlib.Path("${FINAL_CHECKPOINT_DIR}") / "adapter_config.json",
    pathlib.Path("${MERGE_DIR}") / "lora_adapter" / "adapter_config.json" if "${MERGE_DIR:-}" else None,
]:
    if cfg_path is None or not cfg_path.exists():
        continue
    cfg = json.load(open(cfg_path))
    old = cfg.get("lora_alpha")
    if old != init_alpha:
        cfg["lora_alpha"] = init_alpha
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2)
        print(f"Patched lora_alpha {old} -> {init_alpha} in {cfg_path}")
PY
fi
# Bring along tokenizer / chat template files from the merge dir's top level
# (vllm's --lora-modules accepts a bare adapter, but the planner serve script
# loads the tokenizer from the same directory in some configurations).
if [[ -n "${MERGE_DIR:-}" && -d "${MERGE_DIR}" ]]; then
  for f in tokenizer.json tokenizer_config.json chat_template.jinja \
           special_tokens_map.json added_tokens.json merges.txt vocab.json; do
    if [[ -f "${MERGE_DIR}/${f}" && ! -f "${FINAL_CHECKPOINT_DIR}/${f}" ]]; then
      cp "${MERGE_DIR}/${f}" "${FINAL_CHECKPOINT_DIR}/"
    fi
  done
fi
echo "Saved final planner adapter to ${FINAL_CHECKPOINT_DIR}"

# Sparse-checkpoint policy: final_adapter is all we need for downstream rounds;
# delete bulky FSDP native shards + HF merge scratch to keep per-round disk footprint
# in the MB range. Can be disabled with KEEP_RL_SCRATCH=1.
if [[ "${KEEP_RL_SCRATCH:-0}" != "1" ]]; then
  rm -rf "${OUTPUT_DIR}/run"
  if [[ -n "${MERGE_DIR:-}" && -d "${MERGE_DIR}" ]]; then
    rm -rf "${MERGE_DIR}"
  fi
  echo "Pruned RL training scratch (run/ + merged/); keep final_adapter only."
fi
