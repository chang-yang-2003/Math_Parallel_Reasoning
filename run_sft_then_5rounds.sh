#!/usr/bin/env bash
set -euo pipefail

REPO=/root/autodl-tmp/PR_SFT_F
MODEL=/home/wzy/models/qwen3-1.7b
PLANNER_LORA="${REPO}/checkpoints/qwen3_1b7_graph_planner_lora"
VERIFIER_LORA="${REPO}/verifier/checkpoints/round0_verifier_1b7"

LOG_DIR="${REPO}/auto_run_logs"
mkdir -p "$LOG_DIR"
STAMP=$(date +%Y%m%d_%H%M%S)
MASTER_LOG="$LOG_DIR/master_${STAMP}.log"
STATUS_FILE="$LOG_DIR/status_${STAMP}.txt"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MASTER_LOG"; }
mark_fail() { echo "FAILED at stage: $1 ($(date))" > "$STATUS_FILE"; exit 1; }
trap 'rc=$?; [ $rc -ne 0 ] && echo "UNCAUGHT FAIL rc=$rc at line $LINENO ($(date))" > "$STATUS_FILE"' ERR

cd "$REPO"
source /root/miniconda3/etc/profile.d/conda.sh
conda activate verl_yc

# ============================================================================
# 阶段 0: 预检
# ============================================================================
log "=== 阶段 0: 预检 ==="

# 磁盘空间(/Key 盘上项目,至少留 100 GB)
FREE_GB=$(df -BG /Key | awk 'NR==2 {gsub("G",""); print $4}')
log "  /Key 可用空间: ${FREE_GB} GB"
if [ "$FREE_GB" -lt 100 ]; then log "  磁盘 <100 GB,危险"; mark_fail "disk"; fi

# GPU 状态
log "  GPU 状态:"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv | tee -a "$MASTER_LOG"

# 清理残留进程(五轮内部会起 ray/vllm,上次 smoke test 理论上清干净了,兜底)
log "  清理可能的 ray/vllm 残留..."
ray stop --force 2>/dev/null || true
pkill -9 -f 'vllm serve' 2>/dev/null || true
pkill -9 -f 'main_ppo' 2>/dev/null || true
sleep 3

# Round 0 verifier 必须存在
if [ ! -f "${VERIFIER_LORA}/adapter_model.safetensors" ]; then
  log "  round0_verifier_1b7 缺失"; mark_fail "precheck_verifier"
fi

# SFT 训练数据必须存在
if [ ! -f "${REPO}/data/trl_sft/train.parquet" ]; then
  log "  trl_sft/train.parquet 缺失"; mark_fail "precheck_sft_data"
fi

log "  预检全部通过"

# ============================================================================
# 阶段 1: Planner SFT(1.7B)
# ============================================================================
log "=== 阶段 1: Planner SFT ==="

MODEL_NAME="$MODEL" \
SAVE_DIR="$PLANNER_LORA" \
MICRO_BATCH_SIZE=2 \
GRAD_ACCUM_STEPS=2 \
bash scripts/run_sft_qwen3_4b_lora.sh 2>&1 | tee -a "$LOG_DIR/sft_${STAMP}.log"

# 校验 SFT 产物(支持 .safetensors 和 .bin 两种)
SFT_OK=false
for ext in safetensors bin; do
  f="${PLANNER_LORA}/adapter_model.${ext}"
  if [ -s "$f" ]; then
    log "  SFT 产物: $f ($(du -h "$f" | cut -f1))"
    SFT_OK=true
    break
  fi
done
[ "$SFT_OK" = false ] && { log "  SFT 产物缺失"; mark_fail "sft_output"; }

# 跑 RL 之前再清一次进程(SFT 跑完应该没残留,但 torch 有时留僵尸)
pkill -9 -f 'train_sft' 2>/dev/null || true
sleep 2

# ============================================================================
# 阶段 2: run_five_rounds
# ============================================================================
log "=== 阶段 2: run_five_rounds ==="

WANDB_MODE=disabled \
ROLLOUT_MAX_MODEL_LEN=4096 \
python -m project.pipeline.run_five_rounds \
    --base_model_path "$MODEL" \
    --planner_init_checkpoint "$PLANNER_LORA" \
    --verifier_init_checkpoint "$VERIFIER_LORA" \
    --verifier_train_jsonl data/processed/verifier_bootstrap.jsonl \
    --planner_input_roots RL_data/train_filtered_level6.jsonl \
    --verifier_input_roots verifier/data \
    --round_count 5 \
    --rl_train_samples 1000 \
    --refresh_problem_count 256 \
    --planner_rollout_candidates 4 \
    --planner_grpo_group_size 8 \
    --verifier_service_max_model_len 4096 \
    --verifier_max_num_batched_tokens 8192 \
    2>&1 | tee -a "$LOG_DIR/five_rounds_${STAMP}.log"

# ============================================================================
# 阶段 3: 归档 + 成功标记
# ============================================================================
log "=== 阶段 3: 归档 ==="
for i in 1 2 3 4 5; do
    if [ -f "${REPO}/outputs/round_${i}/round_summary.json" ]; then
        log "  Round ${i}: 完成"
    else
        log "  Round ${i}: 缺失 round_summary.json"; mark_fail "round_${i}"
    fi
done

echo "SUCCESS at $(date)" > "$STATUS_FILE"
log "=== 全部完成 ==="
log "结果: $STATUS_FILE"
log "主日志: $MASTER_LOG"
