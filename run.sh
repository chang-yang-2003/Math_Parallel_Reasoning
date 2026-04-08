#!/usr/bin/env bash
# ============================================================================
# PR_SFT_F 一键启动脚本
#
# 前提:
#   1. 宿主机已安装 Docker + NVIDIA Container Toolkit
#   2. NVIDIA 驱动 >= 560 (支持 CUDA 12.6)
#
# 用法:
#   bash run.sh          # 启动容器并进入 bash
#   bash run.sh detach   # 后台启动容器
# ============================================================================
set -euo pipefail

IMAGE="verlai/verl:app-verl0.5-vllm0.10.0-mcore0.13.0-te2.2"
CONTAINER_NAME="pr-sft-f"
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "========================================="
echo " PR_SFT_F: Budget-Aware Graph Planner SFT"
echo "========================================="
echo "镜像: ${IMAGE}"
echo "项目: ${PROJECT_DIR}"
echo ""

# --- 拉镜像 ---
if ! docker image inspect "${IMAGE}" &>/dev/null; then
    echo "[1/3] 拉取 verl 官方镜像 (~20GB)..."
    docker pull "${IMAGE}"
else
    echo "[1/3] 镜像已存在, 跳过"
fi

# --- 清理同名旧容器 ---
if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo "[2/3] 清理旧容器..."
    docker rm -f "${CONTAINER_NAME}" >/dev/null
fi

# --- 创建并启动容器 ---
echo "[3/3] 创建容器并安装依赖..."
docker create \
    --runtime=nvidia \
    --gpus all \
    --shm-size="10g" \
    -v "${PROJECT_DIR}":/workspace/PR_SFT_F \
    -e NVIDIA_VISIBLE_DEVICES=all \
    -e PYTHONUNBUFFERED=1 \
    -e HYDRA_FULL_ERROR=1 \
    -e HF_HUB_ENABLE_HF_TRANSFER=1 \
    -e HF_HOME=/workspace/PR_SFT_F/.cache/hf \
    -e HF_ENDPOINT=https://hf-mirror.com \
    -w /workspace/PR_SFT_F \
    --name "${CONTAINER_NAME}" \
    "${IMAGE}" \
    sleep infinity

docker start "${CONTAINER_NAME}"

# --- 容器内: 装 verl + 额外依赖 ---
docker exec "${CONTAINER_NAME}" bash -c '
    set -e
    echo "安装 verl + 额外依赖..."
    pip install --no-cache-dir -r /workspace/PR_SFT_F/requirements.txt 2>&1 | tail -5

    echo "验证..."
    python -c "
import verl, transformers, peft, torch
v = transformers.__version__
assert int(v.split(\".\")[0]) < 5, f\"transformers {v} >= 5.0, 需要 <5.0\"
print(f\"  verl={getattr(verl, '__version__', 'ok')}, transformers={v}, peft={peft.__version__}, torch={torch.__version__}\")
print(\"  All OK.\")
"
'

echo ""
echo "========================================="
echo " 容器就绪!"
echo "========================================="
echo "进入:  docker exec -it ${CONTAINER_NAME} bash"
echo "停止:  docker stop ${CONTAINER_NAME}"
echo "删除:  docker rm -f ${CONTAINER_NAME}"
echo ""

if [ "${1:-}" = "detach" ]; then
    echo "(后台模式)"
else
    docker exec -it "${CONTAINER_NAME}" bash
fi
