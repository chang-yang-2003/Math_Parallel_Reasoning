#!/usr/bin/env bash
# ============================================================================
# PR_SFT_F 一键启动脚本
#
# 前提:
#   1. 宿主机已安装 Docker + NVIDIA Container Toolkit
#   2. NVIDIA 驱动 >= 560 (支持 CUDA 12.6)
#   3. 已 git clone 本项目到当前目录
#
# 用法:
#   bash run.sh          # 启动容器并进入 bash
#   bash run.sh detach   # 后台启动容器 (不进入)
# ============================================================================
set -euo pipefail

IMAGE="verlai/verl:base-verl0.5-cu126-cudnn9.8-torch2.7.1-fa2.7.4"
CONTAINER_NAME="pr-sft-f"
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"

# verl fork 仓库地址 (可通过环境变量覆盖)
VERL_REPO="${VERL_REPO:-https://github.com/bigai-nlco/Native-Parallel-Reasoner.git}"

echo "========================================="
echo " PR_SFT_F: Budget-Aware Graph Planner SFT"
echo "========================================="
echo "镜像:     ${IMAGE}"
echo "项目目录: ${PROJECT_DIR}"
echo "容器名:   ${CONTAINER_NAME}"
echo ""

# --- 拉镜像 ---
if ! docker image inspect "${IMAGE}" &>/dev/null; then
    echo "[1/4] 拉取 verl 官方镜像 (约 18GB, 首次需要等待)..."
    docker pull "${IMAGE}"
else
    echo "[1/4] 镜像已存在, 跳过拉取"
fi

# --- 清理同名旧容器 ---
if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo "[2/4] 清理同名旧容器..."
    docker rm -f "${CONTAINER_NAME}" >/dev/null
fi

# --- 创建并启动容器 ---
echo "[3/4] 创建容器..."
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

# --- 容器内初始化 ---
echo "[4/4] 容器内初始化..."
docker exec "${CONTAINER_NAME}" bash -c "
    set -e

    # 安装额外依赖 + pin transformers<5.0
    echo '  - 安装额外依赖 (pin transformers<5.0)...'
    pip install --no-cache-dir -r /workspace/PR_SFT_F/requirements.txt 2>&1 | tail -3

    # 安装 verl fork
    echo '  - 安装 verl fork...'
    if [ ! -d /opt/npr ]; then
        git clone --depth 1 ${VERL_REPO} /opt/npr
    fi
    cd /opt/npr/npr-zero
    pip install --no-deps -e . 2>&1 | tail -1

    # 验证
    echo '  - 验证安装...'
    python -c '
import verl, transformers, peft, torch
print(\"verl:\", verl.__version__ if hasattr(verl, \"__version__\") else \"ok\")
print(\"transformers:\", transformers.__version__)
assert int(transformers.__version__.split(\".\")[0]) < 5, \"transformers must be <5.0\"
print(\"peft:\", peft.__version__)
print(\"torch:\", torch.__version__)
print(\"All checks passed.\")
'
"

echo ""
echo "========================================="
echo " 容器已就绪!"
echo "========================================="
echo ""
echo "进入容器:  docker exec -it ${CONTAINER_NAME} bash"
echo "停止容器:  docker stop ${CONTAINER_NAME}"
echo "删除容器:  docker rm -f ${CONTAINER_NAME}"
echo ""

if [ "${1:-}" = "detach" ]; then
    echo "(后台模式, 不自动进入容器)"
else
    echo "正在进入容器..."
    docker exec -it "${CONTAINER_NAME}" bash
fi
