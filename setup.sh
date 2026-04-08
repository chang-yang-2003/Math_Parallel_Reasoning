#!/usr/bin/env bash
# ============================================================================
# PR_SFT_F 环境安装脚本 (pip, 非 Docker)
#
# 前提:
#   1. Python 3.10+
#   2. CUDA 12.x toolkit 已安装 (nvcc --version 能跑通)
#   3. NVIDIA 驱动 >= 560
#
# 用法:
#   bash setup.sh           # 安装全部依赖
#   bash setup.sh --no-flash # 跳过 flash-attn (编译慢, 非必需)
# ============================================================================
set -euo pipefail

SKIP_FLASH=false
if [[ "${1:-}" == "--no-flash" ]]; then
    SKIP_FLASH=true
fi

echo "========================================="
echo " PR_SFT_F: 环境安装"
echo "========================================="
python3 --version
echo ""

# --- 1. 安装 PyTorch (cu126) + 其他依赖 ---
echo "[1/3] 安装 PyTorch + 依赖..."
pip install --no-cache-dir \
    -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu126 \
    2>&1 | tail -5

# --- 2. 安装 flash-attn ---
if [ "$SKIP_FLASH" = true ]; then
    echo "[2/3] 跳过 flash-attn (--no-flash)"
else
    echo "[2/3] 安装 flash-attn (可能需要几分钟编译)..."
    pip install --no-cache-dir flash-attn --no-build-isolation 2>&1 | tail -3 || {
        echo "WARNING: flash-attn 编译失败, 训练仍可运行但速度较慢"
        echo "可稍后手动重试: pip install flash-attn --no-build-isolation"
    }
fi

# --- 3. 验证 ---
echo "[3/3] 验证安装..."
python3 -c "
import torch, verl, transformers, peft
v = transformers.__version__
assert int(v.split('.')[0]) < 5, f'transformers {v} >= 5.0, 需要 <5.0'
print(f'  torch={torch.__version__} cuda={torch.version.cuda}')
print(f'  verl={getattr(verl, \"__version__\", \"ok\")}')
print(f'  transformers={v}')
print(f'  peft={peft.__version__}')
try:
    from flash_attn import flash_attn_func
    print('  flash-attn=OK')
except ImportError:
    print('  flash-attn=未安装 (可选)')
print('  All checks passed.')
"

echo ""
echo "========================================="
echo " 安装完成!"
echo "========================================="
echo ""
echo "下一步:"
echo "  export HF_TOKEN=<你的token>"
echo "  export HF_ENDPOINT=https://hf-mirror.com  # 国内加速"
echo "  python3 tools/convert_graph_json_to_verl_sft.py --input_path ./data --output_dir ./data/verl_sft"
echo "  bash scripts/run_sft_qwen3_4b_lora.sh"
