# PR_SFT_F: Budget-Aware Math Graph Planner SFT

基于 **TRL** 的 SFT pipeline，将 Qwen3-4B 微调为数学推理图规划器（planner）。模型学习在给定计算预算（mid/high）下，为数学问题选择最优推理模式（serial / strategy / decompose / verify）并输出结构化 JSON 推理图。

## Quickstart

```bash
git clone https://github.com/YC0YC0YC/PR_SFT_F.git && cd PR_SFT_F
bash setup.sh                                       # 安装全部依赖
export HF_TOKEN=<你的token>
python3 tools/convert_graph_json_to_trl_sft.py --input_path ./data --output_dir ./data/trl_sft
bash scripts/run_sft_qwen3_4b_lora.sh               # 开始训练
```

## 环境要求

| 项目 | 最低要求 |
|------|---------|
| GPU | NVIDIA GPU, 24GB+ 显存（RTX 3090 / 4090 验证通过） |
| NVIDIA 驱动 | >= 560 |
| CUDA Toolkit | 12.x（`nvcc --version` 能跑通） |
| Python | 3.10+ |
| 磁盘 | 30GB+（模型缓存 ~8GB + 数据/checkpoint） |

## 安装

```bash
git clone https://github.com/YC0YC0YC/PR_SFT_F.git && cd PR_SFT_F
bash setup.sh
```

`setup.sh` 会自动：
1. 从 PyTorch 官方 index 安装 `torch 2.7.1+cu126`
2. 安装 trl、transformers、peft、accelerate 等全部依赖
3. 编译安装 flash-attn（如果编译失败可跳过：`bash setup.sh --no-flash`）
4. 验证安装结果

国内用户如果 pip 下载慢，设置镜像源：
```bash
pip config set global.index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
```

PyTorch cu126 wheel 需要从官方源下载，`setup.sh` 已通过 `--extra-index-url` 处理。

## 数据准备

原始数据已在仓库中：

| 目录 | 样本数 | Budget | 大小 |
|------|--------|--------|------|
| `data/high/` | 100 | high | 1.3MB |
| `data/mid/` | 3000 | mid | 9.6MB |

转换为 TRL SFT 格式（conversational parquet）：

```bash
export HF_TOKEN=<你的token>
export HF_ENDPOINT=https://hf-mirror.com  # 国内加速

python3 tools/convert_graph_json_to_trl_sft.py \
  --input_path ./data \
  --output_dir ./data/trl_sft \
  --val_ratio 0.02 \
  --max_length 3072 \
  --seed 42
```

输出：`data/trl_sft/train.parquet`（3038 条）和 `data/trl_sft/val.parquet`（62 条）。

每行包含 `messages`（3 轮对话：system / user / assistant）和元数据列（`selected_mode`, `selected_width`, `source_line_number`, `source_file`）。TRL 的 `SFTTrainer` 会自动识别 conversational 格式并应用 chat template。

Budget 标签从目录名自动推断（`data/high/` → high, `data/mid/` → mid），嵌入到 system prompt 和 user prompt 中。

检查转换结果：

```bash
python3 tools/inspect_sft_batch.py --parquet_path ./data/trl_sft/train.parquet --num_samples 5
```

## 训练

```bash
bash scripts/run_sft_qwen3_4b_lora.sh
```

默认超参（单卡 24GB+ 显存）：

| 参数 | 默认值 |
|------|--------|
| 基座模型 | Qwen/Qwen3-4B |
| 方法 | LoRA (rank=16, alpha=32, all-linear) |
| 最大序列长度 | 3072 |
| Micro batch size | 1 |
| 梯度累积步数 | 2 |
| 学习率 | 5e-5（cosine, 10% warmup） |
| Epochs | 2 |
| 精度 | bf16 |
| 引擎 | TRL SFTTrainer + PEFT |

通过环境变量覆盖超参：

```bash
MAX_LEN=2048 LORA_RANK=8 LR=2e-5 EPOCHS=3 bash scripts/run_sft_qwen3_4b_lora.sh
```

Checkpoint 保存到 `./checkpoints/qwen3_4b_graph_planner_lora/`。保存的是独立的 LoRA adapter（`adapter_model.safetensors`, ~132MB），不是合并后的全模型。

## 验证环境正确性

运行 smoke test（1 step）：

```bash
MAX_STEPS=1 EPOCHS=1 bash scripts/run_sft_qwen3_4b_lora.sh
```

预期输出：
- train_loss 有限且合理（~2.x 量级）
- eval_loss 有限且合理（~2.x 量级）
- LoRA adapter 成功保存到 `./checkpoints/qwen3_4b_graph_planner_lora/`

如果训练中途 crash 或 loss 出现 nan/inf，说明环境有问题，请检查 GPU 显存、模型版本、dtype 设置。

## 常见问题

**模型下载失败（401 或超时）**

Qwen3-4B 是 gated 模型，需要 HuggingFace 账号并 accept license。设置 token：
```bash
export HF_TOKEN=<你的token>
```
国内加速：
```bash
export HF_ENDPOINT=https://hf-mirror.com
```

⚠️ `HF_TOKEN` 只在当前 shell 有效，重启终端需要重新 export。不要把 token 写进任何文件 commit 到 git。

**GPU OOM**

按此顺序降配：
1. `MAX_LEN=2048`（从 3072 降）
2. `LORA_RANK=8`（从 16 降）
3. `MICRO_BATCH_SIZE=1`（已是最低，不要再降）

**flash-attn 编译失败**

不影响训练，只是速度会慢一些。可以跳过：
```bash
bash setup.sh --no-flash
```
稍后单独重试：`pip install flash-attn --no-build-isolation`

## 项目结构

```
PR_SFT_F/
├── setup.sh                   # 一键安装脚本
├── requirements.txt           # 完整依赖 (精确版本)
├── scripts/
│   ├── train_sft.py              # TRL 训练主程序 (Python)
│   └── run_sft_qwen3_4b_lora.sh  # Shell 启动包装器
├── tools/
│   ├── convert_graph_json_to_trl_sft.py   # 数据转换
│   └── inspect_sft_batch.py                # 数据检查
├── data/
│   ├── high/                  # 原始 high-budget 数据 (100 条)
│   └── mid/                   # 原始 mid-budget 数据 (3000 条)
├── docs/research/             # 研究路线图
├── SETUP_NOTES.md             # 详细 setup 说明和故障排除
└── .gitignore
```

运行产物（不进 git）：`data/trl_sft/`、`checkpoints/`
