# PR_SFT_F: Budget-Aware Math Graph Planner SFT

基于 VeRL 的 SFT pipeline，将 Qwen3-4B 微调为数学推理图规划器（planner）。模型学习在给定计算预算（mid/high）下，为数学问题选择最优推理模式（serial / strategy / decompose / verify）并输出结构化 JSON 推理图。

**镜像**: `verlai/verl:app-verl0.5-vllm0.10.0-mcore0.13.0-te2.2`

## Quickstart

**裸机 Linux 服务器**（队友主路径）：

```bash
git clone https://github.com/YC0YC0YC/PR_SFT_F.git && cd PR_SFT_F
./run.sh                                    # 起容器, 自动装依赖
bash scripts/run_sft_qwen3_4b_lora.sh       # 容器内跑训练
```

**RunPod / 已在容器内的环境**：

```bash
git clone https://github.com/YC0YC0YC/PR_SFT_F.git && cd PR_SFT_F
pip install -r requirements.txt             # 直接装, 不用再起容器
bash scripts/run_sft_qwen3_4b_lora.sh
```

## 环境要求

| 项目 | 最低要求 |
|------|---------|
| GPU | NVIDIA GPU, 24GB+ 显存（RTX 4090 验证通过） |
| NVIDIA 驱动 | >= 560（支持 CUDA 12.6） |
| Docker | Docker Engine + NVIDIA Container Toolkit |
| 磁盘 | 50GB+（镜像 ~20GB + 模型缓存 ~8GB + 数据/checkpoint） |
| 内存 | 32GB+ 推荐 |

## 复现指南

### RunPod 用户

1. 创建 Pod：
   - **Container Image**: `verlai/verl:app-verl0.5-vllm0.10.0-mcore0.13.0-te2.2`
   - **Container Disk**: 50GB
   - **Volume Mount Path**: `/workspace`（挂 Network Volume 保持数据持久化）
   - GPU 选 RTX 4090 或同等算力

2. SSH 连入 Pod 后：

```bash
cd /workspace
git clone <repo> PR_SFT_F && cd PR_SFT_F
pip install -r requirements.txt
export HF_TOKEN=<你的token>
export HF_ENDPOINT=https://hf-mirror.com

# 转换数据
python3 tools/convert_graph_json_to_verl_sft.py --input_path ./data --output_dir ./data/verl_sft

# 训练
bash scripts/run_sft_qwen3_4b_lora.sh
```

RunPod Pod 本身已经是 Docker 容器，不需要再跑 `run.sh`（Pod 内没有 Docker daemon）。直接 `pip install` 即可。

### 国内裸机 Linux 服务器

**前置条件**：Docker Engine + NVIDIA Container Toolkit + NVIDIA 驱动 >= 560

1. 拉取镜像：

```bash
docker pull verlai/verl:app-verl0.5-vllm0.10.0-mcore0.13.0-te2.2
```

如果 Docker Hub 拉不动，配置镜像加速器：

```bash
sudo tee /etc/docker/daemon.json <<EOF
{
  "registry-mirrors": ["https://<你的加速器>.mirror.aliyuncs.com"]
}
EOF
sudo systemctl restart docker
```

2. 克隆项目并启动：

```bash
git clone https://github.com/YC0YC0YC/PR_SFT_F.git && cd PR_SFT_F
./run.sh
```

`run.sh` 会自动拉镜像（如果本地没有）、创建容器、安装依赖、验证环境，然后进入容器 bash。

3. 容器内设置 HF token 并开始训练：

```bash
export HF_TOKEN=<你的token>
python3 tools/convert_graph_json_to_verl_sft.py --input_path ./data --output_dir ./data/verl_sft
bash scripts/run_sft_qwen3_4b_lora.sh
```

模型权重（Qwen/Qwen3-4B, ~8GB）首次运行时自动从 HF 镜像站下载（`run.sh` 已设置 `HF_ENDPOINT=https://hf-mirror.com`）。

### 完全离线场景

在能联网的机器上准备：

```bash
# 1. 导出 Docker 镜像
docker pull verlai/verl:app-verl0.5-vllm0.10.0-mcore0.13.0-te2.2
docker save verlai/verl:app-verl0.5-vllm0.10.0-mcore0.13.0-te2.2 | gzip > verl-app.tar.gz
# 约 20GB

# 2. 下载模型权重
export HF_ENDPOINT=https://hf-mirror.com
huggingface-cli download Qwen/Qwen3-4B --local-dir ./qwen3-4b
```

传输到目标机器后：

```bash
# 加载镜像
gunzip -c verl-app.tar.gz | docker load

# 启动
cd PR_SFT_F
./run.sh

# 容器内: 把离线模型放到缓存位置
# 或直接通过 MODEL_PATH 环境变量指定本地路径:
MODEL_PATH=/path/to/qwen3-4b bash scripts/run_sft_qwen3_4b_lora.sh
```

## 数据准备

原始数据已在仓库中：

| 目录 | 样本数 | Budget | 大小 |
|------|--------|--------|------|
| `data/high/` | 100 | high | 1.3MB |
| `data/mid/` | 3000 | mid | 9.6MB |

转换为 VeRL SFT 格式：

```bash
python3 tools/convert_graph_json_to_verl_sft.py \
  --input_path ./data \
  --output_dir ./data/verl_sft \
  --val_ratio 0.02 \
  --max_length 3072 \
  --seed 42
```

输出：`data/verl_sft/train.parquet`（3038 条）和 `data/verl_sft/val.parquet`（62 条）。

Budget 标签从目录名自动推断（`data/high/` → high, `data/mid/` → mid），嵌入到 system prompt 和 user prompt 中。

检查转换结果：

```bash
python3 tools/inspect_sft_batch.py --parquet_path ./data/verl_sft/train.parquet --num_samples 5
```

## 训练

```bash
bash scripts/run_sft_qwen3_4b_lora.sh
```

默认超参（单卡 4090, 48GB）：

| 参数 | 默认值 |
|------|--------|
| 基座模型 | Qwen/Qwen3-4B |
| 方法 | LoRA (rank=16, alpha=32, all-linear) |
| 最大序列长度 | 3072 |
| Micro batch size | 1 |
| Global batch size | 2（2 步梯度累积） |
| 学习率 | 5e-5（cosine, 10% warmup） |
| Epochs | 2 |
| 精度 | bf16 |
| 引擎 | FSDP |

通过环境变量覆盖超参：

```bash
MAX_LEN=2048 LORA_RANK=8 LR=2e-5 EPOCHS=3 bash scripts/run_sft_qwen3_4b_lora.sh
```

Checkpoint 保存到 `./checkpoints/qwen3_4b_graph_planner_lora/`。

## 验证环境正确性

运行 smoke test（1 step）：

```bash
EPOCHS=1 bash scripts/run_sft_qwen3_4b_lora.sh trainer.total_training_steps=1
```

预期输出：

```
step:1 - train/loss:2.470630168914795 - train/lr(1e-3):0.00033112582781456954
step:1 - val/loss:2.2185018062591553
```

**对答案**：在 RTX 4090 + Qwen3-4B + LoRA + bf16 下，step 1 的 loss 应为：
- train/loss ≈ **2.47**
- val/loss ≈ **2.22**

如果你的 loss 数值差异 > 5%，说明环境有问题，请检查：模型版本是否为 Qwen/Qwen3-4B、数据是否正确转换、dtype 是否为 bf16。

## 常见问题

**模型下载失败（401 或超时）**

Qwen3-4B 是 gated 模型，需要 HuggingFace 账号并 accept license。设置 token：
```bash
export HF_TOKEN=<你的token>
```
国内加速：`run.sh` 已设置 `HF_ENDPOINT=https://hf-mirror.com`。手动设置同理。

⚠️ `HF_TOKEN` 只在当前 shell 有效，重启容器或重开 SSH 需要重新 export。不要把 token 写进任何文件 commit 到 git。

**GPU OOM**

按此顺序降配：
1. `MAX_LEN=2048`（从 3072 降）
2. `LORA_RANK=8`（从 16 降）
3. `MICRO_BATCH_SIZE_PER_GPU=1`（已是最低，不要再降）

**FSDP Deprecation Warning**

```
FutureWarning: FSDP.state_dict_type() ... are being deprecated.
```
这是 PyTorch 2.7 的预告性警告，不影响运行，可忽略。

## 项目结构

```
PR_SFT_F/
├── run.sh                     # 一键启动脚本 (Docker 环境)
├── requirements.txt           # 额外依赖
├── scripts/
│   └── run_sft_qwen3_4b_lora.sh   # 训练启动脚本
├── tools/
│   ├── convert_graph_json_to_verl_sft.py   # 数据转换
│   └── inspect_sft_batch.py                # 数据检查
├── data/
│   ├── high/                  # 原始 high-budget 数据 (100 条)
│   └── mid/                   # 原始 mid-budget 数据 (3000 条)
├── docs/research/             # 研究路线图
├── SETUP_NOTES.md             # 详细 setup 说明和故障排除
└── .gitignore
```

运行产物（不进 git）：`data/verl_sft/`、`checkpoints/`、`outputs/`
