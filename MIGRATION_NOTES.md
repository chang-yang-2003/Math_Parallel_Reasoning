# 迁移笔记: 从裸 Pod 到 verl 官方镜像

> 给"未来的我"看的。记录从当前 RunPod 裸装环境迁移到 verl 官方镜像时的注意事项。

---

## 新环境基本信息

| 项 | 旧 (裸 Pod) | 新 (verl 官方镜像) |
|----|-------------|-------------------|
| 镜像 | RunPod 默认 PyTorch | `verlai/verl:base-verl0.5-cu126-cudnn9.8-torch2.7.1-fa2.7.4` |
| Python | 3.11.10 | 3.10 (nvcr.io base) |
| PyTorch | 2.4.1+cu124 | 2.7.1+cu126 |
| CUDA | 12.4 | 12.6 |
| transformers | 5.5.0 | pin 到 >=4.53,<5.0 (由 requirements.txt 控制) |
| flash-attn | 2.8.3 | 2.7.4 |
| verl | 0.5.0 (editable from fork) | 需手动安装 fork |

---

## 关于 transformers 版本

本项目通过 `requirements.txt` 中的 `transformers>=4.53,<5.0` 约束来保证和 verl 0.5 的 API 兼容，**不修改 verl 源码**。

原因：verl 0.5 的 `MultiTurnSFTDataset` 依赖 `apply_chat_template(return_tensors="pt")` 返回 `torch.Tensor`。transformers 5.x 把返回类型改成了 `BatchEncoding`，导致后续 `.tolist()` crash。pin 到 <5.0 从源头避免这个问题。

`run.sh` 在容器初始化阶段会自动执行 `pip install -r requirements.txt`，确保 transformers 版本正确。如果 base image 自带的 transformers 已经是 4.x，这一步是 no-op；如果是 5.x，会被降级。

---

## 迁移时可能踩的坑

### 1. verl 不是预装的，需要手动安装 fork

verl 官方 base image **不预装 verl 本体**（只装了依赖）。进容器后必须：

```bash
git clone --depth 1 https://github.com/bigai-nlco/Native-Parallel-Reasoner.git /opt/npr
cd /opt/npr/npr-zero
pip install --no-deps -e .
```

`run.sh` 已经自动做了这一步。

### 2. Python 3.11 → 3.10

项目代码未使用 Python 3.11 特有语法。`from __future__ import annotations` 已在所有文件中声明。无需改动。

### 3. PyTorch 2.4 → 2.7

FSDP API 在 2.7 中有 deprecation warning（推荐迁移到 FSDP2），但旧 API 仍可用。训练脚本用 `model.strategy=fsdp`，verl 内部处理了兼容，不需要改。

可能看到的 warning（可忽略）：
```
FutureWarning: FSDP.state_dict_type() and FSDP.set_state_dict_type() are being deprecated.
```

### 4. HF token 需要重新登录

进新容器后：

```bash
hf auth login
```

或设置环境变量：
```bash
export HF_TOKEN=hf_你的token
```

`run.sh` 已设置 `HF_ENDPOINT=https://hf-mirror.com`（国内 HF 镜像站），下载模型时自动走镜像。

### 5. 模型权重需要重新下载

Qwen/Qwen3-4B 首次运行时会自动从 HF Hub（或镜像站）下载（约 7.6GB）。缓存位置由 `HF_HOME=/workspace/PR_SFT_F/.cache/hf` 控制，在宿主机项目目录下，容器重建后不会丢失。

### 6. `data/verl_sft/` 可以重新生成

转换后的 parquet 文件不需要搬。在新环境里重跑：
```bash
python3 tools/convert_graph_json_to_verl_sft.py --input_path ./data --output_dir ./data/verl_sft
```

### 7. checkpoint 只有 1 step smoke test

旧环境的 `checkpoints/global_step_1/` 是 smoke test 产物，无训练价值，不需要搬。

---

## 搬到新环境后的验证清单

按顺序执行，每一步通过后再进行下一步：

```bash
# 0. 启动容器 (自动安装 verl + 验证 transformers<5.0)
bash run.sh

# 容器内:

# 1. 验证 GPU 可见
nvidia-smi

# 2. 验证 verl 可导入
python -c "import verl; print('verl OK')"

# 3. 验证 tokenizer 可加载 (需要先 hf auth login)
hf auth login
python -c "from transformers import AutoTokenizer; t = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B', trust_remote_code=True); print('tokenizer OK, vocab:', len(t))"

# 4. 转换数据
python3 tools/convert_graph_json_to_verl_sft.py \
  --input_path ./data --output_dir ./data/verl_sft \
  --val_ratio 0.02 --max_length 3072 --seed 42

# 5. 检查数据质量
python3 tools/inspect_sft_batch.py \
  --parquet_path ./data/verl_sft/train.parquet --num_samples 3

# 6. Smoke test: 1 step 训练
EPOCHS=1 bash scripts/run_sft_qwen3_4b_lora.sh trainer.total_training_steps=1

# 7. 全量训练
bash scripts/run_sft_qwen3_4b_lora.sh
```

如果 step 6 通过（能看到 `train/loss` 和 `val/loss` 输出并保存 checkpoint），环境就算搭建完成。

---

## 给国内队友的特别说明

### 获取 Docker 镜像的三种方式

**方式 A: Docker Hub 直接拉取**（需要能访问 Docker Hub）
```bash
docker pull verlai/verl:base-verl0.5-cu126-cudnn9.8-torch2.7.1-fa2.7.4
```

**方式 B: 通过镜像加速器**（推荐国内使用）
```bash
# 配置 Docker 镜像加速器 (以阿里云为例)
sudo tee /etc/docker/daemon.json <<EOF
{
  "registry-mirrors": ["https://你的加速器地址.mirror.aliyuncs.com"]
}
EOF
sudo systemctl restart docker
docker pull verlai/verl:base-verl0.5-cu126-cudnn9.8-torch2.7.1-fa2.7.4
```

**方式 C: 离线 tar 包传输**（完全无法联网时）
```bash
# 在能联网的机器上
docker pull verlai/verl:base-verl0.5-cu126-cudnn9.8-torch2.7.1-fa2.7.4
docker save verlai/verl:base-verl0.5-cu126-cudnn9.8-torch2.7.1-fa2.7.4 | gzip > verl-base-0.5.tar.gz
# 传输 verl-base-0.5.tar.gz 到目标机器 (约 18GB)

# 在目标机器上
gunzip -c verl-base-0.5.tar.gz | docker load
```

### 获取模型权重

Qwen/Qwen3-4B 是 gated 模型，需要 HuggingFace 账号。`run.sh` 已设置 `HF_ENDPOINT=https://hf-mirror.com`，国内可以直接下载。

如果镜像站也不行，可以手动下载后放到 `.cache/hf/hub/` 下。
