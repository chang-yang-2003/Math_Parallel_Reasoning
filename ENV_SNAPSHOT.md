# 环境快照报告

> 生成时间: 2026-04-08
> Pod: RunPod, 1x RTX 4090 (49GB), NVIDIA Driver 580.126.09
> 目的: 在销毁当前 Pod 前,完整记录环境状态,供迁移到 verl 官方镜像 Pod 使用

---

## 1. VeRL 版本和位置

| 项目 | 值 |
|------|-----|
| 版本 | 0.5.0 |
| 安装方式 | editable install (`pip install -e .`) |
| 源码路径 | `/workspace/Native-Parallel-Reasoner/npr-zero/` |
| Git remote | `git@github.com:bigai-nlco/Native-Parallel-Reasoner.git` |
| Git branch | `main` |
| Git commit | `5f9aefe` (update readme) |

### 对 verl 源码的本地修改

**有 1 处修改**,用于修复 transformers 5.x 兼容性:

文件: `verl/utils/dataset/multiturn_sft_dataset.py` (第 242 行附近)

```diff
+            # transformers >=5.x returns BatchEncoding; extract input_ids tensor
+            if hasattr(full_tokens, "input_ids"):
+                full_tokens = full_tokens["input_ids"]
```

**原因**: transformers 5.5.0 的 `apply_chat_template(tokenize=True, return_tensors="pt")` 返回 `BatchEncoding` 而不是 tensor,导致后续 `.tolist()` 调用 crash。

**迁移注意**: 如果新环境用 verl 官方镜像自带的 transformers (4.x),这个 patch 不需要。如果装了 transformers 5.x,则需要这个 patch。

---

## 2. 核心依赖精确版本

### 基础环境

| 组件 | 版本 | 备注 |
|------|------|------|
| Python | 3.11.10 | 系统 Python,非 conda |
| PyTorch | 2.4.1+cu124 | Pod 预装 |
| CUDA Toolkit | 12.4.1 | Pod 预装 |
| NVIDIA Driver | 580.126.09 | 支持 CUDA ≤ 13.0 |

### 推理后端

| 包 | 状态 |
|----|------|
| vLLM | **未安装** |
| SGLang | **未安装** |

**结论: 当前项目只做 SFT,不涉及推理后端。**

### 训练后端

| 包 | 状态 |
|----|------|
| Megatron-Core | **未安装** |
| Transformer-Engine | **未安装** |
| DeepSpeed | **未安装** |
| FlashAttention | 2.8.3 |
| Accelerate | 1.13.0 |

**结论: 训练用 FSDP + LoRA,不用 Megatron。**

### verl 生态依赖

| 包 | 版本 |
|----|------|
| Ray | 2.54.1 |
| Hydra-Core | (verl 依赖,已安装) |
| OmegaConf | (verl 依赖,已安装) |
| PEFT | 0.18.1 |
| Transformers | 5.5.0 |
| Datasets | 4.8.4 |
| Pandas | 3.0.2 |
| PyArrow | 23.0.1 |
| TensorDict | 0.9.1 |

---

## 3. 额外安装的包(不属于 verl 镜像标配)

当前项目代码的 import 非常干净,只用了标准库 + pandas + transformers(tokenizer)。以下是 **在 verl 官方 base image 之上额外安装** 的包:

| 包 | 版本 | 用途 |
|----|------|------|
| hf-transfer | 0.1.9 | 加速 HuggingFace 下载 |

**说明**: verl 官方 base image (`verlai/verl:base-verl0.4-*`) 已经自带 transformers、peft、datasets、pandas、pyarrow、ray、wandb、accelerate、flash-attn 等。项目代码只用了标准库 + pandas + transformers(AutoTokenizer),没有引入任何非标准库。

**注意**: 当前 Pod 的 transformers 版本是 5.5.0（非常新），而 verl 官方 base image 里的 transformers 是 4.51+。这个版本差异导致了 `apply_chat_template` 返回类型变化的 bug。迁移到官方镜像后，这个问题反而会消失。

---

## 6. 推荐的 verl 官方镜像 tag

### 选择逻辑

当前项目的特点：
- **只做 SFT**，不需要 vLLM / SGLang 推理后端
- **只用 FSDP + LoRA**，不需要 Megatron-Core / Transformer-Engine
- verl 版本 0.5.0，源码来自 `bigai-nlco/Native-Parallel-Reasoner` fork

因此只需要 **base image**（不需要 app image），base image 体积更小、依赖更干净。

### 镜像 tag 清单（与当前环境的匹配度）

| 镜像 tag | PyTorch | CUDA | verl 标签 | 大小 | 匹配度 |
|----------|---------|------|-----------|------|--------|
| `base-verl0.5-cu126-cudnn9.8-torch2.7.1-fa2.7.4` | 2.7.1 | 12.6 | 0.5 | 17.7GB | 最佳 |
| `base-verl0.4-cu124-cudnn9.8-torch2.6-fa2.7.4` | 2.6 | 12.4 | 0.4 | 23.7GB | 备选 |
| `base-verl0.6-cu128-cudnn9.8-torch2.8.0-fa2.7.4` | 2.8.0 | 12.8 | 0.6 | 16.9GB | 太新 |

> 不存在 PyTorch 2.4 + CUDA 12.4 + verl 0.5 的 base image。必须接受 PyTorch 版本升级。

### 推荐: `verlai/verl:base-verl0.5-cu126-cudnn9.8-torch2.7.1-fa2.7.4`

**选择理由：**

1. **verl 版本对齐** — 标签为 verl0.5，与当前使用的 verl 0.5.0 一致，API 兼容性最好
2. **依赖已全部对齐** — 内含 transformers 4.51+、peft、datasets、pandas、pyarrow、ray、wandb、flash-attn 2.7.4、accelerate，全部是 verl 团队验证过的版本组合
3. **PyTorch 2.7.1 向后兼容** — SFT 训练只用标准 PyTorch API（FSDP、autocast、gradient checkpointing），2.4→2.7 无 breaking change
4. **CUDA 12.6 兼容** — 你的 RunPod NVIDIA 驱动 580.126.09 支持 CUDA ≤ 13.0，12.6 完全兼容；队友的服务器只要驱动 ≥ 560 即可
5. **不携带多余组件** — 没有 vLLM/SGLang/Megatron，体积相对小

### 备选: `verlai/verl:base-verl0.4-cu124-cudnn9.8-torch2.6-fa2.7.4`

**何时选备选：**
- 队友服务器的 NVIDIA 驱动版本太老（< 560），不支持 CUDA 12.6
- 需要严格保持 CUDA 12.4

**备选的代价：**
- 标签为 verl0.4，在上面装 verl 0.5 源码理论可行（base image 只提供基础依赖，verl 本体另外装），但未经官方验证
- 体积反而更大（23.7GB vs 17.7GB）

### 迁移后可能的兼容性风险

| 风险 | 影响 | 应对 |
|------|------|------|
| PyTorch 2.4 → 2.7 | FSDP API 可能有细微变化 | 训练脚本不直接调 FSDP，由 verl trainer 封装，风险极低 |
| transformers 5.5 → 4.51+ | `apply_chat_template` 返回类型不同 | **利好**：官方镜像用 4.x，我们之前打的那个 patch 不需要了，反而更干净 |
| flash-attn 2.8.3 → 2.7.4 | 小版本降级 | 对 SFT 无影响，flash-attn 只做 attention 加速 |
| Python 3.11 → 3.10 | 官方镜像基于 nvcr.io/nvidia/pytorch:24.08-py3 (Python 3.10) | 项目代码未使用任何 3.11-only 语法，兼容 |
| verl fork vs upstream | bigai-nlco fork 可能有自定义修改 | 需要在新容器内装 fork 版本而非 upstream verl |

### 在新环境中安装 verl 的方式

```bash
# 进入容器后
git clone git@github.com:bigai-nlco/Native-Parallel-Reasoner.git /opt/npr
cd /opt/npr/npr-zero
pip install --no-deps -e .
```

用 `--no-deps` 是因为 base image 已有全部依赖，只需注册 verl 包本身。

---

## 4. 项目结构

```
/workspace/PR_SFT_F/                    ← 项目根目录
├── tools/
│   ├── convert_graph_json_to_verl_sft.py  [代码] 数据转换器
│   └── inspect_sft_batch.py               [代码] 数据质量检查
├── scripts/
│   └── run_sft_qwen3_4b_lora.sh           [代码] 训练启动脚本
├── data/
│   ├── high/                              [数据] 100 条 high-budget 样本
│   │   └── 1_100_high_aligned_reviewed.jsonl (263KB)
│   ├── mid/                               [数据] 3000 条 mid-budget 样本
│   │   └── merged_with_selected_mode_1_3000.jsonl (8MB)
│   └── verl_sft/                          [产物] 转换后的 parquet
│       ├── train.parquet (2.9MB, 3038 条)
│       └── val.parquet (64KB, 62 条)
├── checkpoints/                           [产物] 训练 checkpoint (仅 1 step smoke test)
│   └── qwen3_4b_graph_planner_lora/
│       └── global_step_1/
├── outputs/                               [临时] Hydra 运行日志,可删除
├── Dockerfile                             [交付] 基于 verlai/verl 官方 base
├── docker-compose.yml                     [交付] 一键启动容器
├── .dockerignore                          [交付]
├── requirements.txt                       [交付] 额外依赖
├── setup_env.sh                           [交付] 裸机 fallback 安装脚本
├── README_sft_graph_planner.md            [交付] 项目说明
├── GPT最终方案.md                          [参考] NPR-Select 研究路线图
└── summary.txt                            [临时] 可删除
```

### 写死的绝对路径

**项目代码中无写死的绝对路径。** 所有路径都使用相对路径或 HuggingFace hub ID:
- 模型: `Qwen/Qwen3-4B` (HF hub ID,运行时自动下载缓存)
- 数据: `./data/verl_sft/train.parquet` (相对路径)
- Checkpoint: `./checkpoints/` (相对路径)

### 关联的外部目录

| 路径 | 内容 | 迁移时是否需要 |
|------|------|--------------|
| `/workspace/Native-Parallel-Reasoner/npr-zero/` | verl 源码 (editable install) | 不需要,新镜像里会重装 verl |
| `~/.cache/huggingface/hub/` (7.6GB) | Qwen3-4B 模型缓存 | 不需要搬,新环境重新下载 |
| `~/.cache/huggingface/token` | HF 登录 token | 需要在新环境重新 `hf auth login` |

---

## 5. 运行时隐藏依赖

### 环境变量

`~/.bashrc` 中**没有**设置任何训练相关的环境变量。仅有:
```bash
export PATH=/workspace/.npm-global/bin:$PATH
export npm_config_cache=/workspace/.npm-cache
```
这两个和训练无关。

训练脚本 `run_sft_qwen3_4b_lora.sh` 内部自行设置了:
- `PYTHONUNBUFFERED=1`
- `HYDRA_FULL_ERROR=1`

**无** HF_HOME / TRANSFORMERS_CACHE 的自定义设置,使用默认路径 `~/.cache/huggingface/`。

### 模型权重来源

- **Qwen/Qwen3-4B**: 通过 HuggingFace Hub 自动下载,缓存在 `~/.cache/huggingface/hub/models--Qwen--Qwen3-4B/` (7.6GB)
- 这是 gated 模型,需要 HF 账号 + accept license + `hf auth login`

### 数据来源

- `data/high/` 和 `data/mid/` 是手动放入的原始 JSONL 数据
- `data/verl_sft/` 是由 `convert_graph_json_to_verl_sft.py` 生成的,可以重新生成
- 数据需要跟随代码仓库一起提交(或单独传输),不是从网上下载的

---

## 总结: 这个环境的特点

1. **极其简单**: 只做 SFT,不涉及 vLLM/SGLang/Megatron/DeepSpeed
2. **verl base image 就够了**: 不需要 app image
3. **唯一的兼容性风险**: 当前 transformers 5.5.0 太新,和 verl 0.5.0 有一处不兼容(已 patch)。官方镜像自带 transformers 4.51+,反而没这个问题
4. **代码无硬编码路径**: 迁移时不需要改代码里的路径
5. **HF token 需要重新登录**: 新环境执行 `hf auth login`
