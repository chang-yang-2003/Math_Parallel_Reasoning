# SETUP_NOTES

README 的补充细节。按需查阅，不需要从头读到尾。

## 1. 训练超参详解

超参定义在 `scripts/run_sft_qwen3_4b_lora.sh`，全部可通过同名环境变量覆盖。

### LoRA 配置

- **rank=16, alpha=32**: alpha/rank=2 是常用的 LoRA scaling 比例。rank=16 在 4B 模型上能覆盖足够的表达能力，同时显存开销 < 200MB。
- **target_modules=all-linear**: 对模型中所有 Linear 层（包括 q/k/v/o_proj、gate/up/down_proj）都加 LoRA adapter。相比只加 q_proj/v_proj，能力更强，训练显存只多约 30%。

### 序列长度

- **max_seq_len=3072**: 数据 token 长度分布为 p50=811, p90=1084, p95=1177, max=2330。3072 能容纳 100% 的样本（含 chat template 开销），留有余量。
- 如果 OOM，降到 2048 仍能覆盖 >99% 样本。

### Batch size

- **micro_batch_size_per_gpu=1, train_batch_size=2**: 单卡 4090 (48GB) 下，LoRA + bf16 + gradient checkpointing + max_len=3072，micro batch 1 是稳定不 OOM 的配置。global batch 2 意味着 2 步梯度累积。
- 不建议在 4090 单卡上把 micro batch 开到 2，长序列（>2000 tokens）会 OOM。

### Learning rate

- **lr=5e-5, cosine schedule, 10% warmup**: 这是 LoRA SFT 的常用起步配置。如果训练 loss 下降太慢可以尝试 1e-4；如果 loss 震荡可以降到 2e-5。

### 多卡调整方向

在多卡服务器（如 8xA100）上：

```bash
NPROC_PER_NODE=8 \
MICRO_BATCH_SIZE_PER_GPU=2 \
TRAIN_BATCH_SIZE=32 \
LR=1e-4 \
bash scripts/run_sft_qwen3_4b_lora.sh
```

经验法则：
- `NPROC_PER_NODE` = 实际 GPU 数
- `MICRO_BATCH_SIZE_PER_GPU` 可以开到 2-4（A100 80GB）
- `TRAIN_BATCH_SIZE` = NPROC × MICRO × grad_accum_steps，推荐 16-64
- LR：global batch 增大时适度调高，但不要线性 scale。LoRA SFT 对 LR 不敏感，5e-5 到 2e-4 区间内实验，上限不超过 2e-4
- `TRAIN_BATCH_SIZE` 必须能被 `NPROC_PER_NODE` 整除

## 2. 数据格式详解

### 原始数据

每条 JSONL 记录的结构：

```json
{
  "source_line_number": 1,
  "original_problem": "数学问题文本...",
  "generated_graph": {
    "task_analysis": "问题结构分析",
    "selected_mode": "serial | strategy | decompose | verify",
    "selected_width": 1,
    "selection_rationale": "为什么选这个 mode",
    "why_not_others": [{"mode": "strategy", "reason": "..."}],
    "branches": [{"id": 1, "role": "...", "goal": "...", "input_text": "..."}],
    "merge_instruction": "如何合并分支输出"
  },
  "selected_mode": "serial",
  "source_file": "xxx.jsonl"
}
```

四种 mode 的含义：
- **serial**: 单链推理，适合简单题或强顺序依赖题
- **strategy**: 并行探索不同解法（不拆问题，拆视角）
- **decompose**: 拆成独立子问题，各分支自洽可单独求解
- **verify**: 主解分支 + 独立校验/反证/边界检查分支

### 转换逻辑

`tools/convert_graph_json_to_verl_sft.py` 的处理流程：

1. **Budget 推断**: 从文件路径的目录名提取（`data/high/` → high, `data/mid/` → mid）
2. **System prompt**: 动态填入 budget，如 `"analyze the problem under a high compute budget"`
3. **User prompt**: 格式为 `Domain: math\nBudget: {budget}\n\nProblem:\n{original_problem}`
4. **Assistant message**: `json.dumps(generated_graph, ensure_ascii=False)` 原样序列化
5. **Train/val 切分**: 按 `selected_mode` 分层采样（stratified split），seed=42, val_ratio=0.02
6. **长度过滤**: 超过 `--max_length` 的样本跳过（当前数据 max=2330，全部在 3072 内）

### 转换后的 parquet 列

| 列名 | 类型 | 内容 |
|------|------|------|
| `messages` | list[dict] | `[{system}, {user}, {assistant}]` 三轮对话 |
| `selected_mode` | str | serial / strategy / decompose / verify |
| `selected_width` | int | 分支数（serial=1, 其他 1-4） |
| `source_line_number` | int | 原始数据中的行号 |
| `source_file` | str | 来源文件名 |

### 数据检查

`tools/inspect_sft_batch.py` 检查项：
- assistant message 是否为合法 JSON
- 解析出的 `selected_mode` 是否和行级字段一致
- 每条样本的 token 长度（使用 tokenizer 的 `apply_chat_template`）

## 3. Checkpoint 处理

### 存储结构

```
checkpoints/qwen3_4b_graph_planner_lora/
├── latest_checkpointed_iteration.txt   # 记录最新 step 号
└── global_step_N/
    ├── model_world_size_1_rank_0.pt    # FSDP 分片模型状态 (含 LoRA 参数)
    ├── optim_world_size_1_rank_0.pt    # 优化器状态
    ├── extra_state_world_size_1_rank_0.pt  # lr scheduler 等
    ├── data.pt                         # dataloader 状态 (用于续训)
    ├── fsdp_config.json
    └── huggingface/                    # 已 merge 的完整 HF 格式模型
        ├── config.json
        ├── model-00001-of-00002.safetensors
        ├── model-00002-of-00002.safetensors
        ├── tokenizer.json
        └── ...
```

**重要**: `huggingface/` 子目录里的是 **LoRA 已合并回 base 的完整模型**（约 8.4GB），不是独立的 adapter 文件。verl 在 checkpoint 时自动做了 merge。

### 续训

将 `RESUME_MODE` 设为 `auto`（从最新 checkpoint 自动恢复）或 `resume_path`（指定路径）：

```bash
RESUME_MODE=auto bash scripts/run_sft_qwen3_4b_lora.sh
```

verl 会从 `checkpoints/qwen3_4b_graph_planner_lora/latest_checkpointed_iteration.txt` 读取最新 step，加载 model/optimizer/dataloader 状态继续训练。

### 用 checkpoint 做推理

`huggingface/` 子目录是标准 HF 格式，可以直接用 transformers 加载：

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
# system prompt 必须和训练时一致，复用转换脚本中的定义
from tools.convert_graph_json_to_verl_sft import build_system_prompt

model_path = "./checkpoints/qwen3_4b_graph_planner_lora/global_step_N/huggingface"
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype="auto",
    device_map="auto",
    trust_remote_code=True,
)

budget = "mid"  # 或 "high"
messages = [
    {"role": "system", "content": build_system_prompt(budget)},
    {"role": "user", "content": f"Domain: math\nBudget: {budget}\n\nProblem:\n你的数学问题..."},
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=2048)
print(tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True))
```

不需要额外安装 peft 或加载 adapter——checkpoint 已经是合并后的完整模型。

system prompt 的完整定义在 `tools/convert_graph_json_to_verl_sft.py` 的 `SYSTEM_PROMPT_TEMPLATE` 常量中，`build_system_prompt(budget)` 会将 `{budget}` 替换为实际值（"mid" 或 "high"）。推理时必须使用和训练时一致的 prompt，否则输出质量会下降。

## 4. 推理引擎 vllm 注意事项

当前镜像 `verlai/verl:app-verl0.5-vllm0.10.0-mcore0.13.0-te2.2` 预装了：
- vllm 0.10.0
- megatron-core 0.13.0
- transformer-engine 2.2

**SFT 阶段完全不会用到这些组件**，verl 的 `fsdp_sft_trainer` 只依赖 PyTorch FSDP + peft。

⚠️ **不要在当前镜像里 `pip install sglang` 或升级 vllm**。这些包和镜像中预编译的 CUDA 扩展（flash-attn、xformers、transformer-engine）的 ABI 强耦合，手动装会导致运行时 segfault 或 CUDA 错误。

如果后续 RL 阶段需要 sglang 做 rollout，正确做法是换镜像：

```
verlai/verl:app-verl0.5-sglang0.4.10.post2-mcore0.13.0-te2.2
```

## 5. 故障排除

（README 已覆盖：模型下载失败、GPU OOM、FSDP warning。以下是补充。）

**模型缓存损坏（下载中断后再次运行报错）**

`run.sh` 设置了 `HF_HOME=/workspace/PR_SFT_F/.cache/hf`，模型缓存在宿主机项目目录下：

```bash
rm -rf /workspace/PR_SFT_F/.cache/hf/hub/models--Qwen--Qwen3-4B
# 重新运行训练，会自动重新下载
```

RunPod 用户如果没用 `run.sh`（直接 pip install），`HF_HOME` 可能未设置，此时默认路径是 `~/.cache/huggingface/hub/`。

**transformers 被意外升级到不兼容版本**

```bash
pip install "transformers>=4.53,<5.0" --force-reinstall
```

`requirements.txt` 已 pin 了版本范围，正常 `pip install -r requirements.txt` 不会超出。但如果手动 `pip install transformers` 或安装了其他包导致升级，用上面的命令强制回退。

**容器内 CUDA 不可见（`nvidia-smi` 报错）**

检查顺序：
1. 宿主机 `nvidia-smi` 是否正常
2. `nvidia-container-toolkit` 是否安装：`dpkg -l | grep nvidia-container`
3. Docker daemon 是否重启过：`sudo systemctl restart docker`
4. `run.sh` 里的 `--runtime=nvidia --gpus all` 是否正确传递

**wandb 报错或要求登录**

如果不需要 wandb logging：
```bash
export WANDB_MODE=disabled
```

训练脚本默认 `trainer.logger=console`，不会主动调 wandb。但如果环境里有 wandb 自动初始化的 hook，用上面的变量禁用。

**训练第一个 step 卡很久**

正常现象。首次 forward 时 PyTorch 编译和缓存 CUDA kernel（特别是 flash-attn），通常 30 秒到 2 分钟。之后每 step 约 2-3 秒（4090 单卡）。

**/workspace 数据丢失（RunPod）**

RunPod Pod 的 Container Disk 是临时的，停机后清空。数据持久化必须挂 Network Volume 到 `/workspace`。检查 Pod 配置中 Volume Mount Path 是否设为 `/workspace`。

## 6. 项目演进上下文

本 SFT pipeline 是 NPR-Select 项目的 **Stage A: Operator Graph SFT**。

后续阶段：
- **Stage B**: Graph Preference Learning（在 utility gap 明显的图对上做 DPO/ORPO）
- **Stage C**: Branch-Aware RL（带反事实分支 credit 的强化学习）

详细研究路线见 `docs/research/GPT最终方案.md`。
