# SETUP_NOTES

README 的补充细节。按需查阅。

## 1. 训练超参详解

超参定义在 `scripts/train_sft.py`，shell 包装器 `scripts/run_sft_qwen3_4b_lora.sh` 通过环境变量覆盖。

### LoRA 配置

- **rank=16, alpha=32**: alpha/rank=2 是常用的 LoRA scaling 比例。rank=16 在 4B 模型上能覆盖足够的表达能力，同时 adapter 只占 ~132MB。
- **target_modules=all-linear**: 对模型中所有 Linear 层（q/k/v/o_proj、gate/up/down_proj）都加 LoRA adapter。相比只加 q_proj/v_proj，能力更强，训练显存只多约 30%。

### 序列长度

- **max_length=3072**: 数据 token 长度分布为 p50=811, p90=1084, p95=1177, max=2330。3072 能容纳 100% 的样本（含 chat template 开销），留有余量。
- 如果 OOM，降到 2048 仍能覆盖 >99% 样本。

### Batch size

- **micro_batch_size=1, grad_accum_steps=2**: 单卡 24GB 显存下，LoRA + bf16 + gradient checkpointing + max_len=3072 的稳定配置。全局 batch = 1 × 2 = 2。
- 48GB 显存的卡可以尝试 `MICRO_BATCH_SIZE=2 GRAD_ACCUM_STEPS=2`（global batch = 4）。

### Learning rate

- **lr=5e-5, cosine schedule, 10% warmup**: 这是 LoRA SFT 的常用起步配置。如果训练 loss 下降太慢可以尝试 1e-4；如果 loss 震荡可以降到 2e-5。

### 多卡调整方向

TRL 使用 accelerate 驱动多卡。在多卡服务器上：

```bash
accelerate launch --num_processes 8 scripts/train_sft.py \
    --micro_batch_size 2 \
    --grad_accum_steps 2 \
    --lr 1e-4
```

经验法则：
- `num_processes` = 实际 GPU 数
- `micro_batch_size` 可以开到 2-4（A100 80GB）
- 全局 batch = num_processes × micro_batch × grad_accum_steps，推荐 16-64
- LR 不要线性 scale，LoRA SFT 对 LR 不敏感，5e-5 到 2e-4 区间内实验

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

`tools/convert_graph_json_to_trl_sft.py` 的处理流程：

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

TRL 的 `SFTTrainer` 会自动识别 `messages` 列为 conversational 格式，应用 tokenizer 的 chat template，并对 assistant 部分计算 loss（mask 掉 system/user 部分）。

### 数据检查

`tools/inspect_sft_batch.py` 检查项：
- assistant message 是否为合法 JSON
- 解析出的 `selected_mode` 是否和行级字段一致
- 每条样本的 token 长度

## 3. Checkpoint 处理

### 存储结构

TRL 保存的是**独立的 LoRA adapter**，不是合并后的全模型：

```
checkpoints/qwen3_4b_graph_planner_lora/
├── adapter_config.json            # LoRA 配置 (rank, alpha, target_modules)
├── adapter_model.safetensors      # LoRA 权重 (~132MB)
├── tokenizer.json
├── tokenizer_config.json
├── chat_template.jinja
├── training_args.bin
├── README.md                       # 自动生成的 model card
└── checkpoint-N/                   # 训练中间 checkpoint (按 save_steps 保存)
    └── ...
```

### 续训

```bash
RESUME_CHECKPOINT=./checkpoints/qwen3_4b_graph_planner_lora/checkpoint-N \
bash scripts/run_sft_qwen3_4b_lora.sh
```

或直接用 Python 脚本：
```bash
python3 scripts/train_sft.py --resume_from_checkpoint ./checkpoints/qwen3_4b_graph_planner_lora/checkpoint-N
```

### 用 LoRA checkpoint 做推理

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
# system prompt 必须和训练时一致
from tools.convert_graph_json_to_trl_sft import build_system_prompt

base_model_name = "Qwen/Qwen3-4B"
adapter_path = "./checkpoints/qwen3_4b_graph_planner_lora"

tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    dtype="auto",
    device_map="auto",
    trust_remote_code=True,
)
model = PeftModel.from_pretrained(base_model, adapter_path)
model.eval()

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

**如果需要合并 LoRA 回 base 模型**（方便部署到不支持 PEFT 的推理引擎）：

```python
merged_model = model.merge_and_unload()
merged_model.save_pretrained("./merged_model")
tokenizer.save_pretrained("./merged_model")
```

system prompt 的完整定义在 `tools/convert_graph_json_to_trl_sft.py` 的 `SYSTEM_PROMPT_TEMPLATE` 常量中，`build_system_prompt(budget)` 会将 `{budget}` 替换为实际值（"mid" 或 "high"）。推理时必须使用和训练时一致的 prompt，否则输出质量会下降。

## 4. 故障排除

（README 已覆盖：模型下载失败、GPU OOM、flash-attn 编译失败。以下是补充。）

**模型缓存损坏（下载中断后再次运行报错）**

模型默认缓存在 `~/.cache/huggingface/hub/`（或 `$HF_HOME/hub/`）：

```bash
rm -rf ~/.cache/huggingface/hub/models--Qwen--Qwen3-4B
# 重新运行训练，会自动重新下载
```

**CUDA 不可见（`nvidia-smi` 报错）**

检查顺序：
1. NVIDIA 驱动是否安装：`nvidia-smi`
2. CUDA Toolkit 是否安装：`nvcc --version`
3. PyTorch 是否识别 GPU：`python3 -c "import torch; print(torch.cuda.is_available())"`

**wandb 报错或要求登录**

训练脚本默认设置 `report_to="none"`，不会调 wandb。如果你想启用 wandb logging：
```bash
export WANDB_API_KEY=<你的key>
# 然后修改 scripts/train_sft.py 中 sft_config 的 report_to="wandb"
```

**训练第一个 step 卡很久**

正常现象。首次 forward 时 PyTorch 编译和缓存 CUDA kernel（特别是 flash-attn），通常 30 秒到 2 分钟。之后每 step 约 2-3 秒（4090 单卡）。

**pip 安装 PyTorch 时下载的是 CPU 版本**

确保安装时带 `--extra-index-url`：
```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

`setup.sh` 已自动处理。

**TRL `warmup_ratio is deprecated` 警告**

TRL 1.0 把 `warmup_ratio` 标记为 deprecated（将在 v5.2 移除），建议用 `warmup_steps`。当前版本仍可用，警告可忽略。

## 5. 项目演进上下文

本 SFT pipeline 是 NPR-Select 项目的 **Stage A: Operator Graph SFT**。

后续阶段：
- **Stage B**: Graph Preference Learning（在 utility gap 明显的图对上做 DPO/ORPO，TRL 的 `DPOTrainer` 可直接复用）
- **Stage C**: Branch-Aware RL（带反事实分支 credit 的强化学习）

详细研究路线见 `docs/research/GPT最终方案.md`。
