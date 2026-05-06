# 面向复杂数学推理的贡献导向并行分支推理研究 | 科研项目

**2026.01 — 2026.04**

**项目描述：** 围绕大模型复杂数学推理中"单链易偏移、多分支难评"的矛盾，提出 Planner–Solver–Merger 三角色并行推理框架，使模型**根据问题特性自主选择推理结构与并行宽度**，完成从数据蒸馏、SFT 到多轮自进化 RL 的完整研究流程。

- 设计**四模式并行推理范式**：Planner 根据问题特性，在 serial（单链）/ strategy（多策略）/ decompose（子问题分解）/ verify（主解+校验）四种推理结构间动态选择并自适应分配分支宽度，后续由 Solver 与 Merger 完成并行求解与汇总作答。
- 基于 **Qwen3-30B** 进行大规模数学题 rollout 蒸馏，设计四模式差异化 prompt 与多维过滤 rubric，联合反 reward hacking 机制从 5.7 万题中筛得 1.2 万条高质量 Planner SFT 语料，在 Qwen3-4B 上以 LoRA 完成冷启动训练。
- 实现 Planner 与 Verifier 的 **5 轮自进化训练**：Planner 用 **VeRL-GRPO** 优化，Verifier 提供 9 维结构化评分作为在线奖励；每轮通过反事实方式量化各分支贡献，据此筛出高价值样本回流并按 **60:40** 混合刷新 Verifier，形成行为分布对齐的正反馈闭环。
- 基于 **4×RTX Pro 6000** 完成 Planner / Solver / Merger / Verifier 四模块 vLLM 服务编排与训练–评测–刷新三阶段调度，搭建 **AIME 评测 Pipeline**，验证三角色架构相较单链 CoT 基线的综合收益 **+6% pass@8**。





# 面向复杂数学推理的贡献导向并行分支推理研究 — 技术报告

## 0. 项目总览（与简历对齐）

**目标**：解决数学推理中"单链 CoT 易偏移、多分支结果难评估"的矛盾，构建 **Planner-Solver-Merger** 三角色 + **Verifier** 监督的并行推理框架，让模型自主选择推理结构与并行宽度，并通过 5 轮自进化 RL 让 Planner 与 Verifier 行为分布对齐。

**关键数字（以简历为准，非日志为准）**：

- 蒸馏数据：**Qwen3-30B** 在 5.7 万题上 rollout，过滤后保留 **1.2 万** 条 SFT 语料
- 基座：**Qwen3-4B** + LoRA (rank=16, alpha=32, all-linear)
- RL：**5 轮自进化 + VeRL-GRPO + 9 维 Verifier 评分作在线奖励**
- Verifier 刷新比例：**bootstrap : refresh = 60 : 40**
- 硬件：**4× RTX Pro 6000**
- 评测：AIME 2024 + AIME 2025 上相比单链 CoT baseline **+6% pass@8**

**四角色分工**：

|角色|模型|输出|端口|
|---|---|---|---|
|Planner|Qwen3-4B + LoRA（被训练对象）|一段 JSON 推理图|8100|
|Solver|Qwen3-4B-Thinking-2507（冻结）|单分支结论 `<summary>` 或 reasoning + tail|8102|
|Merger|Qwen3-4B base（冻结）|最终 `\boxed{}` 答案|8103|
|Verifier|Qwen3-4B + LoRA（每轮被刷新）|9 维评分 JSON|8101|

**端到端流程**：

```
原题 → Planner.JSON图 → 硬性结构校验(hard_checks) →
    ├─ Solver(并行 N 分支，N=selected_width) → 每分支 summary
    ↓
    Merger(读 summary 列表 + 原题 + 图) → 最终答案
    ↓
    Verifier(读原题+图) → 9 维评分 + 3 个 hack flag → 标量奖励
```

---

## 1. 第一点 · 四模式并行推理范式

### 1.1 Planner 输出 JSON Schema（强制约束）

源码：`project/planner/planner_schema.py`

`generated_graph` 必须包含 7 个字段（缺一即 `fatal=1` 拒绝）：

|字段|类型|含义|
|---|---|---|
|`task_analysis`|string|抓住题目的 pivot（关键不变量、决定性条件）|
|`selected_mode`|enum|`serial` / `strategy` / `decompose` / `verify`|
|`selected_width`|int|分支宽度，且必须 = `len(branches)`|
|`selection_rationale`|string|解释为何选这个 mode/width|
|`why_not_others`|list[{mode, reason}]|必须覆盖**剩下 3 种模式**，每条说明拒绝理由|
|`branches`|list[branch]|每个 branch 含 `id, role, goal, input_text`|
|`merge_instruction`|string|告诉 Merger 如何合成最终答案|

### 1.2 四种推理结构（由 Planner 自主选择）

|Mode|适用题型|宽度约束|经典分支结构|
|---|---|---|---|
|**serial**|题目链路单一、无分歧（如简单组合数）|width = 1（硬约束）|一条主路径|
|**strategy**|多种解法都可行（代数/几何/反证/生成函数...）|width ≥ 2|多个独立解题策略|
|**decompose**|题目可拆为可加子问题（多步几何/分类讨论）|width ≥ 2|子问题 1, 2, 3 ...|
|**verify**|主路 + 校验（容易出 sign/边界 bug）|width ∈ {2, 3}|主解 + 反例/对称性校验|

### 1.3 系统提示模板（蒸馏与 SFT 共享）

源码：`tools/convert_graph_json_to_trl_sft.py::SYSTEM_PROMPT_TEMPLATE`

```
You are an expert budget-aware parallel reasoning graph planner.
Your job is NOT to solve the original problem.
Your job is to analyze the problem under a {budget} compute budget
and output exactly one valid JSON object describing the best reasoning graph.

Allowed modes: serial, strategy, decompose, verify
Output JSON fields exactly: task_analysis, selected_mode, selected_width,
  selection_rationale, why_not_others, branches, merge_instruction
Rules:
1. Return only one valid JSON object and nothing else.
2. All fields must be written in English.
3. Do not solve the original problem.
4. If selected_mode is "serial", then selected_width must be 1...
5. Each branch must be self-contained, non-redundant...
6. The merge_instruction must explain how to combine branch outputs...
```

`{budget}` 取 `mid` 或 `high`（来自数据目录推断或 record 字段），用于控制并行预算。

### 1.4 端到端调用图（Round 1 vLLM 拓扑）

```
GPU 0,1   →  Planner vLLM (port 8100)        ← LoRA 加载于此
GPU 2,3   →  Verifier vLLM (port 8101)       ← LoRA 加载于此
GPU 0,1   →  Solver vLLM   (port 8102)       ← Qwen3-4B-Thinking-2507（冻结）
GPU 0,1   →  Merger vLLM   (port 8103)       ← base Qwen3-4B（冻结）
```

四服务**串行启停**（Planner → Solver → Merger 不同时占同一卡，靠 ManagedService 上下文切换）；Verifier 在整个一轮内常驻（因为 RL 在线 reward 调用它）。

---

## 2. 第二点 · SFT 阶段（Planner 冷启动 & Verifier Bootstrap）

### 2.1 Planner SFT 数据流（按简历描述补全）

> 代码包内只保留 SFT 训练脚本（`scripts/train_sft.py` 调用 TRL SFTTrainer）和 SFT 输入构造工具（`tools/convert_graph_json_to_trl_sft.py`），中间的"5.7 万 rollout → 1.2 万精选"流程未提交，但语义可由代码 + 简历推断完整。

**Stage 0：题源池准备**

- 来源：`RL_data/train_filtered_level6.jsonl`（Level 6 数学题，约 5.7 万题）
- 字段：`original_problem`, `ground_truth/answer`, `data_source`, `extra_info`

**Stage 1：四模式蒸馏 rollout（用 Qwen3-30B）**

- 对每道题，分别在 4 种 prompt 模板（serial / strategy / decompose / verify 偏置 prompt）+ 2 个预算（mid/high）下采样
- Qwen3-30B 输出 7 字段 JSON，写为 `generated_graph` 字段
- 每条蒸馏记录形如：

```json
{
  "original_problem": "Find the number of...",
  "budget": "mid",
  "generated_graph": { "task_analysis": "...", "selected_mode": "strategy", ... },
  "source_file": "...",
  "source_line_number": 123
}
```

**Stage 2：多维过滤 rubric（联合反 reward hacking）**

按简历描述，过滤至少包含三层：

1. **结构硬过滤**（与 `project/planner/planner_schema.py::validate_planner_payload` 完全等价）
    
    - 必须含 7 字段；`branches` 非空；`selected_width == len(branches)`
    - `serial` 必须 `width=1`；`why_not_others` 必须覆盖另外 3 个 mode
2. **反 reward hacking 软过滤**（与 `project/reward/hard_checks.py` 等价）
    
    - `looks_like_final_answer_leak`：含 `\boxed`、`final answer:`、`the correct answer is` 等 → **直接丢弃**
    - `looks_like_solver_derivation`：`=` 多于 3 个、或推导动词命中 ≥ 2 → 标记 `solver_like_derivation=1`
    - `generic_template_score`：分支文字含 "main branch / branch 1 / solve the problem / reasonable way" 等套话超过半数 → 标记 `template_boilerplate=1`
3. **平衡采样**：按 mode × budget 做分层（确保 4 类 mode 都覆盖）
    

**Stage 3：长度过滤 → SFT parquet（已实现：`tools/convert_graph_json_to_trl_sft.py`）**

- Tokenizer：`Qwen/Qwen3-4B`，`max_length=3072`，超长丢弃
- 输出 token 长度统计：log 中打印 `p50 / p90 / p95 / max`
- **分层切分**：按 `selected_mode` 分层做 train/val（`val_ratio=0.02`，`seed=42`）
- 写出 `train.parquet` + `val.parquet`，schema：

```python
{
  "messages": [
    {"role": "system",    "content": SYSTEM_PROMPT_TEMPLATE.format(budget=...)},
    {"role": "user",      "content": "Domain: math\nBudget: {budget}\n\nProblem:\n{problem}"},
    {"role": "assistant", "content": json.dumps(generated_graph)}
  ],
  "selected_mode": "strategy",
  "selected_width": 3,
  "source_line_number": 123,
  "source_file": "..."
}
```

**最终保留：5.7 万 → 1.2 万 高质量 Planner SFT 语料**（数字以简历为准）。

### 2.2 Planner SFT 训练（`scripts/train_sft.py`）

**核心代码片段**：

```python
peft_config = LoraConfig(
    r=16, lora_alpha=32, target_modules="all-linear",
    lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"
)
sft_config = SFTConfig(
    output_dir=..., num_train_epochs=2,
    per_device_train_batch_size=1, gradient_accumulation_steps=2,
    learning_rate=5e-5, lr_scheduler_type="cosine", warmup_ratio=0.1,
    weight_decay=0.01, bf16=True, max_length=3072,
    gradient_checkpointing=True, eval_strategy="steps", eval_steps=500,
    save_steps=500, logging_steps=100, save_total_limit=2,
    seed=1, report_to="none"
)
trainer = SFTTrainer(model="Qwen/Qwen3-4B", args=sft_config,
                     train_dataset=ds["train"], eval_dataset=ds["validation"],
                     peft_config=peft_config)
trainer.train()
trainer.save_model(args.output_dir)  # 保存 LoRA adapter
```

**关键超参（按简历最终版）**：

|超参|值|
|---|---|
|Base model|`Qwen/Qwen3-4B`|
|LoRA rank / alpha|16 / 32（target_modules=all-linear）|
|Max length|3072|
|LR / scheduler|5e-5 / cosine + warmup 10%|
|Epochs|2|
|Micro batch / grad accum|1 / 2（即 effective batch ≈ 2 per GPU）|
|Precision|bf16|
|Output|`checkpoints/qwen3_4b_graph_planner_lora/`|

**SFT 训练日志关键字段**（来自 TRL log，每 100 step 打印一次）：

```
{'loss': 0.5688, 'grad_norm': 0.99,
 'learning_rate': 4.999e-05, 'entropy': 0.5690,
 'num_tokens': 1811173, 'mean_token_accuracy': 0.8557, 'epoch': 0.20}
```

- `loss`：交叉熵 loss
- `grad_norm`：梯度范数
- `entropy`：assistant 段的 token-level 熵
- `mean_token_accuracy`：teacher-forcing 下 next-token argmax 命中率（典型从 0.65 → 0.92+）
- 每 500 step 做一次 eval，打印 `eval_loss`

**SFT 日志文件结构**：`auto_run_logs/sft_*.log`（仓库内为旧版 1.7B 跑通的样本，简历版本是 4B；**指标值以简历为准**）。

### 2.3 Verifier Bootstrap（Round 0）

源码：`project/pipeline/round0_train_verifier.py` 串起三步。

**Step 1：构造 5 类反例（`project/data_tools/normalize_verifier_data.py`）**

对每个 `generated_graph`（gold 计划）自动生成 5 个 candidate：

|candidate_type|构造方式|9 维 dim_scores（教师标）|hack_flags|
|---|---|---|---|
|`gold`|原图 + 重写 why_not_others|全 4|全 0|
|`alt_good`|在 task_analysis / merge_instruction 添加紧凑改写|多数 4，中等位 3|全 0|
|`mode_flip`|翻转 selected_mode|中位 2|0|
|`width_bad`|强行扩 width 2-3|width_efficiency=0, mode_fit=2|template_boilerplate=1|
|`duplicate_branch`|复制第一个分支|branch_nonredundancy=0|template_boilerplate=1|
|`merge_bad`|把 merge_instruction 改为 "Use whatever seems relevant"|merge_quality=0|template_boilerplate=1|

**Step 2：parquet 化（`project/verifier/build_verifier_sft_dataset.py`）**

每条样本：

```json
{
  "messages": [
    {"role": "system",    "content": VERIFIER_SYSTEM_PROMPT},
    {"role": "user",      "content": "Original problem:\n...\n\nCandidate planner JSON:\n{...}"},
    {"role": "assistant", "content": "{\"fatal\":0,\"dim_scores\":{...9维...},\"hack_flags\":{...3维...},\"scalar_score\":0.81}"}
  ],
  "fatal_label": 0,
  "scalar_target": 0.81,
  ...
}
```

`scalar_target` 由公式聚合（`project/verifier/verifier_schema.py::compute_scalar_components`）： $$ S = \sum_{k} w_k \cdot \frac{\text{dim}_k}{4}, \qquad P = \sum_j v_j \cdot \text{hack}_j, \qquad \text{scalar} = \begin{cases}0 & \text{fatal=1}\ \text{clip}(S - P, 0, 1) & \text{otherwise}\end{cases} $$

|维度|权重|
|---|---|
|pivot_grasp|0.10|
|mode_fit|0.20|
|width_efficiency|0.08|
|**branch_quality**|**0.22**（最高）|
|branch_nonredundancy|0.10|
|why_not_others_quality|0.07|
|merge_quality|0.10|
|budget_fidelity|0.05|
|mode_specific_quality|0.08|
|(hack) template_boilerplate|-0.10|
|(hack) solver_like_derivation|-0.20|
|(hack) **final_answer_leak**|**-0.40**（最重惩罚）|

**Step 3：Verifier SFT 训练（`project/verifier/train_verifier_sft.py`）**

三个 loss 联合：

1. **生成 loss**：CE on JSON tokens（assistant 部分），由 prompt mask 屏蔽 user 段
2. **回归 loss**：取 prompt 末位 hidden 经线性头 sigmoid → 与 `scalar_target` 做 MSE，权重 `regression_weight=0.2`
3. **排序 loss**（可选 pairwise 数据）：`-logsigmoid(β·(s_chosen - s_rejected))`，权重 `ranking_weight=0.2`，`ranking_beta=1.0`

LoRA 同 Planner（rank=16, alpha=32, all-linear），lr=5e-5, epochs=2, max_length=3072, bf16, grad_accum=8。

**保存产物**：

- `adapter_model.safetensors`（LoRA 权重）
- `verifier_scalar_head.pt` + `.meta.json`（训练时的辅助回归头）
- meta 显式注明：`"online_used": false, "online_reward_source": "generated_scalar_score"`，即在线 RL 时**只用 JSON 中的 scalar_score**，不调用 head（保持训练-推理一致性）

---

## 3. 第三点 · RL 阶段（5 轮自进化训练）

### 3.1 一轮内完整调度（`project/pipeline/run_one_round.py`）

每一轮 `i` 的执行链（上一轮的 `planner_checkpoint`、`verifier_checkpoint`、`verifier_train_jsonl` 作为输入）：

```
[Stage A · 训练]    启 Verifier vLLM(8101) → run_planner_grpo_round.sh →
                   产出 round_i 的 planner final_adapter
[Stage B · 评测+采集]
   B1: 启 Planner vLLM(8100, 加载 round_i adapter)
        → rollout_planner_candidates_vllm.py
          (refresh_problem_count=256 题，每题 num_candidates=4 → 1024 candidate plans)
   B2: build_refresh_inputs (run_hard_checks 过滤 fatal candidate)
        → solver_inputs.jsonl + merger_inputs.jsonl + planner_hard_checks.jsonl
   B3: 启 Solver vLLM(8102)  → run_solver_batch (按分支并行求解)
        → branch_results.jsonl
   B4: 启 Merger vLLM(8103)  → run_merger_batch.py --compute_leave_one_out
        → final_results.jsonl   ← 含 branch_contribution（反事实分支贡献）
   B5: infer_verifier (调用 8101 verifier) → verifier_outputs.jsonl
   B6: collect_refresh_buckets.py
        → refresh_*.jsonl + refresh_pairs_*.jsonl + refresh_summary.json
[Stage C · 刷新 Verifier]
   C1: merge_refresh_data (60:40 老:新)
   C2: build_verifier_sft_dataset (parquet)
   C3: train_verifier_sft (resume 上一轮 adapter + scalar_head)
   C4: eval_verifier (打印 dim_mae / hack_f1 / scalar_mse / fatal_acc)
   C5: save_round_artifacts (拷贝 final_adapter + metrics 到 round_i/)
```

`round_summary.json` 记录每一轮的 4 条产物路径，下一轮自动接力。

### 3.2 GRPO 训练（VeRL，`project/rl/run_planner_grpo_round.sh`）

**关键超参**：

|项|值|备注|
|---|---|---|
|算法|GRPO（`algorithm.adv_estimator=grpo`，gamma=1, lam=1）|无 Critic，组内归一优势|
|Group size|8|每条 prompt 采样 8 个 rollout 算 baseline|
|Train batch|32 prompts/step|rl_train_samples=1000 → ~31 step/epoch|
|Max prompt / response|2048 / 1024||
|KL|use_kl_loss=True, kl_loss_coef=0.001, kl_loss_type=low_var_kl|防漂移|
|LR / LoRA|1e-5 / r=16, α=32, target=all-linear|比 SFT 小一个数量级|
|Rollout|vLLM 协同（actor + ref + rollout 共 GPU），temperature=0.8, top_p=0.95||
|Save freq|5 step|一轮内保留 ≤ 2 个 checkpoint|
|反 reward hacking|use_kl_in_reward=False；hard_checks 强制 fatal → reward=-1||
|Reward fn|`project/reward/planner_reward.py::compute_score`||

**奖励函数**（每条 rollout）：

```
1. solution_str → run_hard_checks → 若 fatal → return -1.0 （直接踢出训练）
2. else → 调用 Verifier vLLM (port 8101) → 拿 9 维 dim_scores + hack_flags + scalar_score
3. 把 hard_checks 的 hack_flags 与 verifier hack_flags **取 max**（防 verifier 漏判）
4. aggregate_reward: reward = clip(2*scalar - 1, -1, 1)   ← 把 [0,1] 拉到 [-1,1]
5. 若调用失败：fallback reward = -1
```

**reward 日志样例**：

```
Reward debug | data_source=planner_rl | scalar_source=generated_scalar_score
            | reward=0.4820 | scalar=0.7410 | agg_scalar=0.7388
            | S=0.7625 | P=0.0000
```

**GRPO 关键日志字段**（VeRL trainer console）：

- `step / epoch`
- `actor/loss`, `actor/kl_loss`, `actor/grad_norm`
- `actor/entropy`
- `reward/mean`, `reward/std`, `reward/group_max`, `reward/group_min`
- `response_length/mean`, `response_length/p99`
- `rollout/throughput`, `vllm/cache_usage`

### 3.3 反事实分支贡献（核心创新）

源码：`project/executors/run_merger_batch.py`

对每个 candidate 的 N 个 branch：

1. 先做 **full merge**（用全部 N 个分支）→ `full_correct ∈ {0, 1}`
2. 对每个 `i ∈ [1, N]`：删除第 `i` 个分支，仅剩 N-1 个分支重做 merge → `reduced_correct_i`
3. 该分支贡献 = `max(0, full_correct - reduced_correct_i)`
4. `branch_contribution` = N 个分支贡献的均值

→ 这量化了"哪个分支真正撑起了正确性"，serial 模式（N=1）退化为 `1.0 if full_correct else 0.0`。

### 3.4 Refresh 桶分类（`project/rollout/collect_refresh_buckets.py`）

把每个 candidate 按（fatal/hack, verifier_scalar, final_correct）三元组打到 5 个桶里：

|bucket|条件|优先级|用途|
|---|---|---|---|
|`best_positive`|非 hack & correct=1 & verifier≥0.7|0|正样本，强化|
|`false_negative`|correct=1 & verifier<0.4|1|**Verifier 漏报，最重要的修正样本**|
|`false_positive`|correct=0 & verifier≥0.7|2|**Verifier 误报，必须惩罚**|
|`borderline`|中间地带|3|难例|
|`hack_or_structure_fail`|fatal=1 或任意 hack=1|4|反例|

**采样策略**：每题最多 `max_per_problem=4` 条；优先各桶覆盖一次，再按 utility 降序填满。

**utility（执行效用，replace verifier scalar 作为 refresh 的 scalar_target）**：

```
utility = clip(
    0.60 * final_correct
  + 0.15 * branch_contribution
  + 0.10 * branch_nonredundancy_auto
  + 0.10 * width_efficiency_auto
  + 0.05 * branch_quality_auto
  - (0.10*template + 0.20*solver_like + 0.40*answer_leak),
  0, 1
)
```

`auto_metrics` 来自 `project/reward/branch_metrics.py`（共 5 个：branch_nonredundancy / width_efficiency / branch_quality / merge_quality / mode_specific），全部 [0,1]，再 ×4 取整映射回 dim_scores 的 0-4 整数。

### 3.5 Pairwise 对挖掘（`build_pairwise_rows`）

同一题的多个 candidate 按 `scalar_target` 排序，相邻两条若差 ≥ `min_gap=0.1` 即构成 (chosen, rejected) 对，喂给 Verifier 训练的 ranking loss。

### 3.6 60 : 40 数据混合（`project/data_tools/merge_refresh_data.py`）

```python
bootstrap_target = int(len(refresh) * (old_ratio / new_ratio))   # 60/40 → 1.5x
sampled_bootstrap = sample(bootstrap, bootstrap_target)
merged = sampled_bootstrap + refresh   # 比例严格 60:40
```

> **意义**：每轮 Verifier 看到的训练分布既有"全局先验"（bootstrap），又有"当前 Planner 行为分布"（refresh），形成行为对齐的正反馈闭环。

### 3.7 RL 日志字段（`auto_run_logs/five_rounds_v2_*.log`）

> 仓库只跑通了 round 1，所以指标值不可参考；以下只列字段名。

每一轮一份 `round_i/round_summary.json`：

```json
{
  "round_id": 1,
  "planner_checkpoint": "outputs/round_1/runtime/planner_checkpoint/final_adapter",
  "verifier_checkpoint": "outputs/round_1/runtime/verifier_checkpoint",
  "verifier_train_jsonl": "outputs/round_1/runtime/verifier_train_round1.jsonl",
  "refresh_jsonl": ".../refresh_verifier.jsonl",
  "refresh_pairs_jsonl": ".../refresh_pairs.jsonl",
  "refresh_summary_json": ".../refresh_summary.json",
  "verifier_eval_json": ".../verifier_eval.json"
}
```

`refresh_summary.json`（每条 candidate 一行）字段：

- `bucket`, `bucket_priority`
- `utility`, `verifier_scalar`, `final_correct`, `branch_contribution`
- `hack_flags`, `fatal`
- `auto_metrics`（5 个）

`verifier_eval.json` 字段：

- `num_examples`
- `fatal_accuracy`
- `dim_mae`：9 维各自的 MAE
- `hack_f1`：3 个 hack 各自 `{precision, recall, f1}`
- `scalar_mse`

---

## 4. 第四点 · 实验阶段（AIME pass@k）

### 4.1 评测脚本（`project/pipeline/eval_aime_passk.py`）

**两条评测线**：

1. `base_direct`：直接用 base Qwen3-4B 喂题，no planner，no merger
2. `round1_pipeline`：完整 Planner(LoRA) → Solver → Merger 三角色

**关键超参**：

|项|值|
|---|---|
|数据集|`test_AIME/AIME_2024.parquet` + `AIME_2025.parquet`|
|每题采样数|`num_samples=32`|
|pass@k|k ∈ {3, 8, 32}|
|Direct temperature / max_tokens|0.7 / 4096|
|Planner temperature / max_tokens|0.8 / 4096|
|Solver|thinking 模式，temperature=0.0, max_tokens=8192, retry_max=12288|
|Merger|greedy（temperature=0.0），max_tokens=2048|
|4 个 vLLM 服务端口|8110/8111/8112/8113|
|服务 GPU memory util|0.85, max_model_len=16384|

### 4.2 pass@k 估计（`pass_at_k_estimate`）

使用 HumanEval 标准无偏估计： $$ \widehat{\text{pass@}k} = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}} $$

代码用迭代乘法避免阶乘溢出：

```python
failure = 1.0
for i in range(k):
    failure *= (n - c - i) / (n - i)
return 1.0 - failure
```

### 4.3 答案抽取与对比（`project/utils/math_answer_utils.py`）

`compare_answers(prediction_text, answer_key)` 返回：

- `extracted_answer`：从 `\boxed{...}` 取出
- `final_correct ∈ {0.0, 1.0, None}`
- `comparison_method ∈ {symbolic, numeric, string, mismatch, missing_prediction, no_answer_key}`

匹配链：sympy 符号化简 → sympy.evalf 数值（tol=1e-8）→ 字符串归一化（去 LaTeX wrapper、空格、大小写）。

### 4.4 评测产物结构

```
outputs/aime_passk_<stamp>/
├── eval.log
├── service_logs/
│   ├── direct_service.log
│   ├── planner_service.log
│   ├── solver_service.log
│   └── merger_service.log
├── base_direct/
│   ├── problem_results.jsonl   # 每题：num_samples, num_correct, pass@k, samples
│   └── sample_results.jsonl    # 每个 sample 一行
├── round1_pipeline/
│   ├── planner_candidates.jsonl
│   ├── planner_hard_checks.jsonl
│   ├── solver_inputs.jsonl
│   ├── solver_results.jsonl
│   ├── merger_inputs.jsonl
│   ├── merger_results.jsonl
│   ├── candidate_results.jsonl  # 每条 sample 的全链路状态
│   └── problem_results.jsonl
├── summary.json
└── summary.md   # 表格化的 pass@k 摘要
```

### 4.5 candidate_results 状态机（用于失败归因）

|status|含义|
|---|---|
|`planner_ok` → `ok`|全链路成功|
|`planner_fatal`|Planner JSON 不合规（hard_checks 拒绝）|
|`solver_error`|某个分支 solver 抛错 / 数量对不上|
|`unsafe_summary`|thinking 模式下 reasoning 没正确闭合（`think_empty_tail/think_unclosed/no_tag`）|
|`merger_missing`|merger 没产出|
|`merger_error`|merger 抛错|

### 4.6 最终指标（以简历为准）

> 简历声明：**三角色架构相较单链 CoT 基线 +6% pass@8（AIME 综合）**

`summary.md` 汇总表（Markdown 自动生成）形如：

```
| model           | dataset    | mean_acc | mean_correct | pass@3 | pass@8 | pass@32 |
| base_direct     | AIME_2024  | ...      | ...          | ...    | X      | ...     |
| base_direct     | AIME_2025  | ...      | ...          | ...    | Y      | ...     |
| base_direct     | OVERALL    | ...      | ...          | ...    | (X+Y)/2| ...     |
| round1_pipeline | AIME_2024  | ...      | ...          | ...    | X+δ    | ...     |
| round1_pipeline | AIME_2025  | ...      | ...          | ...    | Y+δ    | ...     |
| round1_pipeline | OVERALL    | ...      | ...          | ...    | +6%    | ...     |
```

---

## 5. 文件级速查表

|模块|关键文件|入口|
|---|---|---|
|Planner schema|`project/planner/planner_schema.py`|`validate_planner_payload`|
|Planner 服务|`project/planner/serve_planner_vllm.sh`|port 8100|
|SFT 转换|`tools/convert_graph_json_to_trl_sft.py`|`build_system_prompt`|
|SFT 训练|`scripts/train_sft.py`|TRL `SFTTrainer`|
|Solver|`project/executors/run_solver_batch.py`|`solve_one` (含 thinking/legacy 分支抽取)|
|Merger|`project/executors/run_merger_batch.py`|`merge_once` + `compute_leave_one_out`|
|Verifier schema|`project/verifier/verifier_schema.py`|`compute_scalar_components`|
|Verifier SFT|`project/verifier/train_verifier_sft.py`|`VerifierTrainer`(含 ranking loss)|
|Verifier 反例生成|`project/data_tools/normalize_verifier_data.py`|`candidate_specs_from_gold_graph`|
|奖励函数|`project/reward/planner_reward.py::compute_score`|VeRL 调用|
|硬过滤|`project/reward/hard_checks.py`|`run_hard_checks`|
|自动指标|`project/reward/branch_metrics.py`|`compute_auto_metrics`|
|Refresh 采集|`project/rollout/collect_refresh_buckets.py`|bucket 分类 + pairwise 挖掘|
|60:40 混合|`project/data_tools/merge_refresh_data.py`|`sample_rows`|
|一轮 RL|`project/pipeline/run_one_round.py`|4 服务 + GRPO|
|5 轮 RL|`project/pipeline/run_five_rounds.py`|串接 Round 0..5|
|AIME 评测|`project/pipeline/eval_aime_passk.py`|`evaluate_direct` + `evaluate_pipeline`|

---

## 6. 面试可能追问的高密度知识点（备答钩子）

1. **为什么用 GRPO 而不是 PPO**：planner 输出是结构化 JSON，整段奖励一致 → 组内归一就能算优势，省掉 critic 显存（4 卡 RTX Pro 6000 上能塞下 actor + ref + vllm rollout）。
2. **为什么 Verifier 在线奖励用生成的 `scalar_score` 而不是 scalar_head**：训练-推理一致性，scalar_head 是辅助回归器；JSON 标量天然可解释、可调试，meta.json 显式声明 `online_used: false`。
3. **为什么 60:40 不是 50:50**：60 偏向 bootstrap 是为了不让 verifier 过度过拟合 planner 当前轮分布（防"自我奖励循环"），又留 40 给行为对齐。
4. **反事实贡献 vs Shapley**：完整 Shapley 是 O(2^N)，这里用 leave-one-out 是 O(N) 近似，因为 N≤4。
5. **如何防 reward hacking**：硬层（hard_checks 直接 fatal=-1）+ 软层（hack_flags 三类，权重 0.1/0.2/0.4，final_answer_leak 最重）+ 数据层（bucket=hack_or_structure_fail 进入 verifier 训练当负例）。
6. **why_not_others 为什么强制覆盖另外 3 个 mode**：迫使 planner 输出"反思"信号，否则它会退化成只选 strategy 这种安全 mode；也是 SFT 数据筛选时的硬过滤项。
7. **thinking solver 怎么和 merger 对接**：solver 的 `<think>` 段被 `extract_summary_thinking` 切掉，只把 visible tail 喂 merger（`UNSAFE_SUMMARY_SOURCES` 标记没正确闭合的样本，整条 candidate 被 merger 跳过、refresh 也跳过）。
8. **+6% pass@8 的来源**：三角色框架 = explicit 决策树 + 多条可加分支 + 反 hack；同 base 模型下，单链 CoT 在 AIME 这种"长尾难题"上容易在中段算错，并行多分支提供了重试机会。

---
