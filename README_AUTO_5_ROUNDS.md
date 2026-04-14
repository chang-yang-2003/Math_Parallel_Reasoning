# AUTO 5 ROUNDS

## 项目目标

本工程在 [project](/Users/wzy/Desktop/PR_SFT_F-main/project) 下实现一个 5 轮全自动 verifier-planner 训练系统：

1. Round 0：先训练初始 verifier
2. Round 1~5：每轮执行
   - 冻结 verifier
   - 用 VeRL-GRPO 训练 planner
   - 用当前 planner rollout refresh 样本
   - 用冻结 solver / merger 执行
   - 自动生成 refresh verifier 数据和 pairwise 数据
   - 继续训练 verifier
   - 保存该轮 planner / verifier 权重

默认基座模型：

`/root/autodl-tmp/models/qwen3-4b-instruct`

推荐先安装最小依赖补充项：

```bash
pip install pyarrow sympy antlr4-python3-runtime
```

## 目录结构

- `project/data_tools/`: 数据标准化、planner RL parquet、refresh merge
- `project/verifier/`: schema、SFT 数据构建、训练、推理、评估、vLLM 服务
- `project/planner/`: planner schema、prompt、planner vLLM 服务
- `project/executors/`: solver / merger prompt、批量执行、vLLM 服务
- `project/reward/`: hard checks、reward 聚合、VeRL reward、branch auto metrics
- `project/rollout/`: planner rollout、refresh 输入拆分、refresh 分桶
- `project/rl/`: VeRL 配置生成、GRPO 运行 / 恢复脚本
- `project/pipeline/`: Round 0、单轮、五轮调度、artifact 保存
- `outputs/round_{i}/`: 每轮权重、日志、指标

## 数据格式

### Verifier bootstrap

标准化输出：

`data/processed/verifier_bootstrap.jsonl`

关键字段：

- `problem_id`
- `source_type`
- `candidate_id`
- `candidate_type`
- `original_problem`
- `candidate_plan`
- `fatal`
- `dim_scores`
- `hack_flags`
- `scalar_target`

说明：

- 如果输入本来就是 verifier bootstrap 数据，直接规范化
- 如果输入只有 `original_problem + generated_graph`，系统会自动生成 `gold / alt_good / mode_flip / width_bad / duplicate_branch / merge_bad` 六类 bootstrap 候选

### Planner 问题

标准化输出：

`data/processed/planner_problems.jsonl`

关键字段：

- `problem_id`
- `original_problem`
- `budget`
- 可选 `hidden_rubric`
- 可选答案字段：`ground_truth / expected_answer / answer / final_answer / solution / target_answer`

### Planner RL parquet

输出：

`data/processed/planner_rl.parquet`

关键字段：

- `prompt`
- `messages`
- `ground_truth`
- `extra_info`
- `data_source`

其中 `extra_info` 会保留：

- `problem_id`
- `original_problem`
- `budget`
- 可选 `hidden_rubric`
- 可选 `answer_key`

## Round 0

执行：

```bash
python3 -m project.pipeline.round0_train_verifier \
  --model_path /root/autodl-tmp/models/qwen3-4b-instruct
```

产物：

- `data/processed/verifier_bootstrap.jsonl`
- `data/processed/verifier_train.parquet`
- `data/processed/verifier_val.parquet`
- `verifier/checkpoints/round0_verifier`
- `verifier/eval/round0_metrics.json`

## 自动跑 5 轮

如果你已经有 planner SFT adapter：

```bash
python3 -m project.pipeline.run_five_rounds \
  --base_model_path /root/autodl-tmp/models/qwen3-4b-instruct \
  --planner_init_checkpoint checkpoints/qwen3_4b_graph_planner_lora
```

如果 verifier 已存在，直接传入：

```bash
python3 -m project.pipeline.run_five_rounds \
  --base_model_path /root/autodl-tmp/models/qwen3-4b-instruct \
  --planner_init_checkpoint checkpoints/qwen3_4b_graph_planner_lora \
  --verifier_init_checkpoint verifier/checkpoints/round0_verifier \
  --verifier_train_jsonl data/processed/verifier_bootstrap.jsonl
```

最终汇总：

- `outputs/five_round_summary.json`
- `outputs/round_1/` ... `outputs/round_5/`

## Verifier 训练

入口：

`python3 -m project.verifier.train_verifier_sft`

训练目标包含：

1. 生成式 SFT：输出严格 verifier JSON
2. scalar regression regularizer
3. pairwise ranking regularizer

注意：

- 训练输入默认**不包含 hidden_rubric**
- 这样和 online infer / refresh infer 分布一致
- 在线 reward 使用 verifier 生成 JSON 中的 `scalar_score`
- `verifier_scalar_head.pt` 仅用于训练时的 regression / ranking regularizer，不会被 vLLM 在线服务读取

分布式训练命令：

```bash
CUDA_VISIBLE_DEVICES=0,1 \
python3 -m torch.distributed.run --nproc_per_node=2 --module project.verifier.train_verifier_sft \
  --model_path /root/autodl-tmp/models/qwen3-4b-instruct \
  --train_file data/processed/verifier_train.parquet \
  --val_file data/processed/verifier_val.parquet \
  --output_dir verifier/checkpoints/round0_verifier
```

## Planner RL

入口：

- `bash project/rl/run_planner_grpo_round.sh`
- `bash project/rl/resume_planner_grpo_round.sh`

默认：

- VeRL + GRPO
- group size = 8
- train samples = 1000
- reward = verifier + hard checks
- rollout backend = vLLM

说明：

- RL shell 中已经注入 `PYTHONPATH=$(pwd)`
- reward 回调文件是 `project/reward/planner_reward.py`
- 如果 VeRL 本地版本的 Hydra key 不同，请按脚本内注释改 key 名

## Refresh 自动生成

单轮 refresh 主链：

1. `python3 -m project.rollout.rollout_planner_candidates_vllm`
2. `python3 -m project.rollout.build_refresh_inputs`
3. `python3 -m project.executors.run_solver_batch`
4. `python3 -m project.executors.run_merger_batch`
5. `python3 -m project.verifier.infer_verifier`
6. `python3 -m project.rollout.collect_refresh_buckets`
7. `python3 -m project.data_tools.merge_refresh_data`

refresh utility：

`U = clip(0.60 * final_correct + 0.15 * branch_contribution + 0.10 * nonredundancy + 0.10 * width_efficiency + 0.05 * branch_quality - P_hack, 0, 1)`

其中：

- `final_correct` 使用 boxed answer + sympy symbolic compare + numeric fallback + string fallback
- `branch_contribution` 使用 leave-one-branch-out
- `branch_quality_auto` 和 `merge_quality_auto` 使用真实 execution outputs，而不是只看 planner 文本

建议服务器环境额外安装：

```bash
pip install pyarrow sympy antlr4-python3-runtime
```

这样 boxed / LaTeX 数学答案比较会更稳。

## 2 张 4090 与服务编排

默认训练卡：

`CUDA_VISIBLE_DEVICES=0,1`

默认刷新阶段服务编排：

- verifier 服务：默认放到 `device 2,3`，适配“半张卡场景”的保守参数
- planner 服务：单独占用 `0,1`
- solver 服务：planner 结束后复用 `0,1`
- merger 服务：solver 结束后复用 `0,1`

也就是说：

- RL 阶段：`0,1` 跑 planner RL，`2,3` 跑 verifier 服务
- refresh 阶段：planner / solver / merger **串行** 复用 `0,1`
- 不再同时把 planner / solver / merger / verifier 全都堆到 `0,1`

verifier 默认 vLLM 参数：

- `CUDA_VISIBLE_DEVICES=2,3`
- `TENSOR_PARALLEL_SIZE=2`
- `MAX_MODEL_LEN=1024`
- `GPU_MEMORY_UTILIZATION=0.35`
- `MAX_NUM_SEQS=8`
- `MAX_NUM_BATCHED_TOKENS=2048`
- `DTYPE=bfloat16`

planner / solver / merger 默认 vLLM 参数：

- `CUDA_VISIBLE_DEVICES=0,1`
- `TENSOR_PARALLEL_SIZE=2`
- `MAX_MODEL_LEN=4096`
- `GPU_MEMORY_UTILIZATION=0.85`
- `MAX_NUM_SEQS=32`
- `MAX_NUM_BATCHED_TOKENS=8192`
- `DTYPE=bfloat16`

默认端口：

- planner: `8100`
- verifier: `8101`
- solver: `8102`
- merger: `8103`

## 最短命令链

```bash
python3 -m project.data_tools.normalize_verifier_data --input_roots data,verifier/data --output_file data/processed/verifier_bootstrap.jsonl
python3 -m project.data_tools.normalize_planner_data --output_file data/processed/planner_problems.jsonl
python3 -m project.data_tools.build_planner_rl_parquet --input_file data/processed/planner_problems.jsonl --output_file data/processed/planner_rl.parquet
python3 -m project.pipeline.round0_train_verifier --model_path /root/autodl-tmp/models/qwen3-4b-instruct
python3 -m project.pipeline.run_five_rounds --base_model_path /root/autodl-tmp/models/qwen3-4b-instruct --planner_init_checkpoint checkpoints/qwen3_4b_graph_planner_lora
```

所有 shell 脚本都显式写成：

```bash
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-...}"
```

其中默认值是分角色区分的：

- verifier: `CUDA_VISIBLE_DEVICES=2,3`
- planner / solver / merger: `CUDA_VISIBLE_DEVICES=0,1`

## OOM 降参

按这个顺序降：

1. `MAX_PROMPT_LENGTH` 从 `2048` 降到 `1536` 或 `1024`
2. `MAX_RESPONSE_LENGTH` 从 `1024` 降到 `768` 或 `512`
3. `PPO_MICRO_BATCH_SIZE_PER_GPU=1`
4. `ROLLOUT_LOGPROB_MICRO_BATCH_SIZE_PER_GPU=1`
5. `GPU_MEMORY_UTILIZATION` 从 `0.72` 降到 `0.60`
6. planner refresh `num_candidates` 从 `4` 降到 `2`
7. planner RL `group size` 从 `8` 降到 `4`

如果 verifier 服务放在半空闲卡上仍 OOM：

- 把 `--verifier_service_max_model_len` 从 `1024` 降到 `768`
- 或改成 `--verifier_service_devices 3 --verifier_service_tp 1`

## 最短可运行命令链

```bash
python3 -m project.data_tools.normalize_verifier_data --input_roots data,verifier/data --output_file data/processed/verifier_bootstrap.jsonl
python3 -m project.data_tools.normalize_planner_data --output_file data/processed/planner_problems.jsonl
python3 -m project.data_tools.build_planner_rl_parquet --input_file data/processed/planner_problems.jsonl --output_file data/processed/planner_rl.parquet
python3 -m project.pipeline.round0_train_verifier --model_path /root/autodl-tmp/models/qwen3-4b-instruct
python3 -m project.pipeline.run_five_rounds --base_model_path /root/autodl-tmp/models/qwen3-4b-instruct --planner_init_checkpoint checkpoints/qwen3_4b_graph_planner_lora
```

## 单独启动服务

planner:

```bash
bash project/planner/serve_planner_vllm.sh
```

verifier:

```bash
bash project/verifier/serve_verifier_vllm.sh
```

solver:

```bash
bash project/executors/serve_solver_vllm.sh
```

merger:

```bash
bash project/executors/serve_merger_vllm.sh
```
