# Verifier-Planner Auto Pipeline

这个仓库当前有三类数据源：

- `data/`: planner SFT 数据
- `verifier/data/`: verifier bootstrap 训练数据
- `RL_data/train_filtered_level6.jsonl`: planner RL 题目和答案信息

自动 5 轮工程代码在 [project](/Users/wzy/Desktop/PR_SFT_F-main/project)。

## 依赖

至少补这几个：

```bash
pip install pyarrow sympy antlr4-python3-runtime
```

说明：

- `pyarrow` 用于 [build_verifier_sft_dataset.py](/Users/wzy/Desktop/PR_SFT_F-main/project/verifier/build_verifier_sft_dataset.py) 写 parquet
- 在线 reward 使用 verifier 生成式 JSON 里的 `scalar_score`
- `scalar_head` 目前只是训练辅助项，不参与 vLLM 在线推理

## Round 0 Verifier

Round 0 现在必须显式传入 verifier 原始输入路径，避免误扫整个 `data/`：

```bash
python3 -m project.pipeline.round0_train_verifier \
  --model_path /root/autodl-tmp/models/qwen3-4b-instruct \
  --verifier_input_roots verifier/data
```

## 单轮

先准备 planner RL 题目：

```bash
python3 -m project.data_tools.normalize_planner_data \
  --input_roots RL_data/train_filtered_level6.jsonl \
  --output_file data/processed/planner_problems.jsonl

python3 -m project.data_tools.build_planner_rl_parquet \
  --input_file data/processed/planner_problems.jsonl \
  --output_file data/processed/planner_rl.parquet
```

然后跑单轮：

```bash
python3 -m project.pipeline.run_one_round \
  --round_id 1 \
  --base_model_path /root/autodl-tmp/models/qwen3-4b-instruct \
  --planner_checkpoint checkpoints/qwen3_4b_graph_planner_lora \
  --verifier_checkpoint verifier/checkpoints/round0_verifier \
  --planner_rl_file data/processed/planner_rl.parquet \
  --planner_problems_file data/processed/planner_problems.jsonl \
  --verifier_train_jsonl data/processed/verifier_bootstrap.jsonl
```

## 五轮

```bash
python3 -m project.pipeline.run_five_rounds \
  --base_model_path /root/autodl-tmp/models/qwen3-4b-instruct \
  --planner_init_checkpoint checkpoints/qwen3_4b_graph_planner_lora \
  --verifier_input_roots verifier/data \
  --planner_input_roots RL_data/train_filtered_level6.jsonl
```

## 单独启动服务

第一次上服务器，建议先单独启动 verifier 服务，先验证 2,3 半张卡参数能稳定起来，再跑完整 pipeline。

verifier:

```bash
CUDA_VISIBLE_DEVICES=2,3 \
TENSOR_PARALLEL_SIZE=2 \
MAX_MODEL_LEN=1024 \
GPU_MEMORY_UTILIZATION=0.35 \
MAX_NUM_SEQS=8 \
MAX_NUM_BATCHED_TOKENS=2048 \
DTYPE=bfloat16 \
bash project/verifier/serve_verifier_vllm.sh
```

planner:

```bash
CUDA_VISIBLE_DEVICES=0,1 bash project/planner/serve_planner_vllm.sh
```

solver:

```bash
CUDA_VISIBLE_DEVICES=0,1 bash project/executors/serve_solver_vllm.sh
```

merger:

```bash
CUDA_VISIBLE_DEVICES=0,1 bash project/executors/serve_merger_vllm.sh
```

## 最短命令链

```bash
python3 -m project.data_tools.normalize_verifier_data --input_roots verifier/data --output_file data/processed/verifier_bootstrap.jsonl
python3 -m project.data_tools.normalize_planner_data --input_roots RL_data/train_filtered_level6.jsonl --output_file data/processed/planner_problems.jsonl
python3 -m project.data_tools.build_planner_rl_parquet --input_file data/processed/planner_problems.jsonl --output_file data/processed/planner_rl.parquet
python3 -m project.pipeline.round0_train_verifier --model_path /root/autodl-tmp/models/qwen3-4b-instruct --verifier_input_roots verifier/data
python3 -m project.pipeline.run_five_rounds --base_model_path /root/autodl-tmp/models/qwen3-4b-instruct --planner_init_checkpoint checkpoints/qwen3_4b_graph_planner_lora --verifier_input_roots verifier/data --planner_input_roots RL_data/train_filtered_level6.jsonl
```
