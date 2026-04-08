# 新 Pod 启动后给 Claude Code 的 Prompt

> 把以下内容完整粘贴给新 Pod 上的 Claude Code

---

我刚从一个 RunPod 裸装 Pod 迁移到基于 verl 官方镜像的新环境。项目在 `/workspace/PR_SFT_F/`。

## 背景

- 旧 Pod 用裸 PyTorch 镜像 + 手动 pip install 把 verl SFT 训练跑通了,但环境不可复现
- 现在这个新 Pod 基于 verl 官方镜像 `verlai/verl:base-verl0.5-cu126-cudnn9.8-torch2.7.1-fa2.7.4`
- 迁移的完整背景和风险点记录在两个文件里:
  - `/workspace/ENV_SNAPSHOT.md` — 旧环境的精确快照 (verl 版本、依赖版本、项目结构、写死的路径等)
  - `/workspace/PR_SFT_F/MIGRATION_NOTES.md` — 迁移注意事项和验证清单

## 你的任务

1. **先读上面两个文件**,了解迁移背景

2. **检查当前环境状态**:
   - verl 是否已安装?如果没有,按 MIGRATION_NOTES.md 中的方式安装 fork 版本
   - `requirements.txt` 中的额外依赖是否已装?
   - GPU 是否可见?(`nvidia-smi`)
   - HF token 是否已配置?

3. **按 MIGRATION_NOTES.md 中的验证清单逐步执行**:
   - 验证 verl import
   - 验证 tokenizer 加载 (可能需要先 `hf auth login`)
   - 转换数据 → 检查数据 → smoke test 1 step → 确认 loss 正常输出

4. **识别并修复因环境切换导致的问题**:
   - 旧环境 transformers 5.5.0,新环境约 4.51 — 项目代码已做了向下兼容,但请验证
   - 旧环境 PyTorch 2.4,新环境 2.7 — 检查 FSDP 相关 warning
   - 旧环境 Python 3.11,新环境 3.10 — 应该无影响,但请验证

5. **跑通后,更新文档**:
   - 更新 `requirements.txt` (如果发现还缺什么包)
   - 更新 `README_sft_graph_planner.md` 中的环境复现章节,把"实际验证过能跑"这个状态固化下来
   - 如果发现 MIGRATION_NOTES.md 中预测的风险实际不存在,标记为已验证

## 重要约束

- 不要改训练超参 (lr、batch size 等),只修环境问题
- 如果遇到不确定的问题,先问我,不要瞎猜
- 所有修改都说明原因

## 项目简介

这是一个 verl SFT pipeline,训练 Qwen3-4B 做 math graph planner (不是 solver)。模型学习输出 JSON 格式的推理图,在 serial/strategy/decompose/verify 四种模式中选择最优的,同时考虑 budget (mid/high) 约束。训练用 FSDP + LoRA,单卡 4090。
