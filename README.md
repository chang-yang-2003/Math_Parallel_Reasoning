# 面向复杂数学推理的贡献导向并行分支推理研究 | 科研项目

**2026.01 — 2026.04**

**项目描述：** 围绕大模型复杂数学推理中"单链易偏移、多分支难评"的矛盾，提出 Planner–Solver–Merger 三角色并行推理框架，使模型**根据问题特性自主选择推理结构与并行宽度**，完成从数据蒸馏、SFT 到多轮自进化 RL 的完整研究流程。

- 设计**四模式并行推理范式**：Planner 根据问题特性，在 serial（单链）/ strategy（多策略）/ decompose（子问题分解）/ verify（主解+校验）四种推理结构间动态选择并自适应分配分支宽度，后续由 Solver 与 Merger 完成并行求解与汇总作答。
- 基于 **Qwen3-30B** 进行大规模数学题 rollout 蒸馏，设计四模式差异化 prompt 与多维过滤 rubric，联合反 reward hacking 机制从 5.7 万题中筛得 1.2 万条高质量 Planner SFT 语料，在 Qwen3-4B 上以 LoRA 完成冷启动训练。
- 实现 Planner 与 Verifier 的 **5 轮自进化训练**：Planner 用 **VeRL-GRPO** 优化，Verifier 提供 9 维结构化评分作为在线奖励；每轮通过反事实方式量化各分支贡献，据此筛出高价值样本回流并按 **60:40** 混合刷新 Verifier，形成行为分布对齐的正反馈闭环。
- 基于 **4×RTX Pro 6000** 完成 Planner / Solver / Merger / Verifier 四模块 vLLM 服务编排与训练–评测–刷新三阶段调度，搭建 **AIME 评测 Pipeline**，验证三角色架构相较单链 CoT 基线的综合收益 **+6% pass@8**。
