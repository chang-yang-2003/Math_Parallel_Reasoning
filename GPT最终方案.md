我把这四份方案和 NPR 原文重新对齐了一遍，结论很明确：最该押的不是某一个单独方案，而是一个收敛后的主线——**“Parallelism is a decision, not a default”**。也就是，不再把并行推理当成统一格式去强推，而是让模型在预算约束下，学会在 **serial / strategy-parallel / decompose-parallel / verify-parallel** 之间做选择，并且只给真正有贡献的 branch 分配 credit。这个方向同时吸收了你现有数据的教训、NPR 本身暴露出的缺口，以及最近文献里最有价值但还没被统一起来的几条线。

先说一个很重要的判断标准：这些 AI 方案里，方向感最对的是“adaptive + branch credit + cross-domain”，但都各自有明显过冲。路线图 PDF 和 “Best Improvement Directions” 这两份文档抓住了最大的缺口：NPR 的固定并行模板、粗粒度 reward、单一域评测，确实都值得打；但如果真的同时做 Tree-PAPO、动态拓扑、4 个领域、多个模型家族和多尺度，6 周两个人大概率做不完，或者做成了一个 scope 很大但每个点都不够深的 paper。

GPT 方案一里最有价值的部分，不是 “SQL 当主战场”，而是它的 **Compile–Credit–Select** 思想：先把任务编译成候选并行图，再做 branch-level credit，最后在预算内选择值得扩展的 branch。这个思路非常强，**尤其是“反事实 branch utility”这件事，是真正能把 NPR 从 final-outcome reward 推进到 branch-aware reward 的关键**。不过，把主论文直接切到 Text-to-SQL，有两个问题：第一，它会把论文重心从 “改进 NPR / 改进 parallel reasoning” 挪到一个已经很拥挤的 Text-to-SQL 赛道；第二，这个赛道最近本身已经有 CHASE-SQL、Graph-Reward-SQL、PaVeRL-SQL、TRUST-SQL 等一串强方法，容易把你的 novelty 吃掉。也就是说，**Compile–Credit–Select 要留，SQL-first 不建议做成主线**。 ([arXiv](https://arxiv.org/abs/2410.01943 "https://arxiv.org/abs/2410.01943"))

Gemini 方案里最值得保留的是两件事：第一，它很清楚地抓住了 **mode collapse / branch homogeneity** 这个问题；第二，它强调了“动态分支”而不是固定 K 路。这两个判断是对的。但它把第一波主战场放在 multi-hop QA / fact-checking，并且把动态拓扑 mask、内部 uncertainty probe、跨文档证据整合作为主工程面，这对 2 人团队和 6 周周期太重了。你可以拿走它的 **set-matching / diversity regularization**，但不该把它的“复杂 NLP 域 + 动态 mask 工程”一起带走。 ([arXiv](https://arxiv.org/abs/2510.05132 "https://arxiv.org/abs/2510.05132"))

真正决定最终方案的，不是这些二手 roadmap，而是 NPR 原文自己。NPR 的 qualitative analysis 明确说了，并行至少有两种：**并行探索不同解法**，以及 **并行分解子问题**；而且最后一轮并行常常充当 verifier block。与此同时，NPR 在 trigger analysis 里又把 100% parallel rate 作为核心结果。这个组合说明一件事：**现有方法更像是在学“默认并行”，而不是学“什么时候该串行，什么时候该多策略并行，什么时候该分解，什么时候该验证”**。你现在那 50k 数学数据里只有 1k 被标成 “适合拆子问题”，并不说明并行价值只有 2%；它更可能只说明：**“decompose” 只是并行的一小部分。**

所以，我给出的最终 research idea 是：

## 最终建议的主线

**NPR-Select: Budget-Aware Operator Selection and Counterfactual Branch Credit for Native Parallel Reasoning**

一句话版本：  
**把并行从固定格式，改成预算约束下的算子选择问题。**

更具体地说，模型不再只回答 `should_branch = true/false`，而是预测：

- `mode ∈ {serial, strategy, decompose, verify}`
    
- `width ∈ {1,2,3,4}`
    
- `budget_bucket ∈ {low, mid, high}`
    

然后对所选图中的每个 branch，用 **counterfactual utility** 做 credit assignment，而不是只看 final answer 对不对。

这个方向比原始 NPR 更强的地方在于：

1. 它直接修复你现有数据 schema 的根问题。
    
2. 它把 NPR 的 qualitative findings 变成显式训练目标。
    
3. 它兼容 4B–8B 和 30B+，因为收益主要来自“选择性”，不是来自盲目加宽。
    
4. 它不要求你改 attention kernel 或重写底层模型，只需要算法、数据和 reward 设计。
    
5. 它天然支持跨域，因为 “serial / strategy / decompose / verify” 这套算子比 “能不能拆子问题” 更一般。
    

## 为什么这是当前文献里最值得打的位置

APR 已经做了 adaptive parallel reasoning，但主要还是 Countdown 这类 toy 任务；ThreadWeaver 把 adaptive threading 带到了真实数学 benchmark，并通过 parallelization-aware RL 建立了 accuracy–latency 的 Pareto，但它没有把“并行算子类型选择”单独拿出来建模。([arXiv](https://arxiv.org/abs/2504.15466 "https://arxiv.org/abs/2504.15466"))

SSFT 说明，如果你直接拿多条 reasoning trace 做普通 SFT，模型会把多样模式压塌成一个平均模式；ParallelSearch 又说明，query-level 的 “是否适合并行化” 和 “怎么平行拆” 是可以通过 RL 学出来的。但它们分别只解决了 diversity 和 search decomposition，两者都还没有变成一个统一的、跨域的 operator selection 框架。([arXiv](https://arxiv.org/abs/2510.05132 "https://arxiv.org/abs/2510.05132"))

TreeRPO、TreePO、SPO、VAPO 都在告诉我们同一件事：**flat 的 trajectory-level reward 不够，credit assignment 必须更局部、更结构化**。但这些工作大多是通用 RL 训练框架，不是专门为“选择哪种并行算子、哪个 branch 真有用”设计的。([arXiv](https://arxiv.org/abs/2506.05183 "https://arxiv.org/abs/2506.05183"))

因此，这篇 paper 的新意不该是“再做一个 parallel reasoner”，而应当是：

**The first operator-aware, budget-aware native parallel reasoner that learns when to serialize, diversify, decompose, or verify, with counterfactual branch credit across verifier-rich domains.**

**首个同时具备操作符感知和预算感知的原生并行推理器，能够学习何时进行串行化、多样化、分解或验证，并在验证丰富的领域中实现反事实分支信用。**

## 这条线如何吸收四个方案的精华

我的合成版其实是：

- 从路线图 / Best Improvement 里拿走：  
    **adaptive branching、branch-level reward、cross-domain**。
    
- 从 GPT 方案一里拿走：  
    **Compile–Credit–Select** 和 **counterfactual branch utility**。
    
- 从 Gemini 方案里拿走：  
    **set-matched diversity regularization** 和 **动态 width**。
    
- 从我刚才的分析里保留：  
    **不要再做 binary decompose/not-decompose；要做 operator-aware selective parallelism。**
    

## 数据怎么改：你现有的 50k 数学数据不要丢

你现在这批数据不是“没用”，而是 **label space 错了**。  
最该做的不是重采 50k，而是把这 50k 从二分类重做成多模式候选图数据。

你的两个样例就很说明问题：

- 那个不等式题，不应该只是 `should_branch = true`。它很可能同时存在 `decompose` 和 `strategy` 两种有效图，只是在不同 budget 下 utility 不同。
    
- 那个 Taylor 积分题，不应该只是 `should_branch = false`。在 low budget 下它是 `serial`；但在 mid budget 下，它完全可以是 `verify`：一条分支做级数积分，另一条分支专门做 remainder bound 和最小 n 的校验。
    
也就是说，你的新 schema 应该长这样：

```json
{
  "problem": "...",
  "budget_bucket": "mid",
  "oracle_mode": "verify",
  "oracle_width": 2,
  "candidate_graphs": [
    {"mode": "serial", "width": 1, "utility": 0.51},
    {"mode": "strategy", "width": 2, "utility": 0.47},
    {"mode": "decompose", "width": 2, "utility": 0.18},
    {"mode": "verify", "width": 2, "utility": 0.64}
  ],
  "branch_utilities": [...]
}
```

### 四种 mode 的定义

`serial`：一条完整推理链，适合简单题、强顺序依赖题。  
`strategy`：并行探索不同方法，不拆背景，只拆“解法视角”。  
`decompose`：拆成独立子问题，各 branch 自洽可单独求解。  
`verify`：一条或两条主解 branch，加一条或多条独立校验/反证/边界检查 branch。

我建议第一版先只做这四种。  
`retrieve-parallel` 可以作为后续扩展，不建议第一波上。

## 数据构造的核心：不是人工标签，而是 utility distillation

这是整篇 paper 的方法核。

### 第一步：对每个样本生成多种 candidate graph

对同一个问题，生成 4 类候选图：

- serial graph
    
- strategy graph
    
- decompose graph
    
- verify graph
    
数学里，`strategy` 可以是不同证明/求解套路；`verify` 可以是代入检查、极值边界、维度/符号检查、独立定理验证。  
代码里，`strategy` 可以是不同算法族；`decompose` 可以是 spec/edge cases/implementation modules；`verify` 可以是 solution + unit tests + complexity audit。  
逻辑里，`strategy` 可以是正推 / 反证 / 表格法；`decompose` 可以按 clue groups 切；`verify` 可以是 candidate assignment + consistency check。

### 第二步：在同一 budget 下 rollout 候选图，算 graph utility

定义图级 utility：

$$
U(G)=R_{\text{global}}+\alpha R_{\text{local}}+\beta D(G)-\lambda C_{\text{token}}-\mu C_{\text{latency}}-\rho Red(G)  
$$

其中：

- (R_{\text{global}})：最终答案是否正确，或 execution / verifier 分数。
    
- (R_{\text{local}})：branch 的局部可验证质量。
    
- (D(G))：branch 多样性收益。
    
- (C_{\text{token}}, C_{\text{latency}})：开销。
    
- (Red(G))：冗余惩罚。
    

这里的冗余惩罚是必要的。DeepPrune 的分析显示，并行 trace 里大量路径是重复答案的冗余计算，因此如果你不显式惩罚 redundancy，模型很容易学成“多条差不多的 branch”。([arXiv](https://arxiv.org/abs/2510.08483 "https://arxiv.org/abs/2510.08483"))

### 第三步：做 branch-level 反事实 credit

对 branch (b)，定义：

[  
u_b=\alpha r^{local}_b+\beta\big(U(G)-U(G\setminus b)\big)+\gamma R_{\text{global}}-\lambda c_b-\rho red_b  
]

这里最关键的是 (U(G)-U(G\setminus b))：  
去掉这个 branch，只重跑 merge 或轻量 re-aggregation，看整体 utility 掉多少。  
这比只看 final answer 更接近“这个 branch 到底有没有贡献”。

这个设计，就是 GPT 方案一里最值钱的那部分，但我建议把它从 SQL 专用，推广成整个 paper 的统一 reward 语言。

## 训练算法怎么做，才适合你们两个人

我不建议直接 all-in 一个重型 on-policy RL。更稳的路径是三阶段，但比 NPR 更轻：

### Stage A：Operator Graph SFT

输入问题，输出：

- mode
    
- width
    
- budget tag
    
- branch sketches
    
- merge sketch
    

这里 branch 是**无序集合**，不能用普通 token-wise teacher forcing 硬对齐。要借 SSFT 的思路，对 branch sketches 做 set matching 或 Hungarian matching，防止多分支塌缩成一个模式。([arXiv](https://arxiv.org/abs/2510.05132 "https://arxiv.org/abs/2510.05132"))

### Stage B：Graph Preference Learning

用 utility gap 明显的 graph pair 做 DPO / ORPO / preference training。  
这一步学的是：在同一 budget 下，为什么 `verify` 比 `serial` 更值，或者为什么某个 `strategy` 图比 `decompose` 图更值。

### Stage C：Branch-Aware PAPO（可选增强，不是成败前提）

如果你后面算力够，再在 NPR 的 PAPO 框架上加 branch utility。  
但不要做 full Tree-PAPO 重工程版；只做一个 **sibling-normalized branch advantage** 就够了：  
对同一 graph 内 sibling branches 做 utility normalization，然后把对应 token/segment 的 advantage 绑到该 branch 上。  
这本质上吸收了 TreeRPO / SPO / VAPO 的思想，但不会把工程面做炸。([arXiv](https://arxiv.org/abs/2506.05183 "https://arxiv.org/abs/2506.05183"))

## 领域选择：主训练域用 math + logic + code，QA/SQL 作为扩展而不是主战场

这是我和几份方案最大的分歧点。

### 为什么不是 QA / fact-checking first

ParallelSearch 证明了 search-style QA 上的 parallel decomposition 是有效的，HotpotQA 和 MuSiQue 也分别提供了 113k 带 supporting facts 的多跳 QA 和 25k 的 2–4 hop 问题。可问题是：**它们的 verifier 远不如 math / logic / code 干净**，工程面也更重。对两个人和 6 周周期，这不该是主线，只能是 transfer / appendix。([arXiv](https://arxiv.org/abs/2508.09303 "https://arxiv.org/abs/2508.09303"))

### 为什么不是 SQL first

SQL 很干净、很值钱、也很 EMNLP，这一点 GPT 方案一判断没错。但如果你把 SQL 做成主论文，reviewer 会自然把你放进 Text-to-SQL 赛道里，对比的就是 CHASE-SQL、Graph-Reward-SQL、PaVeRL-SQL、TRUST-SQL 这类 domain-specific 强基线。这样你的“改进 NPR”主叙事会被冲淡。更合理的方式是：**把 SQL 当 backup path 或 appendix domain，不当主战场**。 ([arXiv](https://arxiv.org/abs/2410.01943 "https://arxiv.org/abs/2410.01943"))

### 为什么是 math + logic + code

因为这三类都属于 **verifier-rich** 领域，而且能共用同一套 operator schema。

- **Math**：你已经有 50k pool；Big-Math 是专门为 RL 准备的大规模高质量数学数据；OpenThoughts / OpenR1 这类资源还能提供多条 reasoning traces 作为 strategy seed。([arXiv](https://arxiv.org/abs/2502.17387 "https://arxiv.org/abs/2502.17387"))
    
- **Logic**：SynLogic 提供 35 类可程序化生成、可规则验证的逻辑任务，非常适合作为并行算子学习的数据放大器。ReSyn 进一步说明“生成 reasoning environments + verifiers”这条路是能打通的。([arXiv](https://arxiv.org/abs/2505.19641 "https://arxiv.org/abs/2505.19641"))
    
- **Code**：CodeContests+ 和 TACO 这类训练数据带 executable tests，LiveCodeBench 又是 contamination-aware 的强评测。代码任务天然适合 strategy / verify 两类并行。([arXiv](https://arxiv.org/abs/2506.05817 "https://arxiv.org/abs/2506.05817"))
    

这三域组合的一个额外优点是：对 4B–8B 模型也成立。SynLogic 在 7B/32B 上都有效；ThreadWeaver 和 NPR 也都表明 4B–8B 量级足以学到并行推理；PaCoRe 和 ThreadWeaver又说明 8B 附近已经是很有竞争力的区间。([arXiv](https://arxiv.org/abs/2505.19641 "https://arxiv.org/abs/2505.19641"))

## 详细实验计划

### 一、研究问题

**RQ1**：把并行建模成 `{serial, strategy, decompose, verify}` 的算子选择，是否优于 binary should_branch？  
**RQ2**：counterfactual branch credit 是否比 final-only reward 更有效？  
**RQ3**：在 fixed token / fixed latency budget 下，selective parallelism 是否优于 always-parallel NPR 和 always-serial baseline？  
**RQ4**：math 上学到的 operator selection，能否迁移到 logic / code，甚至轻度迁移到 multi-hop QA？  
**RQ5**：4B–8B 是否已经够用；30B+ 是否只是 scale-up 加分，而不是成立条件？

### 二、数据集与划分

**Tier-1 主实验域：**

1. **Math**  
    训练：你现有 50k math pool + Big-Math + OpenThoughts/OpenR1 数学子集。  
    评测：AIME24 / AIME25 / HMMT25 / MATH500 / MathArena。MathArena 很重要，因为它是 uncontaminated、动态更新的数学评测。([arXiv](https://arxiv.org/abs/2502.17387 "https://arxiv.org/abs/2502.17387"))
    
2. **Logic**  
    训练：SynLogic。  
    评测：ZebraLogic + SynLogic held-out task families。([arXiv](https://arxiv.org/abs/2505.19641 "https://arxiv.org/abs/2505.19641"))
    
3. **Code**  
    训练：CodeContests+ 或 TACO。  
    评测：LiveCodeBench。([arXiv](https://arxiv.org/abs/2506.05817 "https://arxiv.org/abs/2506.05817"))
    

**Tier-2 扩展域：**

4. **Multi-hop QA transfer**  
    不一定训练，至少做 transfer eval：HotpotQA distractor / MuSiQue。([ACL Anthology](https://aclanthology.org/D18-1259/ "https://aclanthology.org/D18-1259/"))
    

### 三、先做一个很关键的 pilot：重标你现有 math 数据

第一个星期不要急着训模型，先做一个 300–500 题的小型重标实验。

做法：

- 从你现有 50k 数学池里抽 300–500 题。
    
- 两个人手工审 100–150 题重叠样本，建立 mode taxonomy 和标注准则。
    
- 对每题标：
    
    - low budget 最优 mode
        
    - mid budget 最优 mode
        
    - 是否存在 verify utility
        
    - 是否存在 strategy utility
        
    - decompose 是否真的必要
        
- 同时跑自动 utility labeling。
    

这个 pilot 的目标不是造训练集，而是先回答一个决定性问题：

**“原来那 1k/50k 的结果，到底是在说 ‘并行没用’，还是在说 ‘decompose 这个标签太窄’？”**

如果 pilot 发现 `strategy + verify` 的覆盖面远大于 `decompose`，你的整篇 paper 就立住了。

### 四、训练数据生成流程

对每个训练样本 (x)：

1. 生成四类 candidate graphs。
    
2. 在 low / mid / high 三种 budget 下 rollout。
    
3. 用 verifier 计算 (U(G))。
    
4. 选出 oracle mode/width。
    
5. 对选中 graph 里的 branch 做 leave-one-branch-out 的 counterfactual utility。
    
6. 保留 utility gap 明显的 pair 用于 preference training；模糊样本作为 soft targets 或直接丢弃。
    

这里建议只保留两类数据：

- **high-confidence graph labels**
    
- **high-confidence branch-credit labels**
    

不要贪全量。你们是两个人，不是要做最大数据集，而是要做最高信号密度的数据集。

### 五、模型与训练配置

**主模型：**

- Qwen3-4B-Instruct
    
- Qwen3-8B-Instruct
    

**可选加分：**

- 一个 30B+ LoRA/QLoRA scale-up 行。
    

**训练顺序：**

1. Graph SFT
    
2. Router preference learning
    
3. 轻量 branch-aware RL（如果时间够）
    

**工程原则：**

- 不碰底层 attention kernel。
    
- 不追求全新的 engine。
    
- 能复用 NPR engine 就复用；拿不到就用 batched multi-call 先把 selective routing 和 branch credit 做通。
    
- 把 paper 的 novelty 压在 **label space + utility distillation + branch credit**，而不是压在 engine 上。
    

### 六、主 baselines

你至少要有这几组：

1. **Serial baseline**  
    普通 sequential reasoning / SR。
    
2. **Original NPR-style always-parallel**  
    不做 routing，默认并行。
    
3. **Binary router baseline**  
    用你现在的 `should_branch` 标法训练一个 yes/no router。
    
4. **Mode router without counterfactual credit**  
    证明仅仅有 mode taxonomy 还不够。
    
5. **Mode router + counterfactual branch credit**  
    你的主方法。
    
6. **Mode router + branch credit + set-matching**  
    完整方法。
    

如果时间有余，再补一个 heuristic confidence router，模拟 APR/ThreadWeaver 式“先估不确定度再决定是否并行”的弱基线。([arXiv](https://arxiv.org/abs/2504.15466 "https://arxiv.org/abs/2504.15466"))

### 七、主指标，不要只报 accuracy

这是这类论文最容易写弱的地方。

必须报：

1. **标准正确率**  
    math 用 avg@1 / avg@8 / best@k；code 用 pass@1；QA 用 EM/F1。
    
2. **Accuracy under fixed token budget**  
    这是 selective parallelism 的核心指标。
    
3. **Accuracy under fixed latency budget**  
    如果 native parallel engine可用，这是很强的图。
    
4. **Route accuracy vs oracle utility**  
    看模型有没有学会选 mode。
    
5. **Dead-branch rate**  
    去掉某个 branch 后结果基本不变的比例。应该显著下降。
    
6. **Oracle gap closed**  
    [  
    \frac{U(\text{pred})-U(\text{serial})}{U(\text{oracle})-U(\text{serial})}  
    ]  
    这是非常好的 router 质量指标。
    
7. **Branch diversity**  
    pairwise semantic similarity / answer equivalence / role diversity。
    

### 八、必须有的 ablation

这部分不能省。

- `binary should_branch` vs `4-mode`
    
- `4-mode` vs `4-mode + budget`
    
- `4-mode + budget` vs `4-mode + budget + width`
    
- final-only reward vs +local reward vs +counterfactual reward
    
- naive multi-trace SFT vs set-matched SFT
    
- fixed width vs adaptive width
    
- math-only training vs math+logic vs math+logic+code
    

这组 ablation 一旦齐了，论文会非常完整。

## 六周执行排期

### Week 1

完成 300–500 题 math pilot 重标；确定 taxonomy；写出 candidate graph generator；在 1k 数学题上跑 first-pass utility labeling。

### Week 2

扩到 20k–40k math utility dataset；同步拉起 SynLogic 和 code 数据管线；先只做 Graph SFT。

### Week 3

4B 模型上训练 router + graph SFT；做 math dev 和 ZebraLogic dev；检查 format success、route accuracy、dead-branch rate。

### Week 4

加 preference training；做 `binary vs 4-mode` 主 ablation；如果效果稳定，再上 branch-aware RL。

### Week 5

8B 训练；补 code domain；画 budget–accuracy 曲线；做 domain mixture ablation。

### Week 6

补 MathArena / LiveCodeBench 主表；如果资源允许，加一个 30B+ LoRA 行；否则补 HotpotQA/MuSiQue transfer 和 error analysis。

## 风险与兜底

最大的三个风险是：

**1. Router collapse 成 always-serial。**  
解决：先在 high-utility-gap 样本上训练；budget curriculum 从 mid/high 开始；cost penalty 不要一开始就太重。

**2. Branch duplication。**  
解决：set-matching loss + redundancy penalty；必要时加 DeepPrune 式 equivalence detector。([arXiv](https://arxiv.org/abs/2510.05132 "https://arxiv.org/abs/2510.05132"))

**3. RL 训练不稳。**  
解决：把 paper 的成立条件放在 **Graph SFT + Preference + Utility analysis** 上；branch-aware RL 是增强项，不是单点成败。TreeRPO/SPO/VAPO 的启发只保留到“局部 credit”这一层，不强行重造一个复杂 PPO 变体。([arXiv](https://arxiv.org/abs/2506.05183 "https://arxiv.org/abs/2506.05183"))

## 最终判断

如果只给我一条要立刻推进的题目，我会定成：

**Parallelism Is a Decision: Budget-Aware Operator Selection and Counterfactual Branch Credit for Native Parallel Reasoning**

副标题可以是：

**Learning to Serialize, Diversify, Decompose, or Verify Across Verifier-Rich Domains**

这个题目比“Tree-PAPO 全家桶”更可做，比“SQL-only”更有 generality，比“QA-first 动态拓扑”更稳，而且最关键的是——它直接把你现在那批“看起来不太对”的数学数据，变成了 paper 最强的动机来源，而不是包袱。

下一步最值得做的，不是继续大规模造数据，而是先把 **300 题重标 pilot + utility labeling script** 做出来。这个 pilot 一旦站住，整篇论文的 problem statement、method 和实验设计都会立刻清晰。