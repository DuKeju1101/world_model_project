# GWM Routing 项目阶段性总结与评审材料

## 1. 项目目标

本项目面向 UAV/FANET 动态自组网路由问题，目标是验证 **World Model 是否能够通过预测未来网络状态和路径收益，提升动态无线网络中的端到端投递可靠性**。

传统路由方法通常依赖当前拓扑、当前链路质量或局部启发式指标，例如 shortest path、link lifetime、AODV/OLSR/GPSR 风格策略。这类方法在链路快速变化、路由修复代价明显、流量拥塞较重时，容易出现“当前看起来可用，但未来很快断裂或拥塞”的路径选择问题。

本项目的核心假设是：如果路由器能够学习候选路径在未来一段时间内的综合效用，包括 PDR、delay、route break 和 repair loss，那么它可以在当前路径尚未完全失效前进行更合理的 preemptive switching，从而提高高动态场景下的 packet delivery ratio。

当前项目已经从早期 Python 简化仿真推进到基于 ns-3 trace 的严格 holdout 实验，并形成了可用于论文撰写的主结果、消融实验、机制分析和传统协议基线对比。

## 2. 当前主方法

当前最强方法为 `gwm_direct_utility`，可以概括为：

- **Path-level world model**：不只预测单个 next-hop，而是对候选路径进行未来效用评估。
- **Direct utility supervision**：标签为候选路径未来窗口内的综合绝对效用，而不是只预测当前拓扑稳定性或相对 switch gain。
- **Decision-focused preemptive switching**：额外训练或使用切换决策逻辑，判断当前是否值得从 anchor path 切换到 world model 认为更优的路径。
- **Confidence / threshold-aware routing**：通过 decision threshold 控制 GWM 的激进程度，在 PDR 和 overhead 之间形成可调 tradeoff。
- **Strict seed holdout**：训练 seeds 与评估 seeds 完全分离，避免同随机种子上的过拟合。

最终主模型使用 train seeds `420-429`，在 eval seeds `430-449` 上进行 20-seed 评估。主实验场景包括：

- `calibrated`：中等移动性、中等流量压力。
- `high_mobility`：更高 UAV 移动性，拓扑变化更频繁。
- `traffic_stress`：更高流量负载和拥塞压力，route break / repair loss 更明显。

## 3. 实验方法与对比对象

### 3.1 数据来源

项目当前使用 ns-3 native traces 作为主要实验数据来源。ns-3 trace 中包含 UAV 节点移动、链路质量变化、丢包、拥塞、路径断裂和路由修复代价等信息，比早期简化 Python 仿真更接近动态无线网络环境。

训练和评估采用严格划分：

- 训练 seeds：`420-429`
- 评估 seeds：`430-449`
- 每个主要场景评估 20 个未见过的 seeds

### 3.2 Baselines

当前对比方法包括三类：

**传统 ad hoc routing 风格基线**

- `AODV-like`：按需发现 shortest path，并缓存路径直到断路。
- `OLSR-like`：主动式 shortest path 刷新，模拟 proactive link-state routing。
- `GPSR-like`：基于位置的 greedy geographic forwarding。
- `Shortest path`：基于当前拓扑选择最短路径。
- `Link lifetime`：倾向选择预测链路寿命更长的路径。

**学习型非 GWM 基线**

- `DQN next-hop`：基于 DQN 的 next-hop routing。
- `DQN+PDS`：带 predictive / preemptive switching 的 DQN baseline。
- `DQN hybrid`：结合 DQN 和启发式修正的较强 baseline。

**本文主方法**

- `GWM-direct`：基于 path-level future utility prediction 的 world model routing。

### 3.3 指标

主要指标为：

- PDR：Packet Delivery Ratio，作为主优化目标。
- Average delay：成功投递包的平均端到端延迟。
- Route breaks：路径断裂次数。
- Routing overhead：控制开销。
- Preemptive switches：提前切换次数。

统计分析包括 seed-level paired delta、wins/losses/ties、95% confidence interval 和 Wilcoxon signed-rank test。

## 4. 主实验结果

### 4.1 与 DQN 和 shortest path 类方法对比

20-seed 主结果如下：

| 场景 | GWM PDR | DQN+PDS PDR | DQN hybrid PDR | DQN next-hop PDR | Shortest PDR |
|---|---:|---:|---:|---:|---:|
| Calibrated | 0.3556 | 0.3548 | 0.3538 | 0.3350 | 0.3219 |
| High mobility | 0.2762 | 0.2714 | 0.2706 | 0.2607 | 0.2532 |
| Traffic stress | 0.4094 | 0.4046 | 0.4041 | 0.3748 | 0.3696 |

结果解释：

- 在 calibrated 场景中，GWM 明显优于 shortest path 和 DQN next-hop，但相对 DQN+PDS / DQN hybrid 的优势很小，统计上不显著。
- 在 high_mobility 场景中，GWM 相比 DQN+PDS 提升 `+0.00476` PDR，17 胜 / 2 负 / 1 平，Wilcoxon p-value 为 `0.000293`。
- 在 traffic_stress 场景中，GWM 相比 DQN+PDS 提升 `+0.00485` PDR，18 胜 / 1 负 / 1 平，Wilcoxon p-value 为 `0.000155`；相比 DQN hybrid 提升 `+0.00532`，20 胜 / 0 负。

因此，当前最稳妥的主张是：**GWM 在高动态和高流量压力场景中能稳定提升投递可靠性，但不是在所有场景中都压倒性领先强学习型 baseline。**

### 4.2 与传统 ad hoc routing 协议风格基线对比

为增强面向 Ad Hoc Networks 投稿的说服力，项目补充了 AODV-like、OLSR-like 和 GPSR-like 基线。

| 场景 | GWM | AODV-like | OLSR-like | GPSR-like |
|---|---:|---:|---:|---:|
| Calibrated | 0.3556 | 0.3219 | 0.3165 | 0.2790 |
| High mobility | 0.2762 | 0.2532 | 0.2517 | 0.2102 |
| Traffic stress | 0.4094 | 0.3696 | 0.3593 | 0.3122 |

GWM 在三个场景中都对 AODV-like、OLSR-like、GPSR-like 取得 20/20 paired seeds 全胜。相对传统协议风格基线的优势明显：

- Calibrated：相比 AODV-like 提升 `+0.0337` PDR。
- High mobility：相比 AODV-like 提升 `+0.0230` PDR。
- Traffic stress：相比 AODV-like 提升 `+0.0399` PDR。

这部分结果对 Ad Hoc Networks 类期刊很关键，因为它说明本文方法不仅超过部分学习型 baseline，也明显强于传统 ad hoc routing 风格方法。

## 5. 机制证据

项目不仅比较最终 PDR，还统计了每次 preemptive switch 后未来窗口内的收益，包括 future PDR gain、break reduction、switch success rate 和 cumulative future utility gain。

核心观察是：GWM 的收益主要来自在压力场景下发现更多有正收益的提前切换机会，而不是简单地减少每一次 route break。

机制统计中，GWM 的 cumulative future PDR gain 高于 DQN+PDS / DQN hybrid：

| 场景 | 方法 | 平均 switches | successful switches | total future PDR gain |
|---|---:|---:|---:|---:|
| High mobility | GWM | 132.9 | 85.45 | 6.6820 |
| High mobility | DQN+PDS | 112.7 | 72.35 | 5.5031 |
| Traffic stress | GWM | 406.4 | 261.55 | 27.6236 |
| Traffic stress | DQN+PDS | 379.4 | 239.95 | 25.3291 |

这支持论文中的机制解释：**world model 通过预测路径未来效用，使路由器能够在当前路径尚未断裂前主动切换到更有未来收益的路径。**

## 6. 消融实验

### 6.1 No-preemptive 消融

关闭 preemptive switching 后，GWM 性能明显下降：

| 场景 | 主方法 PDR | No-preemptive PDR | 差值 |
|---|---:|---:|---:|
| High mobility | 0.2762 | 0.2623 | +0.0139 |
| Traffic stress | 0.4094 | 0.3739 | +0.0356 |

两种压力场景下主方法均 20/20 seeds 胜过 no-preemptive。这说明 anticipatory switching 是收益的核心来源。

### 6.2 Switch-gain label 消融

把 absolute future utility label 换成 switch-gain label 后，性能同样下降：

| 场景 | Direct utility PDR | Switch-gain label PDR | 差值 |
|---|---:|---:|---:|
| High mobility | 0.2762 | 0.2460 | +0.0302 |
| Traffic stress | 0.4094 | 0.3878 | +0.0216 |

说明当前任务中，直接预测候选路径未来绝对效用，比直接学习“是否比 anchor 好多少”的相对收益更稳定。

### 6.3 Decision classifier 消融

decision-focused switching classifier 在 traffic_stress 中作用明显：

| 场景 | No decision classifier PDR | Decision classifier PDR |
|---|---:|---:|
| High mobility | 0.2752 | 0.2762 |
| Traffic stress | 0.4044 | 0.4094 |

在 traffic_stress 中，decision classifier 带来约 `+0.0050` PDR，并降低平均 delay；在 high_mobility 中收益较小。因此论文中应将其表述为“在高流量压力场景中尤其关键”，而不是绝对普适。

## 7. 数据规模实验

项目比较了 2 / 5 / 10 个 training seeds 对 GWM 性能的影响，eval seeds 固定为 `430-449`。

| 场景 | Train 2 PDR | Train 5 PDR | Train 10 PDR |
|---|---:|---:|---:|
| High mobility | 0.2706 | 0.2752 | 0.2762 |
| Traffic stress | 0.3953 | 0.3928 | 0.4094 |

结论：

- high_mobility 中，性能从 2 seeds 到 5 seeds 明显提升，10 seeds 接近饱和。
- traffic_stress 中，10 seeds 明显优于 2 / 5 seeds，并且 paired comparison 中 20/20 seeds 全胜。

这说明 world model 在更复杂压力场景中确实受益于更丰富的 ns-3 traces。

## 8. Overhead 与可靠性权衡

GWM 的主要代价是更多 preemptive switches 和 routing overhead。threshold scan 表明，方法可以在可靠性和开销之间调节。

以 traffic_stress 为例：

| Threshold | PDR | Delay | Overhead | Switches |
|---|---:|---:|---:|---:|
| 0.50 | 0.4094 | 0.1290 | 43994.7 | 406.4 |
| 0.65 | 0.4024 | 0.1276 | 42564.9 | 207.95 |
| 0.70 | 0.3969 | 0.1348 | 42456.0 | 115.6 |

因此，论文不能声称 GWM 在所有指标上同时最优。更准确的表述是：**GWM 用更高控制开销换取更高投递可靠性，并可通过 threshold 调整操作点。**

## 9. 模型规模与模型选择

项目筛选了更大 GRU 和 temporal attention 版本，traffic_stress 10-seed screen 结果如下：

| 模型 | PDR | Delay | Overhead | Switches |
|---|---:|---:|---:|---:|
| GRU hidden 160 主模型 | 0.4114 | 0.1291 | 43933.4 | 414.5 |
| Temporal attention hidden 160 | 0.4109 | 0.1258 | 43567.5 | 385.8 |
| GRU hidden 256 | 0.4039 | 0.1353 | 44203.8 | 409.6 |
| GRU hidden 320 | 0.4039 | 0.1253 | 44431.5 | 438.0 |

结论：

- 简单增大 GRU hidden dimension 没有带来提升，反而下降。
- temporal attention 接近主模型，且 delay / overhead / switches 更低，但 PDR 没有超过主模型。
- 当前瓶颈不太像单纯模型容量不足，更可能与任务目标、切换决策、路径候选质量和图结构建模方式有关。

论文中不建议声称“大模型会带来更好性能”。如果后续继续强化模型，应优先考虑 edge-aware temporal graph model 或更直接的 decision objective，而不是盲目扩大 hidden size。

## 10. 项目创新点总结

### 创新点 1：将 UAV/FANET 路由建模为 path-level future utility prediction

不同于只基于当前拓扑或 next-hop Q-value 的方法，本文直接预测候选路径未来窗口内的综合收益，使路由决策具备前瞻性。

### 创新点 2：提出 direct-utility world model routing

实验表明，absolute future utility label 明显优于 switch-gain label。这一点可以作为论文的重要经验发现：在动态 ns-3 路由 trace 中，直接预测路径未来绝对效用比学习相对切换收益更稳定。

### 创新点 3：引入 decision-focused preemptive switching

方法不是每次都盲目相信 world model，而是通过切换决策逻辑判断预测优势是否足以触发切换，使模型输出与实际在线路由动作对齐。

### 创新点 4：基于 ns-3 strict holdout 的系统性验证

实验使用未见过的 seeds 进行评估，并对多个压力场景、传统协议基线、学习型基线、机制证据和消融实验进行完整比较。

### 创新点 5：给出机制层面的解释

论文不仅报告 PDR，还分析每次 switch 后的 future gain，证明 GWM 的优势来自 anticipatory switching，而不是单纯调参或模型容量增加。

## 11. 当前论文可主张的结论

当前结果可以支撑以下结论：

1. GWM-direct 在 high_mobility 和 traffic_stress 场景中显著优于 DQN+PDS 和 DQN hybrid。
2. GWM-direct 在三个场景中均明显优于 AODV-like、OLSR-like、GPSR-like、shortest path 和 DQN next-hop。
3. Preemptive switching 是性能提升的核心来源。
4. Absolute future utility label 比 switch-gain label 更稳定。
5. 在 traffic_stress 中，decision-focused classifier 对识别有效切换有明显帮助。
6. 更丰富的 ns-3 训练 traces 可以提升 world model，尤其在 traffic_stress 中表现明显。
7. GWM 提供了 reliability-overhead tradeoff，而不是无代价地提升所有指标。
8. 简单扩大模型容量并不能解释或进一步提升当前性能，模型强化需要更结构化的方向。

## 12. 不建议过度声称的内容

当前不建议在论文中做以下表述：

1. 不建议声称 GWM 在所有场景、所有指标上压倒性领先。
2. 不建议声称 graph encoder 是当前结果的核心来源，因为当前最强版本是 no-graph direct-utility path-level model。
3. 不建议声称 calibrated 场景中相对强学习型 baseline 有显著优势。
4. 不建议声称更大模型一定能带来更好结果，现有 h256/h320 screen 并不支持这一点。
5. 不建议忽略 overhead 和 delay tradeoff，尤其 traffic_stress 中 GWM 的 delay 和 overhead 高于部分 baseline。

## 13. 当前项目成熟度评估

从论文角度看，当前项目已经具备比较完整的实验闭环：

- 有明确问题定义：动态 UAV/FANET 路由中的未来路径效用预测。
- 有主方法：path-level direct-utility GWM + decision-focused switching。
- 有真实度更高的数据：ns-3 native traces。
- 有严格评估协议：train/eval seed holdout。
- 有传统协议和学习型 baseline。
- 有 20-seed 多场景统计。
- 有核心消融、机制分析、数据规模实验、threshold tradeoff 和模型筛选。

目前较适合的论文定位是：**world-model-based predictive routing for dynamic ad hoc / UAV networks**。如果投 Ad Hoc Networks，当前补充传统协议风格 baseline 后，实验叙事已经更贴近该期刊。

## 14. 当前主要局限

1. GWM 相比 DQN+PDS / DQN hybrid 的提升幅度稳定但不大，尤其 calibrated 场景不显著。
2. 主方法以更高 routing overhead 和更多 switches 换取更高 PDR，需要在论文中诚实讨论。
3. 当前最强模型并不是 graph encoder 版本，因此“Graph World Model”的表述需要谨慎，建议强调 path-level world model 和 future utility prediction。
4. ns-3 trace 的规模仍然有限，虽然 20-seed evaluation 足以支撑当前结论，但如果目标是更强期刊或更高审稿要求，可以进一步扩展场景或 seeds。
5. 传统协议基线是 protocol-style approximation，不是完整 ns-3 原生 AODV/OLSR/GPSR 协议栈实现；如果审稿人非常关注协议实现细节，这一点需要解释。

## 15. 建议师兄重点评审的问题

建议师兄重点看以下几点：

1. 当前“GWM 在高动态/高压力场景中稳定提升 PDR”的主张是否足够清晰、不过度。
2. 是否接受当前 AODV-like / OLSR-like / GPSR-like 作为传统协议风格基线，还是需要进一步接入 ns-3 原生协议实现。
3. 论文标题和摘要中是否应该使用 “Graph World Model”。由于当前最强版本不是 graph encoder，建议标题更稳妥地使用 “World-Model-Based Predictive Routing” 或 “Path-Level World Model Routing”。
4. 是否需要把 traffic_stress 扩到 30 或 50 seeds 来进一步收紧置信区间。
5. 是否需要补一个更稀疏、更高断链率或更大规模节点数的 stress scenario，用来进一步放大 GWM 优势。
6. 论文应该主打可靠性提升，还是主打可靠性与开销可调的 operating curve。

## 16. 面向论文的推荐表述

推荐摘要式结论：

本文提出一种面向 UAV/FANET 动态路由的 path-level world model routing framework。该方法预测候选路径在未来窗口内的综合效用，并通过 decision-focused preemptive switching 在路径断裂或拥塞恶化前主动切换。基于 ns-3 native traces 的 strict-holdout 实验表明，GWM-direct 在 high-mobility 和 traffic-stress 场景中显著优于 DQN+PDS、DQN hybrid 以及 AODV-like、OLSR-like、GPSR-like 等传统协议风格基线。机制分析和消融实验进一步证明，性能提升主要来自 absolute future utility prediction 和 anticipatory switching，而不是简单增加模型容量。

## 17. 当前文件与结果位置

主要结果文件：

- `results/paper_figures/table_main_20seed.csv`
- `results/paper_figures/table_paired_stat_tests.csv`
- `results/paper_figures/table_ad_hoc_networks_main_with_traditional.csv`
- `results/paper_figures/table_ad_hoc_networks_paired_stats_with_traditional.csv`
- `results/paper_figures/table_core_ablation_summary.csv`
- `results/paper_figures/table_decision_ablation_summary.csv`
- `results/paper_figures/table_training_data_scaling_summary.csv`
- `results/paper_figures/table_gate_operating_points_updated.csv`
- `results/paper_figures/table_switch_mechanism.csv`

主要图：

- `results/paper_figures/fig1_main_pdr_20seed.png`
- `results/paper_figures/fig2_paired_pdr_delta.png`
- `results/paper_figures/fig3_gate_pdr_overhead_tradeoff.png`
- `results/paper_figures/fig4_switch_mechanism.png`
- `results/paper_figures/fig5_decision_classifier_ablation.png`
- `results/paper_figures/fig6_core_gwm_ablation.png`
- `results/paper_figures/fig7_training_data_scaling.png`
- `results/paper_figures/fig8_traditional_baselines.png`

本评审总结对应当前项目状态，可作为给师兄预审论文方向、实验充分性和投稿定位的材料。
