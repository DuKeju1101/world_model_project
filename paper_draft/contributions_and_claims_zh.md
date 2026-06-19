# 贡献点与结论边界

## 推荐贡献点

### Contribution 1: Path-Level World Model Routing

本文将 UAV/FANET 路由建模为 path-level future utility prediction 问题。不同于只根据当前拓扑或当前链路质量选择路径的方法，本文 world model 直接预测候选路径在未来窗口内的综合收益。

建议表述：

> We formulate predictive UAV/FANET routing as a path-level world-modeling problem, where each candidate path is evaluated by its predicted future delivery utility rather than only its current topology cost.

### Contribution 2: Absolute Future Utility Supervision

本文发现直接学习候选路径的 absolute future utility 明显优于学习 switch gain label。消融中 direct-utility GWM 在 high_mobility 和 traffic_stress 中均以 20/20 seeds 胜过 switch-gain label。

建议表述：

> We show that absolute future-utility supervision provides a more stable learning target than relative switch-gain labels for ns-3 UAV routing traces.

### Contribution 3: Decision-Focused Preemptive Switching

本文使用 decision-focused classifier 判断是否提前切换路径，使 world model 的预测与真实在线路由决策点对齐。

建议表述：

> We introduce a decision-focused preemptive switching module that learns when a predicted path improvement is likely to translate into real future delivery gain.

### Contribution 4: ns-3 Strict-Holdout Evaluation

本文使用 ns-3 native traces，并采用 train/eval seeds 严格划分，避免在同一随机种子上训练和测试。

建议表述：

> We evaluate the method on native ns-3 UAV/FANET traces under a strict seed holdout protocol and compare against traditional routing, DQN next-hop, and DQN preemptive-switching baselines.

### Contribution 5: Mechanism and Ablation Evidence

本文不仅报告最终 PDR，还分析 switch 后的 future PDR gain、break reduction、successful switches，并做 no-preemptive、switch-gain label、decision classifier、training scaling、overhead tradeoff 和 model screen。

建议表述：

> Beyond aggregate PDR, we provide mechanism-level evidence and ablations showing that the gain comes from anticipatory switching guided by future path-utility prediction.

## 可以在论文中明确声称的结论

1. GWM-direct 在 high_mobility 和 traffic_stress 中显著优于 DQN+PDS 和 DQN hybrid。

2. 在 calibrated 场景中，GWM-direct 与强 baseline 接近，提升不显著。

3. no-preemptive 消融显著弱于主方法，说明提前切换是核心收益来源。

4. switch-gain label 消融显著弱于 absolute utility label，说明标签设计关键。

5. traffic_stress 中 training-data scaling 显示更多 ns-3 traces 能明显增强 world model。

6. threshold scan 显示方法可以在 PDR 和 overhead 之间调节。

7. 更大 GRU 没有带来提升，当前瓶颈不是简单模型容量。

## 不建议声称的结论

1. 不建议声称 GWM 在所有场景都压倒性超过所有 baseline。

2. 不建议声称 graph encoder 是当前性能提升的核心原因。

3. 不建议声称所有指标同时提升。PDR 提升通常伴随更多 switching 和 overhead。

4. 不建议声称更大模型会带来更好性能。当前实验显示更大 GRU 反而更弱。

5. 不建议把 calibrated 场景解释成强优势场景。

## 推荐摘要式结论

本文提出一种面向 UAV/FANET 动态路由的 path-level world model routing framework。该方法预测候选路径的未来综合效用，并通过 decision-focused preemptive switching 在路径断裂前主动切换。基于 ns-3 native traces 的 strict-holdout 实验表明，GWM-direct 在 high_mobility 和 traffic_stress 场景中显著优于 DQN+PDS 和 DQN hybrid。机制分析和消融实验进一步表明，该提升主要来自 absolute future utility prediction 与 anticipatory switching，而非简单模型容量增加。

## 给老师汇报时的简短版本

我们现在的结果已经能支撑一篇以 world-model predictive routing 为核心的论文。主方法在高机动和高流量压力场景中相对 DQN+PDS/DQN hybrid 有稳定显著提升；更关键的是，我们通过 no-preemptive 和 switch-gain label 消融证明了提升来源。当前不建议继续盲目加大模型，因为 h256/h320 和 attention 筛选都没有超过当前 h160 主模型。下一步主要是写论文、整理图表，并根据老师意见决定是否补 edge-aware graph model 或更多 ns-3 baseline。
