# 论文结构草稿

## 暂定题目

Predictive UAV Ad Hoc Routing via Path-Level World Models and Decision-Focused Preemptive Switching

中文说明：题目暂时避免强行强调 Graph World Model，因为当前最强结果来自 no-graph direct-utility world model。若后续 edge-aware graph model 有提升，再把 Graph 放回主标题。

## 核心论文主张

本文提出一种面向 UAV/FANET 动态路由的 path-level world model routing framework。该方法学习候选路径在未来窗口内的投递收益、断路风险和时延代价，并通过 decision-focused preemptive switching 在高机动和高流量压力场景下提前切换路径，从而提升 PDR。

## 推荐章节结构

1. Introduction
   - UAV/FANET 动态拓扑导致传统反应式路由容易断路。
   - 仅看当前 shortest/link lifetime 不足以处理未来链路退化。
   - model-free RL/DQN 可以学习策略，但缺少显式 future path utility 建模。
   - 本文提出 path-level world model，直接预测候选路径未来 utility，并用于提前切换。

2. Related Work
   - FANET/UAV routing protocols。
   - Learning-based routing and RL routing。
   - Graph/World models for network control。
   - Predictive and preemptive route repair。

3. Problem Formulation
   - 动态 UAV 网络。
   - flows、paths、candidate paths。
   - 目标指标：PDR、delay、route breaks、routing overhead。
   - 决策目标：在未来窗口内选择 expected utility 更高的路径，并控制切换开销。

4. Method
   - Path-level world model 输入特征。
   - Absolute future utility label。
   - Decision-focused preemptive switching classifier。
   - Confidence/threshold operating points。
   - 在线路由流程。

5. Experimental Setup
   - ns-3 native traces。
   - 场景：calibrated、high_mobility、traffic_stress。
   - strict holdout seeds：train 420-429，eval 430-449。
   - baselines。
   - metrics and statistical tests。

6. Results
   - Main comparison。
   - Paired significance。
   - Mechanism evidence。
   - Core ablations。
   - Training data scaling。
   - Overhead-reliability tradeoff。
   - Model screen。

7. Discussion
   - 为什么压力场景收益更明显。
   - 为什么 calibrated 场景提升不显著。
   - overhead 与 PDR 的权衡。
   - 为什么当前不主张更大 GRU。
   - graph encoder claim 的边界。

8. Conclusion
   - 总结 future utility prediction + anticipatory switching 的价值。
   - 后续工作：edge-aware temporal graph model、更大规模真实 trace、多协议 ns-3 baseline。

## 当前最稳论文定位

这篇论文应该定位为：面向 UAV/FANET 的预测式路由框架与 ns-3 实证研究。

不建议定位为：提出一个大规模新神经网络架构并全面超越所有方法。

## 当前不宜夸大的点

- 不宜说全场景压倒性超过强 baseline。
- 不宜说 graph encoder 是性能来源。
- 不宜说所有指标都更好。
- 不宜把 calibrated 场景包装成显著优势。

## 当前可以强调的点

- 在 high_mobility 和 traffic_stress 中对 DQN+PDS/DQN hybrid 有显著 PDR 增益。
- no-preemptive 和 switch-gain label 消融强力证明方法设计必要性。
- mechanism evidence 说明 GWM 通过更多有收益的提前切换获得优势。
- training-data scaling 说明 traffic_stress 中更多 ns-3 数据能明显增强 world model。
- threshold scan 说明方法可在 PDR 和 overhead 之间调节。
