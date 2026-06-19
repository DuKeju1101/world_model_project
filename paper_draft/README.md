# Paper Draft Package

本目录用于把当前 GWM routing 项目的实验结果整理成论文材料。

## 文件说明

- `outline_zh.md`：论文整体结构、题目建议、章节安排和论文定位。
- `experiment_section_zh.md`：实验章节中文初稿，可继续扩成正式论文正文。
- `figures_tables_plan.md`：每张图、每个表的用途、正文位置和主要结论。
- `contributions_and_claims_zh.md`：贡献点、可声称结论、不宜夸大的边界。

## 结果包位置

核心结果、图表和统计文件位于：

- `results/paper_figures/`

其中最重要的文件：

- `paper_result_note.md`：当前实验结论总结。
- `experiment_manifest.md`：复现实验清单。
- `experiment_section_draft.md`：英文实验章节草稿骨架。
- `fig1_main_pdr_20seed.png/pdf`
- `fig2_paired_pdr_delta.png/pdf`
- `fig3_gate_pdr_overhead_tradeoff.png/pdf`
- `fig4_switch_mechanism.png/pdf`
- `fig5_decision_classifier_ablation.png/pdf`
- `fig6_core_gwm_ablation.png/pdf`
- `fig7_training_data_scaling.png/pdf`

## 当前论文主线

当前最稳妥的论文主线是：

Path-level world model routing learns future path utility from ns-3 UAV/FANET traces and uses decision-focused preemptive switching to improve delivery reliability in high-mobility and traffic-stress scenarios.

中文表述：

本文提出一种面向 UAV/FANET 动态路由的路径级 world model 方法。该方法预测候选路径未来综合效用，并通过决策导向的提前切换机制，在高机动和高流量压力场景中提升数据包投递率。

## 当前结论边界

可以强调：

- high_mobility 和 traffic_stress 中显著优于强 DQN baseline。
- no-preemptive 和 switch-gain label 消融强力支持方法设计。
- mechanism evidence 说明优势来自 anticipatory switching。
- training-data scaling 说明 traffic_stress 中更多 ns-3 数据有价值。

需要谨慎：

- calibrated 场景优势不显著。
- 当前 graph encoder 不是性能来源。
- GWM 不是所有指标都同时更好，PDR 提升伴随 overhead tradeoff。
- 更大 GRU 没有提升，不应把论文卖点放在模型变大。

## 推荐下一步

1. 将 `experiment_section_zh.md` 扩成正式论文实验章节。
2. 根据 `figures_tables_plan.md` 插入图表和表格。
3. 写 Introduction 和 Method，保持 claim 与当前实验一致。
4. 给老师汇报后，根据反馈决定是否补 edge-aware graph model 或更多 ns-3 baseline。
