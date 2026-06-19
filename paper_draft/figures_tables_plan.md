# 图表清单与论文用途

## Figure 1: Main PDR Comparison

文件：

- `results/paper_figures/fig1_main_pdr_20seed.png`
- `results/paper_figures/fig1_main_pdr_20seed.pdf`

用途：

展示 calibrated、high_mobility、traffic_stress 三个场景中 GWM-direct 与 baselines 的平均 PDR 和 95% CI。

建议正文位置：

Section 6.1 Main Results。

主要结论：

GWM 在压力场景中优于强 DQN baseline；calibrated 中差距很小。

## Figure 2: Paired PDR Delta

文件：

- `fig2_paired_pdr_delta.png`
- `fig2_paired_pdr_delta.pdf`

用途：

展示 GWM 相对 shortest、DQN+PDS、DQN hybrid 的 paired PDR gain。

建议正文位置：

Section 6.1 Main Results，紧跟 Figure 1。

主要结论：

GWM 在 high_mobility 和 traffic_stress 中相对强 baseline 有稳定 paired gain。

## Figure 3: PDR-Overhead Tradeoff

文件：

- `fig3_gate_pdr_overhead_tradeoff.png`
- `fig3_gate_pdr_overhead_tradeoff.pdf`

用途：

展示 threshold 0.50/0.65/0.70 下 GWM 的 PDR-overhead operating points，并与 baselines 对比。

建议正文位置：

Section 6.5 Overhead-Reliability Tradeoff。

主要结论：

GWM 可通过 threshold 在高可靠性和低控制开销之间调节。

## Figure 4: Switch Mechanism

文件：

- `fig4_switch_mechanism.png`
- `fig4_switch_mechanism.pdf`

用途：

展示 cumulative future PDR gain 和 successful switches。

建议正文位置：

Section 6.2 Mechanism Evidence。

主要结论：

GWM 通过发现更多有收益的提前切换机会提升 PDR。

## Figure 5: Decision Classifier Ablation

文件：

- `fig5_decision_classifier_ablation.png`
- `fig5_decision_classifier_ablation.pdf`

用途：

展示 decision classifier 对 high_mobility 和 traffic_stress 的影响。

建议正文位置：

Section 6.3 Core Ablations。

主要结论：

decision classifier 在 traffic_stress 中关键，在 high_mobility 中收益较小。

## Figure 6: Core GWM Ablation

文件：

- `fig6_core_gwm_ablation.png`
- `fig6_core_gwm_ablation.pdf`

用途：

展示 direct-utility main、no-preemptive、switch-gain label 三者对比。

建议正文位置：

Section 6.3 Core Ablations。

主要结论：

preemptive switching 和 absolute utility label 都是核心设计。

## Figure 7: Training Data Scaling

文件：

- `fig7_training_data_scaling.png`
- `fig7_training_data_scaling.pdf`

用途：

展示 train seeds 2/5/10 对 PDR 的影响。

建议正文位置：

Section 6.4 Training Data Scaling。

主要结论：

traffic_stress 明显受益于更多 ns-3 training traces。

## Figure 8: Traditional Baselines

文件：

- `fig8_traditional_baselines.png`
- `fig8_traditional_baselines.pdf`

用途：

展示 GWM 与 AODV-like、OLSR-like、GPSR-like 和 DQN+PDS 的 PDR 对比。

建议正文位置：

Section 6.1 Main Results。

主要结论：

GWM 在三个场景中均显著优于传统 ad hoc routing 风格 baseline，这增强了向 Ad Hoc Networks 投稿时的说服力。

## Table 1: Main 20-Seed Results

文件：

- `table_main_20seed.csv`

用途：

正式主结果表，报告 PDR、delay、breaks、overhead、switches。

## Table 2: Paired Statistical Tests

文件：

- `table_paired_stat_tests.csv`

用途：

报告 GWM vs key baselines 的 paired delta、wins/losses/ties、p-value。

## Table 2b: Traditional Baseline Comparison

文件：

- `table_ad_hoc_networks_main_with_traditional.csv`
- `table_ad_hoc_networks_paired_stats_with_traditional.csv`

用途：

报告 AODV-like、OLSR-like、GPSR-like 与 GWM 的完整比较，服务于 Ad Hoc Networks 投稿版本。

## Table 3: Core Ablations

文件：

- `table_core_ablation_summary.csv`
- `table_core_ablation_paired_stats.csv`

用途：

证明 no-preemptive 和 switch-gain label 都显著弱于 direct-utility GWM。

## Table 4: Mechanism Evidence

文件：

- `table_switch_mechanism.csv`

用途：

报告 successful switches、future PDR gain 等机制指标。

## Table 5: Training Scaling

文件：

- `table_training_data_scaling_summary.csv`
- `table_training_data_scaling_paired_stats.csv`

用途：

说明更多 ns-3 training traces 对 world model 的收益。

## Table 6: Model Screen

文件：

- `table_model_screen_traffic_stress_10eval_summary.csv`
- `table_model_screen_traffic_stress_10eval_paired_stats.csv`

用途：

回答是否需要更大模型。当前结论：更大 GRU 无效，attention 接近但未超过主模型。
