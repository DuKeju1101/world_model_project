# Experiment Manifest: PWM-Route on ns-3-Generated Traces

## Protocol

- Train seeds: `420-429`
- Evaluation seeds: `430-449`
- Evaluation count: 20 seeds per scenario
- Public method ID: `pwm_route`
- Internal source-run ID: `gwm_direct_utility`
- Main target: `absolute_utility`
- Routing mode: path-level utility ranking with decision-focused preemptive switching
- Main threshold: `decision_replace_050`
- Python environment used in runs: `D:\Anaconda\envs\uav_llm\python.exe`

## Main Cross-Scenario Validation

Output:

- `results/ns3_native_direct_utility_cross_scenario_validation_20eval_final/summary.csv`
- `results/ns3_native_direct_utility_cross_scenario_validation_20eval_final/paired_deltas.csv`
- `results/ns3_native_direct_utility_cross_scenario_validation_20eval_final/combined_runs.csv`
- `results/paper_figures/model_backend_manifest.csv`
- `results/paper_figures/backend_provenance_runs.csv`

The backend provenance export records `torch_gru`, ensemble size, target mode,
and an exact per-seed PDR comparison against the 60 published main runs.

Configs:

- `configs/ns3_native_calibrated_gwm_direct_utility_no_graph_20seed.yaml`
- `configs/ns3_native_high_mobility_gwm_direct_utility_no_graph_20seed.yaml`
- `configs/ns3_native_traffic_stress_gwm_direct_utility_no_graph_20seed.yaml`

Baselines included:

- `shortest_path`
- `cached_shortest`
- `per_packet_shortest`
- `greedy_geographic`
- `link_lifetime`
- `mlp_value`
- `mlp_reg_pds`
- `mlp_reg_hybrid`

Traditional baseline outputs:

- `results/ns3_native_traditional_baselines_calibrated_20eval/traditional_summary.csv`
- `results/ns3_native_traditional_baselines_high_mobility_20eval/traditional_summary.csv`
- `results/ns3_native_traditional_baselines_traffic_stress_20eval/traditional_summary.csv`
- `results/paper_figures/table_ad_hoc_networks_main_with_traditional.csv`
- `results/paper_figures/table_ad_hoc_networks_paired_stats_with_traditional.csv`

Traditional baseline runner:

- `experiments/run_traditional_baselines.py`

## Mechanism Evidence

Output:

- `results/ns3_native_direct_utility_mechanism_evidence_20eval/mechanism_summary.csv`
- `results/ns3_native_direct_utility_mechanism_evidence_20eval/switch_cumulative_summary.csv`
- `results/ns3_native_direct_utility_mechanism_evidence_20eval/switch_cumulative_paired_deltas.csv`

Purpose:

- quantify switch success rate
- quantify cumulative future PDR gain
- quantify future break reduction
- explain why PWM-Route helps under pressure scenarios

## Decision Classifier Ablation

Outputs:

- `results/paper_figures/table_decision_ablation_summary.csv`
- `results/paper_figures/table_decision_ablation_paired_stats.csv`

Compared variants:

- `decision_replace_050`
- `base_no_decision`

Scenarios:

- `high_mobility`
- `traffic_stress`

## Core PWM-Route Ablations

Outputs:

- `results/paper_figures/table_core_ablation_summary.csv`
- `results/paper_figures/table_core_ablation_paired_stats.csv`

Compared variants:

- `direct_utility_main`
- `no_preemptive`
- `switch_gain_label`

Configs added for switch-gain label:

- `configs/ns3_native_high_mobility_gwm_direct_switch_gain_no_graph_20seed.yaml`
- `configs/ns3_native_traffic_stress_gwm_direct_switch_gain_no_graph_20seed.yaml`

Runner added for no-preemptive:

- `experiments/run_gwm_strict_ablation.py`

## Training Data Scaling

Outputs:

- `results/paper_figures/table_training_data_scaling_summary.csv`
- `results/paper_figures/table_training_data_scaling_paired_stats.csv`
- `results/paper_figures/table_training_data_scaling_runs.csv`

Training seed counts:

- 2 seeds: `420-421`
- 5 seeds: `420-424`
- 10 seeds: `420-429`

Evaluation seeds are fixed to `430-449`.

Scenarios:

- `high_mobility`
- `traffic_stress`

## Overhead-Aware Operating Points

Outputs:

- `results/paper_figures/table_gate_operating_points_updated.csv`
- `results/paper_figures/fig3_gate_pdr_overhead_tradeoff.png`
- `results/paper_figures/fig3_gate_pdr_overhead_tradeoff.pdf`

Thresholds:

- `decision_replace_050`
- `decision_replace_065`
- `decision_replace_070`

## Model Capacity Screen

Outputs:

- `results/paper_figures/table_model_capacity_traffic_stress_10eval_summary.csv`
- `results/paper_figures/table_model_capacity_traffic_stress_10eval_paired_stats.csv`
- `results/paper_figures/table_model_screen_traffic_stress_10eval_summary.csv`
- `results/paper_figures/table_model_screen_traffic_stress_10eval_paired_stats.csv`

Configs:

- `configs/ns3_native_traffic_stress_gwm_direct_utility_no_graph_20seed.yaml`
- `configs/ns3_native_traffic_stress_gwm_direct_utility_no_graph_h256_20seed.yaml`
- `configs/ns3_native_traffic_stress_gwm_direct_utility_no_graph_h320_20seed.yaml`
- `configs/ns3_native_traffic_stress_gwm_direct_utility_no_graph_attention_20seed.yaml`

Screening protocol:

- Train seeds: `420-429`
- Evaluation seeds: `430-439`
- Compared models: GRU hidden `160`, GRU hidden `256`, GRU hidden `320`, temporal attention hidden `160`
- Decision threshold: `decision_replace_050`

Outcome:

- Larger plain GRU models did not improve traffic-stress PDR in the 10-seed screen.
- Temporal attention slightly reduced delay/overhead/switching but did not improve PDR over the current GRU hidden-160 model.
- Do not expand model variants unless a new structural change improves the 10-seed screen.

## Paper Figures And Tables

Generated by:

```powershell
D:\Anaconda\envs\uav_llm\python.exe analysis\plot_paper_figures.py
```

Figures:

- `fig1_main_pdr_20seed`
- `fig2_paired_pdr_delta`
- `fig3_gate_pdr_overhead_tradeoff`
- `fig4_switch_mechanism`
- `fig5_decision_classifier_ablation`
- `fig6_core_gwm_ablation`
- `fig7_training_data_scaling`
- `fig8_traditional_baselines`

Tables:

- `table_main_20seed.csv`
- `table_paired_deltas.csv`
- `table_paired_stat_tests.csv`
- `table_ad_hoc_networks_main_with_traditional.csv`
- `table_ad_hoc_networks_paired_stats_with_traditional.csv`
- `table_switch_mechanism.csv`
- `table_decision_ablation_summary.csv`
- `table_core_ablation_summary.csv`
- `table_training_data_scaling_summary.csv`
- `table_gate_operating_points_updated.csv`

## Current Claim Boundary

The strongest defensible claim is:

PWM-Route improves packet delivery in difficult dynamic ns-3-generated scenarios by learning future path utility and enabling anticipatory route switching. The gain is strongest in high-mobility and high-load settings, and the method trades additional simulator routing cost for higher delivery reliability.

The current results should not be framed as:

- domination on every metric
- proof that the graph encoder is better
- universal superiority in low-pressure calibrated settings
