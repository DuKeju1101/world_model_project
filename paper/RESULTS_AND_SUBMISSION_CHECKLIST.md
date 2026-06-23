# Results and submission checklist

## Result sources of truth

Do not edit numerical claims in the manuscript without checking these files:

- Main 20-seed means and confidence intervals:
  `../results/paper_figures/table_round2_traffic_replay_summary.csv`
- Paired deltas, wins/losses/ties, and tests:
  `../results/paper_figures/table_round2_traffic_replay_paired_stats.csv`
- Native AODV protocol baseline:
  `../results/paper_figures/table_native_aodv_summary.csv`
- Traditional routing comparisons:
  `../results/paper_figures/table_ad_hoc_networks_main_with_traditional.csv`
- Traditional routing paired tests:
  `../results/paper_figures/table_ad_hoc_networks_paired_stats_with_traditional.csv`
- Switch mechanism evidence:
  `../results/paper_figures/table_round2_switch_mechanism.csv`
- Decision-classifier ablation:
  `../results/paper_figures/table_decision_ablation_summary.csv`
- Core GWM ablations:
  `../results/paper_figures/table_core_ablation_summary.csv`
- Training-data scaling:
  `../results/paper_figures/table_training_data_scaling_summary.csv`
- Decision-threshold operating points:
  `../results/paper_figures/table_gate_operating_points_updated.csv`
- Model-capacity screen:
  `../results/paper_figures/table_model_screen_traffic_stress_10eval_summary.csv`

## Verified manuscript values

- Main PDR, calibrated/high mobility/high load: `0.3576/0.2762/0.4089`.
- MLP-Reg+PDS PDR: `0.3497/0.2707/0.4006`.
- Paired PWM-Route minus MLP-Reg+PDS PDR: `+0.00790/+0.00547/+0.00825`.
- Native AODV PDR: `0.2929/0.2889/0.2577`.
- Core no-preemptive PDR: `0.2623/0.3739`.
- Switch-gain-target PDR: `0.2460/0.3878`.
- High-load switches at thresholds 0.50/0.70: `406.4/115.6`.
- High-load routing-cost units at thresholds 0.50/0.70: `43994.7/42456.0`.

## Figure policy

Only the PDF files in `figures/` are included by the manuscript. They were
checked for embedded raster image objects; none were found. PNG files in the
results directory are previews and must not be used for submission.

## Claims that are supported

- The main headline should be mechanism/design insight: absolute future-utility
  supervision is more stable than relative switch-gain labels, and anticipatory
  switching is the primary source of delivery improvement.
- PWM-Route significantly outperforms MLP-Reg+PDS and MLP-Reg hybrid in the
  three traffic-replay scenarios after Holm correction, but this is supporting
  evidence rather than the only contribution.
- It wins all paired replay seeds against shortest path and link-lifetime
  routing in all three scenarios.
- Native ns-3 AODV is included as a protocol-level sanity-check baseline; it is
  stronger than PWM-Route in high mobility but weaker in calibrated and high load.
- Anticipatory switching and absolute future-utility supervision are supported
  by 20-seed ablations.
- The method trades additional switching/simulator routing cost for higher PDR.

## Claims to avoid

- Do not claim superiority on every metric or in every scenario.
- Do not frame the paper primarily as "PWM-Route beats all baselines"; the
  safer claim is what the ablations reveal about supervising and using a world
  model for routing.
- Do not claim that PWM-Route universally beats native AODV.
- Do not claim that a graph encoder causes the improvement.
- Do not describe replay heuristics as AODV, OLSR, or GPSR protocol stacks.
- Do not claim that increasing model size improves performance.

## Required before submission

- Replace author, affiliation, email, ORCID, and CRediT placeholders.
- Add funding and acknowledgments when known.
- Confirm the data/code availability statement.
- Confirm whether the journal requests a separate title page or anonymized file.
- Compile with an up-to-date TeX distribution and inspect all pages visually.
- Run BibTeX and inspect capitalization, author names, article numbers, and DOI links.
- Check the current Elsevier declaration policy for generative AI assistance.
- Upload source `.tex`, `.bib`, `.cls`, `.sty`, `.bst`, and vector PDF figures.
