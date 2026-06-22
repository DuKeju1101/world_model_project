# Results and submission checklist

## Result sources of truth

Do not edit numerical claims in the manuscript without checking these files:

- Main 20-seed means and confidence intervals:
  `../results/paper_figures/table_main_20seed.csv`
- Paired deltas, wins/losses/ties, and tests:
  `../results/paper_figures/table_paired_stat_tests.csv`
- Traditional routing comparisons:
  `../results/paper_figures/table_ad_hoc_networks_main_with_traditional.csv`
- Traditional routing paired tests:
  `../results/paper_figures/table_ad_hoc_networks_paired_stats_with_traditional.csv`
- Switch mechanism evidence:
  `../results/paper_figures/table_switch_mechanism.csv`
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

- Main PDR, calibrated/high mobility/high load: `0.3556/0.2762/0.4094`.
- MLP-Reg+PDS PDR: `0.3548/0.2714/0.4046`.
- Paired PWM-Route minus MLP-Reg+PDS PDR under pressure: `+0.00476/+0.00485`.
- Core no-preemptive PDR: `0.2623/0.3739`.
- Switch-gain-target PDR: `0.2460/0.3878`.
- High-load switches at thresholds 0.50/0.70: `406.4/115.6`.
- High-load routing-cost units at thresholds 0.50/0.70: `43994.7/42456.0`.

## Figure policy

Only the PDF files in `figures/` are included by the manuscript. They were
checked for embedded raster image objects; none were found. PNG files in the
results directory are previews and must not be used for submission.

## Claims that are supported

- PWM-Route significantly outperforms MLP-Reg+PDS and MLP-Reg hybrid under high
  mobility and high load after Holm correction.
- It is not significantly better than MLP-Reg+PDS in the calibrated scenario.
- It wins all paired seeds against cached shortest, per-packet shortest, and
  greedy geographic heuristics in all three scenarios.
- Anticipatory switching and absolute future-utility supervision are supported
  by 20-seed ablations.
- The method trades additional switching/simulator routing cost for higher PDR.

## Claims to avoid

- Do not claim superiority on every metric or in every scenario.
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
