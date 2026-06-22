# PWM-Route: Path-Level World-Model Routing

This repository contains the simulator, ns-3 trace generator, experiments, and
paper artifacts for path-level world-model routing in UAV ad hoc networks.

## What is implemented

- Random-waypoint UAV mobility.
- Distance-based wireless links with simple probabilistic loss.
- Basic per-node queue pressure.
- Packet forwarding metrics: PDR, delay, throughput, route breaks, overhead, queue.
- Baselines: `cached_shortest`, `per_packet_shortest`, `greedy_geographic`, and `link_lifetime`.
- `gwm_routing`: evaluates candidate paths with a temporal GRU world model.
- Final experiment configurations require the `torch_gru` backend and fail if
  Torch is unavailable; the smoke configuration permits the lightweight fallback.
- Outputs: CSV metrics and PDR/delay/route-break plots.

## Run

```powershell
python experiments/run_small_experiment.py --config configs/small.yaml --output-dir results/smoke
```

## ns-3 Trace Data

Generate all three paper scenarios and all seeds (`420`--`449`) from an ns-3
source tree on Linux or WSL:

- ns-3 scratch program: `ns3/scratch/uav-gwm-dataset.cc`
- complete batch runner: `ns3/generate_paper_traces.sh`
- final replay configurations: `configs/ns3_native_*_20seed.yaml`
- trace validator: `data/validate_ns3_trace.py`

The generated link PDR/delay/contention fields use the documented logistic link
model in the scratch program. FlowMonitor summaries are generated but are not
consumed by the Python replay. See `docs/ns3_native_data_pipeline.md`.

Expected outputs:

- `results/smoke/prediction_metrics.csv`
- `results/smoke/routing_metrics.csv`
- `results/smoke/all_runs.csv`
- `results/smoke/summary_table.csv`
- `results/smoke/pdr_vs_speed.png`
- `results/smoke/avg_delay_vs_speed.png`
- `results/smoke/route_breaks_vs_speed.png`
- `results/smoke/world_model.pt` or `results/smoke/world_model.pkl`

## Notes

Paper-ready artifacts use publication-safe method IDs such as `mlp_value`,
`cached_shortest`, and `pwm_route`. Raw local experiment directories may retain
older internal IDs, but they are not used as manuscript labels.
