# GWM-Routing Small Experiment

This is a first-round Python sanity check for UAV ad hoc predictive routing.
It implements a lightweight simulator, three routing baselines, a tiny
action-conditioned graph world model, and a small GWM-routing planner.

## What is implemented

- Random-waypoint UAV mobility.
- Distance-based wireless links with simple probabilistic loss.
- Basic per-node queue pressure.
- Packet forwarding metrics: PDR, delay, throughput, route breaks, overhead, queue.
- Baselines: `shortest_path`, `gpsr_like`, `link_lifetime`.
- Initial `gwm_routing`: evaluates candidate next hops with a trained GRU world model.
  If local Torch DLLs fail to load, the script automatically uses an sklearn MLP fallback.
- Outputs: CSV metrics and PDR/delay/route-break plots.

## Run

```powershell
python experiments/run_small_experiment.py --config configs/small.yaml --output-dir results/small
```

On this machine, the Anaconda base Python currently has a broken CPU Torch
install that fails while loading `c10.dll`. Use the working `uav_llm` conda
environment to run Torch-backed experiments:

```powershell
D:\Anaconda\envs\uav_llm\python.exe experiments/run_small_experiment.py --config configs/small.yaml --output-dir results/small_torch
D:\Anaconda\envs\uav_llm\python.exe experiments/run_small_experiment.py --config configs/medium_lite.yaml --output-dir results/medium_lite_torch
```

## Native ns-3 Data

The repository now includes a native ns-3 trace generator and replay path:

- ns-3 scratch program: `ns3/scratch/uav-gwm-dataset.cc`
- batch runner: `ns3/run_uav_gwm_dataset.sh`
- replay config: `configs/ns3_native_true_graph_aux_high_3seed.yaml`
- trace validator: `data/validate_ns3_trace.py`

See `docs/ns3_native_data_pipeline.md` for the end-to-end workflow.

Expected outputs:

- `results/small/prediction_metrics.csv`
- `results/small/routing_metrics.csv`
- `results/small/all_runs.csv`
- `results/small/summary_table.csv`
- `results/small/pdr_vs_speed.png`
- `results/small/avg_delay_vs_speed.png`
- `results/small/route_breaks_vs_speed.png`
- `results/small/world_model.pt` or `results/small/world_model.pkl`

## Notes

This is intentionally not a full paper-grade simulator. The goal is to verify
that the data loop, metric logging, baseline comparison, and model-conditioned
next-hop selection run end to end before expanding to medium-scale experiments
and richer graph neural networks.
