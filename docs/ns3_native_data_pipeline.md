# ns-3 Trace-Driven Data Pipeline

This project replays ns-3-generated mobility and radio-state traces in the
PWM-Route training/evaluation loop. The scratch generator derives per-link PDR,
delay, and contention from radio states with its documented logistic model.
FlowMonitor output is retained for diagnostics but is not consumed by replay.

## 1. Prepare ns-3

Use Linux or WSL. From a shell outside this repository:

```bash
git clone https://gitlab.com/nsnam/ns-3-dev.git
cd ns-3-dev
./ns3 configure --enable-examples --enable-tests
./ns3 build
```

Set the project path and run the generator:

```bash
export PROJECT_ROOT=/mnt/c/Users/35113/Documents/Codex/2026-06-09/files-mentioned-by-the-user-gwm/work/gwm_routing
export NS3_ROOT="$PWD"
bash "$PROJECT_ROOT/ns3/generate_paper_traces.sh"
```

The script copies `ns3/scratch/uav-gwm-dataset.cc` into the ns-3 `scratch`
directory and generates seeds 420--449 for all three scenarios:

```text
data/ns3_traces/calibrated/seed_420/{mobility,links,flow_stats}.csv
data/ns3_traces/high_mobility/seed_420/{mobility,links,flow_stats}.csv
data/ns3_traces/traffic_stress/seed_420/{mobility,links,flow_stats}.csv
data/ns3_traces/<scenario>/seed_421/.../seed_449/...
data/ns3_traces/<scenario>/trace_validation.csv
```

## 2. Validate the Trace

From this repository:

```powershell
D:\Anaconda\envs\uav_llm\python.exe data\validate_ns3_trace.py `
  data\ns3_traces\high\seed_420 `
  data\ns3_traces\high\seed_421 `
  data\ns3_traces\high\seed_422 `
  --output data\ns3_traces\high\trace_validation.csv
```

Check that:

- `mean_density` is not near zero.
- `active_link_pdr_mean` is not too close to 0 or 1.
- `max_time` is at least `train_simulation_time + prediction_horizon`.

## 3. Run PWM-Route on the Traces

```powershell
D:\Anaconda\envs\uav_llm\python.exe experiments\run_small_experiment.py `
  --config configs\ns3_native_calibrated_gwm_direct_utility_no_graph_20seed.yaml `
  --output-dir results\calibrated_20seed `
  --routers shortest_path greedy_geographic link_lifetime gwm_routing
```

Final configurations set `world_model.require_torch: true`, so a broken or
missing Torch installation causes an explicit error instead of an sklearn
fallback. For a no-preemptive ablation, copy the configuration and set:

```yaml
routing:
  gwm_params:
    preemptive_switch: false
```

## Trace Format

`mobility.csv`

```text
time,node,x,y,z,vx,vy,vz
```

`links.csv`

```text
time,src,dst,distance,rxPowerDbm,snrDb,pdr,delay,contention,reachable
```

The Python replay provider uses `mobility.csv` for node positions/velocities and
`links.csv` for adjacency, PDR, link loss, MAC delay, and contention. These
values directly affect GWM labels, candidate features, route break events, and
packet delivery.
