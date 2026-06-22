import argparse
import sys
from copy import deepcopy
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulator.routing_env import RoutingEnv


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_probe(base_config, cases, seed, simulation_time):
    rows = []
    routers = ["shortest_path", "greedy_geographic", "link_lifetime"]
    for case in cases:
        name, radius, trace_dir = case.split("|", 2)
        cfg = deepcopy(base_config)
        cfg["seed"] = int(seed)
        cfg["num_seeds"] = 1
        cfg["simulation_time"] = int(simulation_time)
        cfg["communication"]["radius"] = float(radius)
        cfg["communication"]["ns3_trace_dir"] = trace_dir
        for router in routers:
            metrics = RoutingEnv(cfg, int(seed)).run(router)
            rows.append(
                {
                    "case": name,
                    "radius": float(radius),
                    "trace_dir": trace_dir,
                    **metrics,
                }
            )
            print(
                f"{name:18s} {router:14s} "
                f"pdr={metrics['pdr']:.3f} delay={metrics['avg_delay']:.4f} breaks={metrics['route_breaks']}"
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", default="configs/ns3_native_balanced_true_graph_aux_3seed.yaml")
    parser.add_argument("--seed", type=int, default=430)
    parser.add_argument("--simulation-time", type=int, default=240)
    parser.add_argument("--case", action="append", required=True, help="name|radius|trace_dir")
    parser.add_argument("--output", default="data/ns3_traces/calibration/baseline_probe.csv")
    args = parser.parse_args()
    base = load_config(args.base_config)
    df = run_probe(base, args.case, args.seed, args.simulation_time)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
