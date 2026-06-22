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


def ci95(series):
    values = pd.Series(series).dropna()
    if len(values) <= 1:
        return 0.0
    return 1.96 * values.std(ddof=1) / (len(values) ** 0.5)


def run(config_path, output_dir, scenario, routers, eval_seeds):
    config = load_config(config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for router in routers:
        for seed in eval_seeds:
            env = RoutingEnv(deepcopy(config), int(seed))
            metrics = env.run(router)
            metrics.update({"method": router, "scenario": scenario})
            rows.append(metrics)
            pd.DataFrame(rows).to_csv(output_dir / "traditional_runs_partial.csv", index=False)
            print(
                f"scenario={scenario:14s} router={router:14s} seed={seed} "
                f"pdr={metrics['pdr']:.3f} breaks={metrics['route_breaks']} overhead={metrics['routing_overhead']}"
            )
    runs = pd.DataFrame(rows)
    runs.to_csv(output_dir / "traditional_runs.csv", index=False)
    summary = (
        runs.groupby(["scenario", "method"], as_index=False)
        .agg(
            pdr=("pdr", "mean"),
            pdr_ci95_half=("pdr", ci95),
            delay=("avg_delay", "mean"),
            breaks=("route_breaks", "mean"),
            overhead=("routing_overhead", "mean"),
            switches=("preemptive_switches", "mean"),
            n=("seed", "nunique"),
        )
        .sort_values(["scenario", "pdr"], ascending=[True, False])
    )
    summary.to_csv(output_dir / "traditional_summary.csv", index=False)
    return output_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument(
        "--routers",
        nargs="+",
        default=["cached_shortest", "per_packet_shortest", "greedy_geographic", "link_lifetime"],
    )
    parser.add_argument("--eval-seeds", nargs="+", type=int, required=True)
    args = parser.parse_args()
    run(args.config, args.output_dir, args.scenario, args.routers, args.eval_seeds)


if __name__ == "__main__":
    main()
