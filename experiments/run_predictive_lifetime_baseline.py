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


def run(config_path, output_dir, routers=None):
    config = load_config(config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(config["seed"]) + i for i in range(int(config["num_seeds"]))]
    routers = routers or ["shortest_path", "link_lifetime", "predictive_lifetime"]
    rows = []
    decision_rows = []
    for router in routers:
        for seed in seeds:
            scenario_config = deepcopy(config)
            if router == "predictive_lifetime":
                params = scenario_config.setdefault("routing", {}).setdefault("gwm_params", {})
                params.setdefault("lifetime_preemptive_switch", True)
                params.setdefault("lifetime_preemptive_interval", 1)
                params.setdefault("lifetime_preemptive_current_max", 5.0)
                params.setdefault("lifetime_preemptive_margin", 3.0)
            env = RoutingEnv(scenario_config, seed)
            metrics = env.run(router)
            metrics.update({"router": router})
            rows.append(metrics)
            for decision in env.gwm_decisions:
                decision_rows.append({**decision, "seed": seed, "router": router})
            pd.DataFrame(rows).to_csv(output_dir / "predictive_lifetime_runs_partial.csv", index=False)
            if decision_rows:
                pd.DataFrame(decision_rows).to_csv(output_dir / "predictive_lifetime_decisions_partial.csv", index=False)
            print(
                f"router={router:20s} seed={seed} pdr={metrics['pdr']:.3f} "
                f"breaks={metrics['route_breaks']} switches={metrics['preemptive_switches']}"
            )
    runs = pd.DataFrame(rows)
    runs.to_csv(output_dir / "predictive_lifetime_runs.csv", index=False)
    summary = (
        runs.groupby("router", as_index=False)
        .agg(
            pdr=("pdr", "mean"),
            delay=("avg_delay", "mean"),
            breaks=("route_breaks", "mean"),
            overhead=("routing_overhead", "mean"),
            switches=("preemptive_switches", "mean"),
        )
        .sort_values("pdr", ascending=False)
    )
    summary.to_csv(output_dir / "predictive_lifetime_summary.csv", index=False)
    if decision_rows:
        pd.DataFrame(decision_rows).to_csv(output_dir / "predictive_lifetime_decisions.csv", index=False)
    return output_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ns3_native_calibrated_preemptive_decision_gwm_10seed_fast.yaml")
    parser.add_argument("--output-dir", default="results/predictive_lifetime_baseline")
    parser.add_argument("--routers", nargs="*", default=None)
    args = parser.parse_args()
    run(args.config, args.output_dir, args.routers)


if __name__ == "__main__":
    main()
