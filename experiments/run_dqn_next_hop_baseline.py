import argparse
import sys
from copy import deepcopy
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.generate_dataset import candidate_feature, generate_world_model_samples
from models.dqn_next_hop import train_mlp_value_regressor
from simulator.routing_env import RoutingEnv


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_dqn_bundle(config, train_seeds, history_window, output_dir):
    train_config = deepcopy(config)
    wm = train_config.setdefault("world_model", {})
    wm["use_graph_encoder"] = False
    wm["feature_mode"] = wm.get("feature_mode", "simple")
    if "train_simulation_time" in wm:
        train_config["simulation_time"] = int(wm["train_simulation_time"])
    samples = generate_world_model_samples(train_config, train_seeds, history_window=history_window)
    hidden_dim = int(wm.get("dqn_hidden_dim", wm.get("hidden_dim", 128)))
    epochs = int(wm.get("dqn_epochs", max(wm.get("epochs", 20) * 4, 80)))
    target = str(wm.get("dqn_target", "utility"))
    q_model, metrics = train_mlp_value_regressor(
        samples,
        hidden_dim=hidden_dim,
        lr=float(wm.get("lr", 1e-3)),
        epochs=epochs,
        seed=int(config["seed"]),
        target=target,
    )
    pd.DataFrame([metrics]).to_csv(output_dir / "dqn_training_metrics.csv", index=False)
    return {
        "q_model": q_model,
        "feature_fn": candidate_feature,
        "metrics": metrics,
    }


def summarize_with_ci(runs):
    rows = []
    for router, group in runs.groupby("router"):
        row = {
            "router": router,
            "pdr": group["pdr"].mean(),
            "delay": group["avg_delay"].mean(),
            "breaks": group["route_breaks"].mean(),
            "overhead": group["routing_overhead"].mean(),
            "switches": group["preemptive_switches"].mean(),
            "n": len(group),
        }
        if len(group) > 1:
            sem = group["pdr"].std(ddof=1) / (len(group) ** 0.5)
            row["pdr_ci95_half"] = 1.96 * sem
        else:
            row["pdr_ci95_half"] = 0.0
        rows.append(row)
    return pd.DataFrame(rows).sort_values("pdr", ascending=False)


def run(config_path, output_dir, train_seeds=None, eval_seeds=None, routers=None):
    config = load_config(config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(config["seed"]) + i for i in range(int(config["num_seeds"]))]
    train_seeds = [int(seed) for seed in (train_seeds or seeds)]
    eval_seeds = [int(seed) for seed in (eval_seeds or seeds)]
    routers = routers or ["shortest_path", "link_lifetime", "dqn_next_hop"]
    history_window = int(config["routing"]["history_window"])
    bundle = build_dqn_bundle(config, train_seeds, history_window, output_dir)
    print("dqn training metrics:", bundle["metrics"])

    rows = []
    for router in routers:
        for seed in eval_seeds:
            env = RoutingEnv(deepcopy(config), seed)
            metrics = env.run(router, bundle if router == "dqn_next_hop" else None)
            rows.append(metrics)
            pd.DataFrame(rows).to_csv(output_dir / "dqn_next_hop_runs_partial.csv", index=False)
            print(
                f"router={router:16s} seed={seed} pdr={metrics['pdr']:.3f} "
                f"delay={metrics['avg_delay']:.3f} breaks={metrics['route_breaks']}"
            )
    runs = pd.DataFrame(rows)
    runs.to_csv(output_dir / "dqn_next_hop_runs.csv", index=False)
    summary = summarize_with_ci(runs)
    summary.to_csv(output_dir / "dqn_next_hop_summary.csv", index=False)
    return output_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ns3_native_calibrated_preemptive_decision_gwm_20seed.yaml")
    parser.add_argument("--output-dir", default="results/ns3_native_calibrated_dqn_next_hop")
    parser.add_argument("--train-seeds", nargs="*", type=int, default=None)
    parser.add_argument("--eval-seeds", nargs="*", type=int, default=None)
    parser.add_argument("--routers", nargs="*", default=None)
    args = parser.parse_args()
    run(args.config, args.output_dir, args.train_seeds, args.eval_seeds, args.routers)


if __name__ == "__main__":
    main()
