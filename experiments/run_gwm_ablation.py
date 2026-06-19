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
from models.temporal_world_model import make_predict_fn, make_sequence_predict_fn, train_world_model
from simulator.routing_env import RoutingEnv


ABLATIONS = {
    "full": {},
    "no_pdr": {"no_pdr": True},
    "no_link_break": {"no_link_break": True},
    "no_delay": {"no_delay": True},
    "no_anchor": {"no_anchor": True, "no_anchor_fallback": True},
    "no_risk_gate": {"no_risk_gate": True},
}


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run(config_path, output_dir):
    config = load_config(config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(config["seed"]) + i for i in range(int(config["num_seeds"]))]
    history_window = int(config["routing"]["history_window"])

    train_config = deepcopy(config)
    train_config["simulation_time"] = min(260, int(config["simulation_time"]) + 80)
    samples = generate_world_model_samples(train_config, seeds, history_window=history_window)
    model, pred_metrics = train_world_model(
        samples,
        hidden_dim=int(config["world_model"]["hidden_dim"]),
        lr=float(config["world_model"]["lr"]),
        epochs=int(config["world_model"]["epochs"]),
        seed=int(config["seed"]),
    )
    pd.DataFrame([pred_metrics]).to_csv(output_dir / "prediction_metrics.csv", index=False)
    model_bundle = {
        "feature_fn": candidate_feature,
        "predict_fn": make_predict_fn(model, history_window, samples["x"].shape[-1]),
        "sequence_predict_fn": make_sequence_predict_fn(model, history_window, samples["x"].shape[-1]),
    }

    rows = []
    for name, ablation in ABLATIONS.items():
        for seed in seeds:
            scenario_config = deepcopy(config)
            scenario_config["mobility"]["speed_min"] = 8
            scenario_config["mobility"]["speed_max"] = 16
            scenario_config.setdefault("routing", {})["gwm_ablation"] = ablation
            env = RoutingEnv(scenario_config, seed)
            metrics = env.run("gwm_routing", model_bundle)
            metrics.update({"ablation": name, "speed_label": "medium", "speed_order": 1})
            rows.append(metrics)
            print(
                f"ablation={name:14s} seed={seed} "
                f"pdr={metrics['pdr']:.3f} delay={metrics['avg_delay']:.4f} breaks={metrics['route_breaks']}"
            )

    all_runs = pd.DataFrame(rows)
    all_runs.to_csv(output_dir / "ablation_runs.csv", index=False)
    summary = (
        all_runs.groupby("ablation", as_index=False)
        .agg(
            pdr_mean=("pdr", "mean"),
            delay_mean=("avg_delay", "mean"),
            route_breaks_mean=("route_breaks", "mean"),
            overhead_mean=("routing_overhead", "mean"),
            queue_mean=("avg_queue", "mean"),
        )
        .sort_values("ablation")
    )
    summary.to_csv(output_dir / "ablation_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/medium_lite.yaml")
    parser.add_argument("--output-dir", default="results/gwm_ablation")
    args = parser.parse_args()
    run(args.config, args.output_dir)


if __name__ == "__main__":
    main()
