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


MARGINS = [0.15, 0.25, 0.35, 0.50]
MIN_SPEEDS = [14.0, 16.0, 18.0]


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
    train_time = config.get("world_model", {}).get("train_simulation_time")
    train_config["simulation_time"] = int(train_time) if train_time is not None else min(260, int(config["simulation_time"]) + 80)
    samples = generate_world_model_samples(train_config, seeds, history_window=history_window)
    model, pred_metrics = train_world_model(
        samples,
        hidden_dim=int(config["world_model"]["hidden_dim"]),
        lr=float(config["world_model"]["lr"]),
        epochs=int(config["world_model"]["epochs"]),
        seed=int(config["seed"]),
        ranking_loss_weight=float(config["world_model"].get("ranking_loss_weight", 0.0)),
        ranking_margin=float(config["world_model"].get("ranking_margin", 0.05)),
    )
    pd.DataFrame([pred_metrics]).to_csv(output_dir / "prediction_metrics.csv", index=False)
    model_bundle = {
        "feature_fn": candidate_feature,
        "predict_fn": make_predict_fn(model, history_window, samples["x"].shape[-1]),
        "sequence_predict_fn": make_sequence_predict_fn(model, history_window, samples["x"].shape[-1]),
    }

    rows = []
    decision_rows = []
    for margin in MARGINS:
        for min_speed in MIN_SPEEDS:
            for seed in seeds:
                scenario_config = deepcopy(config)
                scenario_config["mobility"]["speed_min"] = 16
                scenario_config["mobility"]["speed_max"] = 28
                params = scenario_config.setdefault("routing", {}).setdefault("gwm_params", {})
                params.update(
                    {
                        "preemptive_switch": True,
                        "preemptive_margin": margin,
                        "preemptive_min_avg_speed": min_speed,
                    }
                )
                env = RoutingEnv(scenario_config, seed)
                metrics = env.run("gwm_routing", model_bundle)
                metrics.update({"margin": margin, "min_avg_speed": min_speed, "speed_label": "high"})
                rows.append(metrics)
                for decision in env.gwm_decisions:
                    decision_rows.append({**decision, "margin": margin, "min_avg_speed": min_speed, "seed": seed})
                print(
                    f"margin={margin:.2f} min_speed={min_speed:.1f} seed={seed} "
                    f"pdr={metrics['pdr']:.3f} breaks={metrics['route_breaks']} "
                    f"switches={metrics['preemptive_switches']}"
                )

    runs = pd.DataFrame(rows)
    runs.to_csv(output_dir / "preemptive_scan_runs.csv", index=False)
    summary = (
        runs.groupby(["margin", "min_avg_speed"], as_index=False)
        .agg(
            pdr_mean=("pdr", "mean"),
            delay_mean=("avg_delay", "mean"),
            route_breaks_mean=("route_breaks", "mean"),
            overhead_mean=("routing_overhead", "mean"),
            switches_mean=("preemptive_switches", "mean"),
            checks_mean=("preemptive_checks", "mean"),
        )
        .sort_values(["pdr_mean", "route_breaks_mean"], ascending=[False, True])
    )
    summary.to_csv(output_dir / "preemptive_scan_summary.csv", index=False)
    if decision_rows:
        pd.DataFrame(decision_rows).to_csv(output_dir / "preemptive_scan_decisions.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/medium_lite_preemptive_high_only_5seed.yaml")
    parser.add_argument("--output-dir", default="results/preemptive_scan_medium_5seed")
    args = parser.parse_args()
    run(args.config, args.output_dir)


if __name__ == "__main__":
    main()
