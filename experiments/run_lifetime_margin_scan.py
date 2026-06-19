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


MARGINS = [0.0, 0.03, 0.06, 0.08, 0.12]
SPEEDS = [
    ("low", 0, 3, 8),
    ("medium", 1, 8, 16),
    ("high", 2, 16, 28),
]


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
    decision_rows = []
    for margin in MARGINS:
        for speed_label, speed_order, speed_min, speed_max in SPEEDS:
            for seed in seeds:
                scenario_config = deepcopy(config)
                scenario_config["mobility"]["speed_min"] = speed_min
                scenario_config["mobility"]["speed_max"] = speed_max
                params = scenario_config.setdefault("routing", {}).setdefault("gwm_params", {})
                params.update(
                    {
                        "confidence_margin": 0.20,
                        "confidence_pdr_min": 0.65,
                        "confidence_break_max": 0.25,
                        "preferred_anchor": "lifetime",
                        "lifetime_preference_margin": margin,
                    }
                )
                env = RoutingEnv(scenario_config, seed)
                metrics = env.run("gwm_routing", model_bundle)
                metrics.update(
                    {
                        "margin": margin,
                        "speed_label": speed_label,
                        "speed_order": speed_order,
                    }
                )
                rows.append(metrics)
                for decision in env.gwm_decisions:
                    decision_rows.append(
                        {
                            **decision,
                            "margin": margin,
                            "seed": seed,
                            "speed_label": speed_label,
                            "speed_order": speed_order,
                        }
                    )
                print(
                    f"margin={margin:.2f} {speed_label:6s} seed={seed} "
                    f"pdr={metrics['pdr']:.3f} breaks={metrics['route_breaks']}"
                )

    all_runs = pd.DataFrame(rows)
    all_runs.to_csv(output_dir / "lifetime_margin_runs.csv", index=False)
    summary = (
        all_runs.groupby(["margin", "speed_label", "speed_order"], as_index=False)
        .agg(
            pdr_mean=("pdr", "mean"),
            delay_mean=("avg_delay", "mean"),
            route_breaks_mean=("route_breaks", "mean"),
            overhead_mean=("routing_overhead", "mean"),
        )
        .sort_values(["speed_order", "margin"])
    )
    summary.to_csv(output_dir / "lifetime_margin_summary.csv", index=False)

    if decision_rows:
        decisions = pd.DataFrame(decision_rows)
        decisions.to_csv(output_dir / "lifetime_margin_decisions.csv", index=False)
        decisions["chosen_lifetime"] = decisions["chosen"] == decisions["lifetime_anchor"]
        decision_summary = (
            decisions.groupby(["margin", "speed_label", "speed_order"], as_index=False)
            .agg(
                decisions=("chosen", "count"),
                fallback_rate=("used_fallback", "mean"),
                chosen_lifetime_rate=("chosen_lifetime", "mean"),
                pdr_pred_mean=("pdr_pred", "mean"),
                break_pred_mean=("break_pred", "mean"),
            )
            .sort_values(["speed_order", "margin"])
        )
        decision_summary.to_csv(output_dir / "lifetime_margin_decision_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/medium_lite_ablation.yaml")
    parser.add_argument("--output-dir", default="results/lifetime_margin_scan")
    args = parser.parse_args()
    run(args.config, args.output_dir)


if __name__ == "__main__":
    main()
