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


COMBOS = [
    ("loose", 0.03, 0.20, 0.55),
    ("medium", 0.10, 0.55, 0.35),
    ("strict", 0.20, 0.65, 0.25),
    ("very_strict", 0.30, 0.80, 0.15),
    ("utility_margin", 0.35, 0.00, 1.00),
    ("risk_filter", 0.05, 0.80, 0.15),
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
    for label, margin, pdr_min, break_max in COMBOS:
        for seed in seeds:
            scenario_config = deepcopy(config)
            scenario_config["mobility"]["speed_min"] = 8
            scenario_config["mobility"]["speed_max"] = 16
            scenario_config.setdefault("routing", {})["gwm_params"] = {
                "confidence_margin": margin,
                "confidence_pdr_min": pdr_min,
                "confidence_break_max": break_max,
            }
            env = RoutingEnv(scenario_config, seed)
            metrics = env.run("gwm_routing", model_bundle)
            metrics.update(
                {
                    "gate": label,
                    "confidence_margin": margin,
                    "confidence_pdr_min": pdr_min,
                    "confidence_break_max": break_max,
                    "speed_label": "medium",
                    "speed_order": 1,
                }
            )
            rows.append(metrics)
            for decision in env.gwm_decisions:
                decision_rows.append({**decision, "gate": label, "seed": seed, "speed_label": "medium"})
            print(
                f"gate={label:7s} seed={seed} pdr={metrics['pdr']:.3f} "
                f"delay={metrics['avg_delay']:.4f} breaks={metrics['route_breaks']}"
            )

    all_runs = pd.DataFrame(rows)
    all_runs.to_csv(output_dir / "confidence_scan_runs.csv", index=False)
    summary = (
        all_runs.groupby("gate", as_index=False)
        .agg(
            pdr_mean=("pdr", "mean"),
            delay_mean=("avg_delay", "mean"),
            route_breaks_mean=("route_breaks", "mean"),
            overhead_mean=("routing_overhead", "mean"),
            queue_mean=("avg_queue", "mean"),
        )
        .sort_values("pdr_mean", ascending=False)
    )
    summary.to_csv(output_dir / "confidence_scan_summary.csv", index=False)
    if decision_rows:
        decisions = pd.DataFrame(decision_rows)
        decisions.to_csv(output_dir / "confidence_scan_decisions.csv", index=False)
        decision_summary = (
            decisions.groupby("gate", as_index=False)
            .agg(
                decisions=("chosen", "count"),
                fallback_rate=("used_fallback", "mean"),
                confidence_pass_rate=("confidence_passed", "mean"),
                mean_margin_shortest=("margin_to_shortest", "mean"),
                mean_margin_lifetime=("margin_to_lifetime", "mean"),
                pdr_pred_mean=("pdr_pred", "mean"),
                pdr_pred_p10=("pdr_pred", lambda s: s.quantile(0.10)),
                pdr_pred_p50=("pdr_pred", "median"),
                break_pred_mean=("break_pred", "mean"),
                break_pred_p50=("break_pred", "median"),
                break_pred_p90=("break_pred", lambda s: s.quantile(0.90)),
            )
        )
        decision_summary.to_csv(output_dir / "confidence_scan_decision_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/medium_lite_ablation.yaml")
    parser.add_argument("--output-dir", default="results/confidence_scan_medium")
    args = parser.parse_args()
    run(args.config, args.output_dir)


if __name__ == "__main__":
    main()
