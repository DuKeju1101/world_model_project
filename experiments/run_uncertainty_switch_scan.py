import argparse
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.generate_dataset import candidate_feature, candidate_graph_feature, generate_world_model_samples
from models.confidence_calibrator import fit_confidence_calibrator
from models.temporal_world_model import (
    make_graph_sequence_predict_fn,
    make_predict_fn,
    make_sequence_predict_fn,
    train_world_model,
)
from simulator.routing_env import RoutingEnv


UNCERTAINTY_MAX = [0.06, 0.08, 0.35]
PENALTIES = [0.0, 0.15]


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model_bundle(config, seeds, history_window):
    train_config = deepcopy(config)
    train_time = config.get("world_model", {}).get("train_simulation_time")
    train_config["simulation_time"] = int(train_time) if train_time is not None else min(
        260, int(config["simulation_time"]) + 80
    )
    samples = generate_world_model_samples(train_config, seeds, history_window=history_window)
    ensemble_size = int(config["world_model"].get("ensemble_size", 1))
    models = []
    metrics_rows = []
    for model_idx in range(ensemble_size):
        model, pred_metrics = train_world_model(
            samples,
            hidden_dim=int(config["world_model"]["hidden_dim"]),
            lr=float(config["world_model"]["lr"]),
            epochs=int(config["world_model"]["epochs"]),
            seed=int(config["seed"]) + model_idx,
            ranking_loss_weight=float(config["world_model"].get("ranking_loss_weight", 0.0)),
            ranking_margin=float(config["world_model"].get("ranking_margin", 0.05)),
        )
        pred_metrics["ensemble_member"] = model_idx
        models.append(model)
        metrics_rows.append(pred_metrics)

    use_graph_encoder = all(k in samples for k in ("node_x", "adj", "path_mask", "anchors"))
    member_preds = []
    if use_graph_encoder:
        sequence_predict_fns = [
            make_graph_sequence_predict_fn(model, history_window, samples["x"].shape[-1]) for model in models
        ]
        for model in models:
            member_preds.append(
                model.predict_numpy(
                    {
                        "x": samples["x"],
                        "node_x": samples["node_x"],
                        "adj": samples["adj"],
                        "path_mask": samples["path_mask"],
                        "anchors": samples["anchors"],
                    }
                )
            )
    else:
        predict_fns = [make_predict_fn(model, history_window, samples["x"].shape[-1]) for model in models]
        sequence_predict_fns = [make_sequence_predict_fn(model, history_window, samples["x"].shape[-1]) for model in models]
        member_preds = [model.predict_numpy(samples["x"]) for model in models]

    def ensemble_sequence_predict(sequence):
        preds = [fn(sequence) for fn in sequence_predict_fns]
        arr = np.asarray(preds, dtype=float)
        mean = arr.mean(axis=0)
        uncertainty = arr[:, 0].std() if len(arr) > 1 else 0.0
        return np.concatenate([mean, [uncertainty]])

    def ensemble_predict(feature):
        if use_graph_encoder:
            return ensemble_sequence_predict([feature])
        preds = [fn(feature) for fn in predict_fns]
        arr = np.asarray(preds, dtype=float)
        mean = arr.mean(axis=0)
        uncertainty = arr[:, 0].std() if len(arr) > 1 else 0.0
        return np.concatenate([mean, [uncertainty]])

    confidence_calibrator = None
    calibration_metrics = {}
    if bool(config.get("world_model", {}).get("calibrate_uncertainty", False)):
        pred_arr = np.asarray(member_preds, dtype=float)
        mean_pred = pred_arr.mean(axis=0)
        uncertainty = pred_arr[:, :, 0].std(axis=0) if len(pred_arr) > 1 else np.zeros(len(mean_pred))
        calibration_pred = np.column_stack([mean_pred, uncertainty])
        confidence_calibrator, calibration_metrics, _table = fit_confidence_calibrator(
            calibration_pred,
            samples.get("switch_gain", samples["y"][:, 0]),
            seed=int(config["seed"]),
        )

    return (
        {
            "feature_fn": candidate_graph_feature if use_graph_encoder else candidate_feature,
            "predict_fn": ensemble_predict,
            "sequence_predict_fn": ensemble_sequence_predict,
            "confidence_calibrator": confidence_calibrator,
        },
        pd.DataFrame(metrics_rows),
        calibration_metrics,
    )


def run(config_path, output_dir):
    config = load_config(config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(config["seed"]) + i for i in range(int(config["num_seeds"]))]
    history_window = int(config["routing"]["history_window"])
    model_bundle, metrics, calibration_metrics = build_model_bundle(config, seeds, history_window)
    metrics.to_csv(output_dir / "prediction_metrics_members.csv", index=False)
    mean_metrics = dict(metrics.mean(numeric_only=True))
    mean_metrics["model"] = metrics.iloc[0]["model"]
    mean_metrics["ensemble_size"] = int(config["world_model"].get("ensemble_size", 1))
    mean_metrics.update(calibration_metrics)
    pd.DataFrame([mean_metrics]).to_csv(output_dir / "prediction_metrics.csv", index=False)

    rows = []
    decision_rows = []
    for uncertainty_max in UNCERTAINTY_MAX:
        for penalty in PENALTIES:
            for seed in seeds:
                scenario_config = deepcopy(config)
                scenario_config["mobility"]["speed_min"] = 16
                scenario_config["mobility"]["speed_max"] = 28
                params = scenario_config.setdefault("routing", {}).setdefault("gwm_params", {})
                params["confidence_uncertainty_max"] = float(uncertainty_max)
                params["uncertainty_penalty"] = float(penalty)
                env = RoutingEnv(scenario_config, seed)
                run_metrics = env.run("gwm_routing", model_bundle)
                run_metrics.update(
                    {
                        "speed_label": "high",
                        "uncertainty_max": uncertainty_max,
                        "uncertainty_penalty": penalty,
                    }
                )
                rows.append(run_metrics)
                for decision in env.gwm_decisions:
                    decision_rows.append(
                        {
                            **decision,
                            "seed": seed,
                            "uncertainty_max": uncertainty_max,
                            "uncertainty_penalty": penalty,
                        }
                    )
                print(
                    f"umax={uncertainty_max:.2f} penalty={penalty:.2f} seed={seed} "
                    f"pdr={run_metrics['pdr']:.3f} breaks={run_metrics['route_breaks']} "
                    f"switches={run_metrics['preemptive_switches']}"
                )

    runs = pd.DataFrame(rows)
    runs.to_csv(output_dir / "uncertainty_switch_runs.csv", index=False)
    summary = (
        runs.groupby(["uncertainty_max", "uncertainty_penalty"], as_index=False)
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
    summary.to_csv(output_dir / "uncertainty_switch_summary.csv", index=False)
    if decision_rows:
        decisions = pd.DataFrame(decision_rows)
        decisions.to_csv(output_dir / "uncertainty_switch_decisions.csv", index=False)
        decision_summary = (
            decisions.groupby(["uncertainty_max", "uncertainty_penalty"], as_index=False)
            .agg(
                decisions=("chosen", "count"),
                fallback_rate=("used_fallback", "mean"),
                confidence_pass_rate=("confidence_passed", "mean"),
                uncertainty_mean=("uncertainty", "mean"),
                uncertainty_p90=("uncertainty", lambda s: s.quantile(0.90)),
                margin_shortest_mean=("margin_to_shortest", "mean"),
                margin_lifetime_mean=("margin_to_lifetime", "mean"),
            )
        )
        decision_summary.to_csv(output_dir / "uncertainty_switch_decision_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/medium_lite_true_graph_rank_uncertain_5seed.yaml")
    parser.add_argument("--output-dir", default="results/uncertainty_switch_scan")
    args = parser.parse_args()
    run(args.config, args.output_dir)


if __name__ == "__main__":
    main()
