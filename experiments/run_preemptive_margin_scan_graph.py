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


MARGINS = [0.50, 0.75, 1.00, 1.25]


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _predict_samples(model, samples, use_graph_encoder):
    if use_graph_encoder:
        return model.predict_numpy(
            {
                "x": samples["x"],
                "node_x": samples["node_x"],
                "adj": samples["adj"],
                "path_mask": samples["path_mask"],
                "anchors": samples["anchors"],
            }
        )
    return model.predict_numpy(samples["x"])


def build_model_bundle(config, seeds, history_window, output_dir):
    train_config = deepcopy(config)
    train_time = config.get("world_model", {}).get("train_simulation_time")
    train_config["simulation_time"] = int(train_time) if train_time is not None else min(
        260, int(config["simulation_time"]) + 80
    )
    samples = generate_world_model_samples(train_config, seeds, history_window=history_window)
    target_names = list(samples.get("target_names", []))
    target_indices = {name: idx for idx, name in enumerate(target_names)}
    ranking_target_index = int(config["world_model"].get("ranking_target_index", target_indices.get("switch_gain", 0)))
    ensemble_size = int(config["world_model"].get("ensemble_size", 1))
    models = []
    metrics_rows = []
    for model_idx in range(ensemble_size):
        model, metrics = train_world_model(
            samples,
            hidden_dim=int(config["world_model"]["hidden_dim"]),
            lr=float(config["world_model"]["lr"]),
            epochs=int(config["world_model"]["epochs"]),
            seed=int(config["seed"]) + model_idx,
            ranking_loss_weight=float(config["world_model"].get("ranking_loss_weight", 0.0)),
            ranking_margin=float(config["world_model"].get("ranking_margin", 0.05)),
            ranking_target_index=ranking_target_index,
        )
        metrics["ensemble_member"] = model_idx
        models.append(model)
        metrics_rows.append(metrics)

    use_graph_encoder = all(k in samples for k in ("node_x", "adj", "path_mask", "anchors"))
    if use_graph_encoder:
        sequence_predict_fns = [
            make_graph_sequence_predict_fn(model, history_window, samples["x"].shape[-1]) for model in models
        ]
    else:
        predict_fns = [make_predict_fn(model, history_window, samples["x"].shape[-1]) for model in models]
        sequence_predict_fns = [make_sequence_predict_fn(model, history_window, samples["x"].shape[-1]) for model in models]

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
        member_preds = np.asarray([_predict_samples(model, samples, use_graph_encoder) for model in models], dtype=float)
        mean_pred = member_preds.mean(axis=0)
        uncertainty = member_preds[:, :, 0].std(axis=0) if len(member_preds) > 1 else np.zeros(len(mean_pred))
        gain_idx = target_indices.get("switch_gain", 0)
        break_idx = target_indices.get("link_break", 1)
        delay_idx = target_indices.get("delay_proxy", 2)
        pdr_idx = target_indices.get("pdr_proxy", 3)
        queue_idx = target_indices.get("queue_proxy", 4)
        calibration_pred = np.column_stack(
            [
                mean_pred[:, gain_idx],
                mean_pred[:, break_idx],
                mean_pred[:, delay_idx],
                mean_pred[:, pdr_idx],
                mean_pred[:, queue_idx],
                uncertainty,
            ]
        )
        confidence_calibrator, calibration_metrics, calibration_table = fit_confidence_calibrator(
            calibration_pred,
            samples.get("switch_gain", samples["y"][:, 0]),
            seed=int(config["seed"]),
        )
        pd.DataFrame(calibration_table).to_csv(output_dir / "confidence_calibration_training.csv", index=False)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(output_dir / "prediction_metrics_members.csv", index=False)
    mean_metrics = dict(metrics_df.mean(numeric_only=True))
    mean_metrics["model"] = metrics_rows[0]["model"]
    mean_metrics["ensemble_size"] = ensemble_size
    mean_metrics["target_mode"] = config.get("world_model", {}).get("target_mode", "absolute_utility")
    mean_metrics.update(calibration_metrics)
    pd.DataFrame([mean_metrics]).to_csv(output_dir / "prediction_metrics.csv", index=False)

    return {
        "feature_fn": candidate_graph_feature if use_graph_encoder else candidate_feature,
        "predict_fn": ensemble_predict,
        "sequence_predict_fn": ensemble_sequence_predict,
        "confidence_calibrator": confidence_calibrator,
        "target_indices": target_indices,
        "utility_score_weight": float(config.get("world_model", {}).get("utility_score_weight", 1.0)),
        "switch_gain_score_weight": float(
            config.get("world_model", {}).get(
                "switch_gain_score_weight", 0.5 if "utility" in target_indices and "switch_gain" in target_indices else 0.0
            )
        ),
    }


def run(config_path, output_dir, margins=None):
    config = load_config(config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(config["seed"]) + i for i in range(int(config["num_seeds"]))]
    history_window = int(config["routing"]["history_window"])
    model_bundle = build_model_bundle(config, seeds, history_window, output_dir)

    rows = []
    decision_rows = []
    margins = [float(m) for m in (margins or MARGINS)]
    for margin in margins:
        for seed in seeds:
            scenario_config = deepcopy(config)
            scenario_config["mobility"]["speed_min"] = 16
            scenario_config["mobility"]["speed_max"] = 28
            params = scenario_config.setdefault("routing", {}).setdefault("gwm_params", {})
            params["preemptive_margin"] = float(margin)
            env = RoutingEnv(scenario_config, seed)
            metrics = env.run("gwm_routing", model_bundle)
            metrics.update({"speed_label": "high", "preemptive_margin": margin})
            rows.append(metrics)
            for decision in env.gwm_decisions:
                decision_rows.append({**decision, "seed": seed, "preemptive_margin": margin, "speed_label": "high"})
            pd.DataFrame(rows).to_csv(output_dir / "preemptive_margin_runs_partial.csv", index=False)
            if decision_rows:
                pd.DataFrame(decision_rows).to_csv(output_dir / "preemptive_margin_decisions_partial.csv", index=False)
            print(
                f"margin={margin:.2f} seed={seed} pdr={metrics['pdr']:.3f} "
                f"breaks={metrics['route_breaks']} switches={metrics['preemptive_switches']}"
            )

    runs = pd.DataFrame(rows)
    runs.to_csv(output_dir / "preemptive_margin_runs.csv", index=False)
    summary = (
        runs.groupby("preemptive_margin", as_index=False)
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
    summary.to_csv(output_dir / "preemptive_margin_summary.csv", index=False)
    if decision_rows:
        decisions = pd.DataFrame(decision_rows)
        decisions.to_csv(output_dir / "preemptive_margin_decisions.csv", index=False)
        switches = decisions[decisions.get("fallback_reason", "").eq("preemptive_switch")].copy()
        if len(switches):
            switches["score_gain_bin"] = pd.qcut(switches["preemptive_score_gain"], 5, duplicates="drop")
            switch_bins = (
                switches.groupby(["preemptive_margin", "score_gain_bin"], observed=True)
                .agg(
                    switches=("chosen", "size"),
                    future_pdr_gain=("future_pdr_gain", "mean"),
                    future_break_reduction=("future_break_reduction", "mean"),
                    future_utility_gain=("future_utility_gain", "mean"),
                    avoided_future_break=("avoided_future_break", "mean"),
                )
                .reset_index()
            )
            switch_bins.to_csv(output_dir / "preemptive_margin_switch_bins.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/true_graph_aux_switch_gain_trainrich_high_10seed_logswitch.yaml")
    parser.add_argument("--output-dir", default="results/preemptive_margin_scan_graph")
    parser.add_argument("--margins", nargs="*", type=float, default=None)
    args = parser.parse_args()
    run(args.config, args.output_dir, args.margins)


if __name__ == "__main__":
    main()
