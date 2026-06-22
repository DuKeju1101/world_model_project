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
from experiments.run_small_experiment import _predict_samples
from models.confidence_calibrator import fit_confidence_calibrator
from models.switch_success_classifier import fit_pairwise_switch_success_classifier, fit_switch_success_classifier
from models.temporal_world_model import (
    make_graph_sequence_predict_fn,
    make_predict_fn,
    make_sequence_predict_fn,
    train_world_model,
)
from simulator.routing_env import RoutingEnv


SCAN = [
    {"label": "no_switch_classifier", "no_switch_success": True},
    {"label": "prob_light", "switch_success_score_weight": 0.10, "switch_success_min": 0.35, "switch_success_low_penalty": 0.04},
    {"label": "prob_base", "switch_success_score_weight": 0.20, "switch_success_min": 0.42, "switch_success_low_penalty": 0.08},
    {"label": "prob_strict", "switch_success_score_weight": 0.20, "switch_success_min": 0.50, "switch_success_low_penalty": 0.12},
    {"label": "prob_heavy", "switch_success_score_weight": 0.35, "switch_success_min": 0.42, "switch_success_low_penalty": 0.08},
    {"label": "prob_gate_only", "switch_success_score_weight": 0.00, "switch_success_min": 0.42, "switch_success_low_penalty": 0.10},
    {"label": "prob_reward_only", "switch_success_score_weight": 0.30, "switch_success_min": 0.00, "switch_success_low_penalty": 0.00},
    {"label": "prob_conf_loose", "switch_success_score_weight": 0.20, "switch_success_min": 0.35, "switch_success_low_penalty": 0.04, "confidence_margin": 0.15},
    {"label": "prob_conf_strict", "switch_success_score_weight": 0.20, "switch_success_min": 0.50, "switch_success_low_penalty": 0.15, "confidence_margin": 0.25},
    {"label": "hard_gate_055", "switch_success_score_weight": 0.20, "switch_success_min": 0.42, "switch_success_low_penalty": 0.08, "preemptive_switch_success_min": 0.55},
    {"label": "hard_gate_065", "switch_success_score_weight": 0.20, "switch_success_min": 0.42, "switch_success_low_penalty": 0.08, "preemptive_switch_success_min": 0.65},
    {"label": "hard_gate_reward", "switch_success_score_weight": 0.30, "switch_success_min": 0.00, "switch_success_low_penalty": 0.00, "preemptive_switch_success_min": 0.55},
    {"label": "pair_light", "switch_success_min": 0.0, "switch_success_low_penalty": 0.0, "pairwise_switch_success_score_weight": 0.10, "pairwise_switch_success_min": 0.35, "pairwise_switch_success_low_penalty": 0.04},
    {"label": "pair_base", "switch_success_min": 0.0, "switch_success_low_penalty": 0.0, "pairwise_switch_success_score_weight": 0.20, "pairwise_switch_success_min": 0.42, "pairwise_switch_success_low_penalty": 0.08},
    {"label": "pair_strict", "switch_success_min": 0.0, "switch_success_low_penalty": 0.0, "pairwise_switch_success_score_weight": 0.25, "pairwise_switch_success_min": 0.50, "pairwise_switch_success_low_penalty": 0.12},
    {"label": "pair_only", "switch_success_score_weight": 0.0, "switch_success_min": 0.0, "switch_success_low_penalty": 0.0, "pairwise_switch_success_score_weight": 0.25, "pairwise_switch_success_min": 0.42, "pairwise_switch_success_low_penalty": 0.08},
    {"label": "pair_reward_only", "switch_success_score_weight": 0.0, "switch_success_min": 0.0, "switch_success_low_penalty": 0.0, "pairwise_switch_success_score_weight": 0.25, "pairwise_switch_success_min": 0.0, "pairwise_switch_success_low_penalty": 0.0},
    {"label": "pair_reward_heavy", "switch_success_score_weight": 0.0, "switch_success_min": 0.0, "switch_success_low_penalty": 0.0, "pairwise_switch_success_score_weight": 0.40, "pairwise_switch_success_min": 0.0, "pairwise_switch_success_low_penalty": 0.0},
]


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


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
            temporal=config["world_model"].get("temporal", "gru"),
        )
        metrics["ensemble_member"] = model_idx
        models.append(model)
        metrics_rows.append(metrics)

    if bool(config.get("world_model", {}).get("require_torch", False)):
        backends = {getattr(model, "backend", "unknown") for model in models}
        allowed = {"torch_gru", "torch_attention"}
        if not backends or not backends.issubset(allowed):
            raise RuntimeError(
                "world_model.require_torch=true, but the trained ensemble used "
                f"backend(s) {sorted(backends)}. Repair the Torch installation before running."
            )

    use_graph_encoder = all(k in samples for k in ("node_x", "adj", "path_mask", "anchors"))
    member_preds = np.asarray([_predict_samples(model, samples, use_graph_encoder) for model in models], dtype=float)
    mean_pred = member_preds.mean(axis=0)
    uncertainty = member_preds[:, :, 0].std(axis=0) if len(member_preds) > 1 else np.zeros(len(mean_pred))

    confidence_calibrator = None
    calibration_metrics = {}
    if bool(config.get("world_model", {}).get("calibrate_uncertainty", False)):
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

    switch_pred = np.column_stack([mean_pred, uncertainty])
    switch_success_classifier, switch_metrics, switch_table = fit_switch_success_classifier(
        switch_pred,
        samples["x"][:, -1, :],
        samples.get("switch_gain", samples["y"][:, 0]),
        seed=int(config["seed"]),
    )
    pd.DataFrame(switch_table).to_csv(output_dir / "switch_success_training.csv", index=False)
    pairwise_switch_success_classifier, pairwise_metrics, pairwise_table = fit_pairwise_switch_success_classifier(
        switch_pred,
        samples["x"][:, -1, :],
        samples["group"],
        samples.get("switch_gain", samples["y"][:, 0]),
        anchor_action=samples.get("anchor_x"),
        is_best_anchor=samples.get("is_best_anchor"),
        seed=int(config["seed"]),
    )
    pd.DataFrame(pairwise_table).to_csv(output_dir / "pairwise_switch_success_training.csv", index=False)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(output_dir / "prediction_metrics_members.csv", index=False)
    mean_metrics = dict(metrics_df.mean(numeric_only=True))
    mean_metrics["model"] = metrics_rows[0]["model"]
    mean_metrics["ensemble_size"] = ensemble_size
    mean_metrics["target_mode"] = config.get("world_model", {}).get("target_mode", "absolute_utility")
    mean_metrics.update(calibration_metrics)
    mean_metrics.update(switch_metrics)
    mean_metrics.update(pairwise_metrics)
    pd.DataFrame([mean_metrics]).to_csv(output_dir / "prediction_metrics.csv", index=False)

    if use_graph_encoder:
        sequence_predict_fns = [
            make_graph_sequence_predict_fn(model, history_window, samples["x"].shape[-1]) for model in models
        ]
        predict_fns = None
    else:
        predict_fns = [make_predict_fn(model, history_window, samples["x"].shape[-1]) for model in models]
        sequence_predict_fns = [make_sequence_predict_fn(model, history_window, samples["x"].shape[-1]) for model in models]

    def ensemble_sequence_predict(sequence):
        preds = [fn(sequence) for fn in sequence_predict_fns]
        arr = np.asarray(preds, dtype=float)
        mean = arr.mean(axis=0)
        uncertainty_value = arr[:, 0].std() if len(arr) > 1 else 0.0
        return np.concatenate([mean, [uncertainty_value]])

    def ensemble_predict(feature):
        if use_graph_encoder:
            return ensemble_sequence_predict([feature])
        preds = [fn(feature) for fn in predict_fns]
        arr = np.asarray(preds, dtype=float)
        mean = arr.mean(axis=0)
        uncertainty_value = arr[:, 0].std() if len(arr) > 1 else 0.0
        return np.concatenate([mean, [uncertainty_value]])

    return {
        "feature_fn": candidate_graph_feature if use_graph_encoder else candidate_feature,
        "predict_fn": ensemble_predict,
        "sequence_predict_fn": ensemble_sequence_predict,
        "confidence_calibrator": confidence_calibrator,
        "switch_success_classifier": switch_success_classifier,
        "pairwise_switch_success_classifier": pairwise_switch_success_classifier,
        "target_indices": target_indices,
        "utility_score_weight": float(config.get("world_model", {}).get("utility_score_weight", 1.0)),
        "switch_gain_score_weight": float(
            config.get("world_model", {}).get(
                "switch_gain_score_weight", 0.5 if "utility" in target_indices and "switch_gain" in target_indices else 0.0
            )
        ),
    }


def run(config_path, output_dir, labels=None):
    config = load_config(config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(config["seed"]) + i for i in range(int(config["num_seeds"]))]
    history_window = int(config["routing"]["history_window"])
    model_bundle = build_model_bundle(config, seeds, history_window, output_dir)
    selected = SCAN if labels is None else [row for row in SCAN if row["label"] in set(labels)]

    rows = []
    decision_rows = []
    for item in selected:
        label = item["label"]
        for seed in seeds:
            scenario_config = deepcopy(config)
            params = scenario_config.setdefault("routing", {}).setdefault("gwm_params", {})
            ablation = scenario_config.setdefault("routing", {}).setdefault("gwm_ablation", {})
            for key, value in item.items():
                if key == "label":
                    continue
                if key == "no_switch_success":
                    ablation["no_switch_success"] = bool(value)
                else:
                    params[key] = value
            env = RoutingEnv(scenario_config, seed)
            metrics = env.run("gwm_routing", model_bundle)
            metrics.update({"scan_label": label})
            rows.append(metrics)
            for decision in env.gwm_decisions:
                decision_rows.append({**decision, "seed": seed, "scan_label": label})
            pd.DataFrame(rows).to_csv(output_dir / "switch_success_scan_runs_partial.csv", index=False)
            if decision_rows:
                pd.DataFrame(decision_rows).to_csv(output_dir / "switch_success_scan_decisions_partial.csv", index=False)
            print(
                f"scan={label:20s} seed={seed} pdr={metrics['pdr']:.3f} "
                f"breaks={metrics['route_breaks']} switches={metrics['preemptive_switches']}"
            )

    runs = pd.DataFrame(rows)
    runs.to_csv(output_dir / "switch_success_scan_runs.csv", index=False)
    summary = (
        runs.groupby("scan_label", as_index=False)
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
    summary.to_csv(output_dir / "switch_success_scan_summary.csv", index=False)
    if decision_rows:
        decisions = pd.DataFrame(decision_rows)
        decisions.to_csv(output_dir / "switch_success_scan_decisions.csv", index=False)
        switched = decisions[decisions.get("fallback_reason", "").eq("preemptive_switch")].copy()
        if len(switched) and "switch_success_prob" in switched:
            switched["prob_bin"] = pd.qcut(switched["switch_success_prob"], 5, duplicates="drop")
            bins = (
                switched.groupby(["scan_label", "prob_bin"], observed=True)
                .agg(
                    switches=("chosen", "size"),
                    future_pdr_gain=("future_pdr_gain", "mean"),
                    future_break_reduction=("future_break_reduction", "mean"),
                    future_utility_gain=("future_utility_gain", "mean"),
                    avoided_future_break=("avoided_future_break", "mean"),
                )
                .reset_index()
            )
            bins.to_csv(output_dir / "switch_success_prob_bins.csv", index=False)
        if len(switched) and "pairwise_switch_success_prob" in switched:
            switched["pairwise_prob_bin"] = pd.qcut(switched["pairwise_switch_success_prob"], 5, duplicates="drop")
            pairwise_bins = (
                switched.groupby(["scan_label", "pairwise_prob_bin"], observed=True)
                .agg(
                    switches=("chosen", "size"),
                    prob_mean=("pairwise_switch_success_prob", "mean"),
                    future_pdr_gain=("future_pdr_gain", "mean"),
                    future_break_reduction=("future_break_reduction", "mean"),
                    future_utility_gain=("future_utility_gain", "mean"),
                    avoided_future_break=("avoided_future_break", "mean"),
                )
                .reset_index()
            )
            pairwise_bins.to_csv(output_dir / "pairwise_switch_success_prob_bins.csv", index=False)
    return output_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ns3_native_calibrated_switch_success_gwm_10seed_fast.yaml")
    parser.add_argument("--output-dir", default="results/ns3_native_calibrated_switch_success_scan_10seed")
    parser.add_argument("--labels", nargs="*", default=None)
    args = parser.parse_args()
    run(args.config, args.output_dir, args.labels)


if __name__ == "__main__":
    main()
