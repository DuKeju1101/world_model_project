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

from analysis.plot_curves import plot_metric_by_speed
from data.generate_dataset import candidate_feature, candidate_graph_feature, generate_world_model_samples
from models.confidence_calibrator import fit_confidence_calibrator
from models.switch_success_classifier import fit_pairwise_switch_success_classifier, fit_switch_success_classifier
from models.temporal_world_model import (
    make_graph_sequence_predict_fn,
    make_predict_fn,
    make_sequence_predict_fn,
    train_world_model,
)
from simulator.routing_env import RoutingEnv

try:
    import torch
except (ImportError, OSError):
    torch = None


SPEED_SCENARIOS = [
    ("low", 0, 3, 8),
    ("medium", 1, 8, 16),
    ("high", 2, 16, 28),
]


def speed_scenarios_from_config(config):
    scenarios = config.get("scenarios")
    if not scenarios:
        return SPEED_SCENARIOS
    rows = []
    for idx, item in enumerate(scenarios):
        rows.append(
            (
                str(item.get("label", f"scenario_{idx}")),
                int(item.get("order", idx)),
                float(item["speed_min"]),
                float(item["speed_max"]),
            )
        )
    return rows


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


def run(config_path, output_dir, routers=None):
    config = load_config(config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(config["seed"]) + i for i in range(int(config["num_seeds"]))]
    history_window = int(config["routing"]["history_window"])

    train_config = deepcopy(config)
    train_time = config.get("world_model", {}).get("train_simulation_time")
    train_config["simulation_time"] = int(train_time) if train_time is not None else min(260, int(config["simulation_time"]) + 80)
    samples = generate_world_model_samples(train_config, seeds, history_window=history_window)
    ensemble_size = int(config["world_model"].get("ensemble_size", 1))
    target_names = list(samples.get("target_names", []))
    target_indices = {name: idx for idx, name in enumerate(target_names)}
    ranking_target_index = int(config["world_model"].get("ranking_target_index", target_indices.get("switch_gain", 0)))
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
            ranking_target_index=ranking_target_index,
        )
        pred_metrics["ensemble_member"] = model_idx
        models.append(model)
        metrics_rows.append(pred_metrics)
    require_torch = bool(config.get("world_model", {}).get("require_torch", False))
    if require_torch:
        backends = {getattr(model, "backend", "unknown") for model in models}
        if backends != {"torch_gru"}:
            raise RuntimeError(
                "world_model.require_torch=true, but the trained ensemble used "
                f"backend(s) {sorted(backends)}. Repair the Torch installation before running."
            )
    use_graph_encoder = all(k in samples for k in ("node_x", "adj", "path_mask", "anchors"))
    pred_metrics = dict(pd.DataFrame(metrics_rows).mean(numeric_only=True))
    pred_metrics["model"] = models[0].backend
    pred_metrics["ensemble_size"] = ensemble_size
    pred_metrics["target_mode"] = config.get("world_model", {}).get("target_mode", "absolute_utility")
    confidence_calibrator = None
    switch_success_classifier = None
    pairwise_switch_success_classifier = None
    member_preds = None
    if bool(config.get("world_model", {}).get("calibrate_uncertainty", False)):
        member_preds = [_predict_samples(model, samples, use_graph_encoder) for model in models]
        member_preds = np.asarray(member_preds, dtype=float)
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
        pred_metrics.update(calibration_metrics)
        pd.DataFrame(calibration_table).to_csv(output_dir / "confidence_calibration_training.csv", index=False)
    if bool(config.get("world_model", {}).get("train_switch_success", False)):
        if member_preds is None:
            member_preds = [_predict_samples(model, samples, use_graph_encoder) for model in models]
            member_preds = np.asarray(member_preds, dtype=float)
        mean_pred = member_preds.mean(axis=0)
        uncertainty = member_preds[:, :, 0].std(axis=0) if len(member_preds) > 1 else np.zeros(len(mean_pred))
        switch_pred = np.column_stack([mean_pred, uncertainty])
        switch_success_classifier, switch_metrics, switch_table = fit_switch_success_classifier(
            switch_pred,
            samples["x"][:, -1, :],
            samples.get("switch_gain", samples["y"][:, 0]),
            seed=int(config["seed"]),
        )
        pred_metrics.update(switch_metrics)
        pd.DataFrame(switch_table).to_csv(output_dir / "switch_success_training.csv", index=False)
    if bool(config.get("world_model", {}).get("train_pairwise_switch_success", False)):
        if member_preds is None:
            member_preds = [_predict_samples(model, samples, use_graph_encoder) for model in models]
            member_preds = np.asarray(member_preds, dtype=float)
        mean_pred = member_preds.mean(axis=0)
        uncertainty = member_preds[:, :, 0].std(axis=0) if len(member_preds) > 1 else np.zeros(len(mean_pred))
        switch_pred = np.column_stack([mean_pred, uncertainty])
        pairwise_switch_success_classifier, pairwise_metrics, pairwise_table = fit_pairwise_switch_success_classifier(
            switch_pred,
            samples["x"][:, -1, :],
            samples["group"],
            samples.get("switch_gain", samples["y"][:, 0]),
            anchor_action=samples.get("anchor_x"),
            is_best_anchor=samples.get("is_best_anchor"),
            seed=int(config["seed"]),
        )
        pred_metrics.update(pairwise_metrics)
        pd.DataFrame(pairwise_table).to_csv(output_dir / "pairwise_switch_success_training.csv", index=False)
    pd.DataFrame(metrics_rows).to_csv(output_dir / "prediction_metrics_members.csv", index=False)
    pd.DataFrame([pred_metrics]).to_csv(output_dir / "prediction_metrics.csv", index=False)
    if torch is not None and hasattr(models[0], "state_dict"):
        torch.save(models[0].state_dict(), output_dir / "world_model.pt")
    else:
        import pickle

        with open(output_dir / "world_model.pkl", "wb") as f:
            pickle.dump(models[0], f)

    if use_graph_encoder:
        predict_fns = None
        sequence_predict_fns = [
            make_graph_sequence_predict_fn(model, history_window, samples["x"].shape[-1]) for model in models
        ]
    else:
        predict_fns = [make_predict_fn(model, history_window, samples["x"].shape[-1]) for model in models]
        sequence_predict_fns = [make_sequence_predict_fn(model, history_window, samples["x"].shape[-1]) for model in models]

    def ensemble_predict(feature):
        if use_graph_encoder:
            return ensemble_sequence_predict([feature])
        preds = [fn(feature) for fn in predict_fns]
        arr = np.asarray(preds, dtype=float)
        mean = arr.mean(axis=0)
        uncertainty = arr[:, 0].std() if len(arr) > 1 else 0.0
        return np.concatenate([mean, [uncertainty]])

    def ensemble_sequence_predict(sequence):
        preds = [fn(sequence) for fn in sequence_predict_fns]
        arr = np.asarray(preds, dtype=float)
        mean = arr.mean(axis=0)
        uncertainty = arr[:, 0].std() if len(arr) > 1 else 0.0
        return np.concatenate([mean, [uncertainty]])

    model_bundle = {
        "feature_fn": candidate_graph_feature if use_graph_encoder else candidate_feature,
        "predict_fn": ensemble_predict,
        "sequence_predict_fn": ensemble_sequence_predict,
        "confidence_calibrator": confidence_calibrator,
        "switch_success_classifier": switch_success_classifier,
        "pairwise_switch_success_classifier": pairwise_switch_success_classifier,
        "target_indices": target_indices,
        "utility_score_weight": float(config.get("world_model", {}).get("utility_score_weight", 1.0)),
        "switch_gain_score_weight": float(
            config.get(
                "world_model",
                {},
            ).get("switch_gain_score_weight", 0.5 if "utility" in target_indices and "switch_gain" in target_indices else 0.0)
        ),
    }
    routers = routers or config.get(
        "routers",
        ["shortest_path", "greedy_geographic", "link_lifetime", "gwm_routing", "oracle_stability", "oracle_qos"],
    )
    rows = []
    decision_rows = []
    for speed_label, speed_order, speed_min, speed_max in speed_scenarios_from_config(config):
        scenario_config = deepcopy(config)
        scenario_config["mobility"]["speed_min"] = speed_min
        scenario_config["mobility"]["speed_max"] = speed_max
        for seed in seeds:
            for router in routers:
                env = RoutingEnv(scenario_config, seed)
                metrics = env.run(router, model_bundle if router == "gwm_routing" else None)
                metrics.update(
                    {
                        "speed_label": speed_label,
                        "speed_order": speed_order,
                        "speed_min": speed_min,
                        "speed_max": speed_max,
                    }
                )
                rows.append(metrics)
                if router == "gwm_routing" and env.gwm_decisions:
                    for decision in env.gwm_decisions:
                        decision_rows.append(
                            {
                                **decision,
                                "seed": seed,
                                "speed_label": speed_label,
                                "speed_order": speed_order,
                            }
                        )
                print(
                    f"{speed_label:6s} seed={seed} router={router:14s} "
                    f"pdr={metrics['pdr']:.3f} delay={metrics['avg_delay']:.4f} breaks={metrics['route_breaks']}"
                )

    all_runs = pd.DataFrame(rows)
    all_runs.to_csv(output_dir / "all_runs.csv", index=False)
    all_runs.to_csv(output_dir / "routing_metrics.csv", index=False)
    summary = (
        all_runs.groupby(["speed_label", "speed_order", "router"], as_index=False)
        .agg(
            pdr_mean=("pdr", "mean"),
            delay_mean=("avg_delay", "mean"),
            route_breaks_mean=("route_breaks", "mean"),
            overhead_mean=("routing_overhead", "mean"),
            queue_mean=("avg_queue", "mean"),
            preemptive_switches_mean=("preemptive_switches", "mean"),
            preemptive_checks_mean=("preemptive_checks", "mean"),
        )
        .sort_values(["speed_order", "router"])
    )
    summary.to_csv(output_dir / "summary_table.csv", index=False)
    if decision_rows:
        pd.DataFrame(decision_rows).to_csv(output_dir / "gwm_decisions.csv", index=False)
    plot_metric_by_speed(all_runs, "pdr", output_dir)
    plot_metric_by_speed(all_runs, "avg_delay", output_dir)
    plot_metric_by_speed(all_runs, "route_breaks", output_dir)
    return output_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/small.yaml")
    parser.add_argument("--output-dir", default="results/small")
    parser.add_argument("--routers", nargs="*", default=None)
    args = parser.parse_args()
    run(args.config, args.output_dir, args.routers)


if __name__ == "__main__":
    main()
