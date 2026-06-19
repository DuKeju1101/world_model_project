import argparse
import sys
from copy import deepcopy
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_switch_success_scan import build_model_bundle
from models.switch_success_classifier import fit_preemptive_decision_classifier
from simulator.routing_env import RoutingEnv


SCAN = [
    {"label": "base_no_decision", "drop_decision_classifier": True},
    {"label": "decision_reward_light", "preemptive_decision_score_weight": 0.10, "preemptive_decision_min": 0.0},
    {"label": "decision_reward_base", "preemptive_decision_score_weight": 0.20, "preemptive_decision_min": 0.0},
    {"label": "decision_reward_heavy", "preemptive_decision_score_weight": 0.35, "preemptive_decision_min": 0.0},
    {"label": "decision_gate_035", "preemptive_decision_score_weight": 0.0, "preemptive_decision_min": 0.35},
    {"label": "decision_gate_045", "preemptive_decision_score_weight": 0.0, "preemptive_decision_min": 0.45},
    {"label": "decision_soft_gate", "preemptive_decision_score_weight": 0.20, "preemptive_decision_min": 0.35},
    {"label": "decision_replace_050", "preemptive_decision_mode": "replace_trigger", "preemptive_decision_min": 0.50},
    {"label": "decision_replace_055", "preemptive_decision_mode": "replace_trigger", "preemptive_decision_min": 0.55},
    {"label": "decision_replace_060", "preemptive_decision_mode": "replace_trigger", "preemptive_decision_min": 0.60},
    {"label": "decision_replace_065", "preemptive_decision_mode": "replace_trigger", "preemptive_decision_min": 0.65},
    {"label": "decision_replace_070", "preemptive_decision_mode": "replace_trigger", "preemptive_decision_min": 0.70},
    {"label": "decision_replace_075", "preemptive_decision_mode": "replace_trigger", "preemptive_decision_min": 0.75},
    {"label": "decision_replace_080", "preemptive_decision_mode": "replace_trigger", "preemptive_decision_min": 0.80},
    {
        "label": "decision_dyn_margin",
        "preemptive_decision_mode": "dynamic_margin",
        "preemptive_decision_score_weight": 0.0,
        "preemptive_decision_high_prob": 0.55,
        "preemptive_decision_low_prob": 0.25,
        "preemptive_decision_low_margin": 0.18,
        "preemptive_decision_high_margin": 0.55,
    },
    {
        "label": "decision_dyn_margin_soft",
        "preemptive_decision_mode": "dynamic_margin",
        "preemptive_decision_score_weight": 0.10,
        "preemptive_decision_high_prob": 0.55,
        "preemptive_decision_low_prob": 0.25,
        "preemptive_decision_low_margin": 0.18,
        "preemptive_decision_high_margin": 0.55,
    },
]


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def collect_preemptive_training_rows(config, seeds, model_bundle, output_dir):
    rows = []
    for seed in seeds:
        scenario_config = deepcopy(config)
        params = scenario_config.setdefault("routing", {}).setdefault("gwm_params", {})
        params["log_switch_outcomes"] = True
        params["log_preemptive_evaluations"] = True
        params["preemptive_decision_score_weight"] = 0.0
        params["preemptive_decision_min"] = 0.0
        env = RoutingEnv(scenario_config, seed)
        metrics = env.run("gwm_routing", model_bundle)
        for decision in env.gwm_decisions:
            if decision.get("fallback_reason") in {"preemptive_evaluation", "preemptive_switch"}:
                rows.append({**decision, "seed": seed, "collector_pdr": metrics["pdr"]})
        pd.DataFrame(rows).to_csv(output_dir / "preemptive_decision_training_rows_partial.csv", index=False)
        print(
            f"collect seed={seed} pdr={metrics['pdr']:.3f} "
            f"checks={metrics['preemptive_checks']} switches={metrics['preemptive_switches']} rows={len(rows)}"
        )
    df = pd.DataFrame(rows)
    df = df[df["future_utility_gain"].notna()].copy()
    df.to_csv(output_dir / "preemptive_decision_training_rows.csv", index=False)
    return df


def run(config_path, output_dir, labels=None, classifier_train_seeds=None, eval_seeds=None, model_train_seeds=None):
    config = load_config(config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(config["seed"]) + i for i in range(int(config["num_seeds"]))]
    classifier_train_seeds = [int(seed) for seed in (classifier_train_seeds or seeds)]
    model_train_seeds = [int(seed) for seed in (model_train_seeds or seeds)]
    eval_seeds = [int(seed) for seed in (eval_seeds or seeds)]
    history_window = int(config["routing"]["history_window"])
    model_bundle = build_model_bundle(config, model_train_seeds, history_window, output_dir)

    train_rows = collect_preemptive_training_rows(config, classifier_train_seeds, model_bundle, output_dir)
    classifier, classifier_metrics, classifier_table = fit_preemptive_decision_classifier(
        train_rows,
        seed=int(config["seed"]),
    )
    pd.DataFrame([classifier_metrics]).to_csv(output_dir / "preemptive_decision_metrics.csv", index=False)
    pd.DataFrame(classifier_table).to_csv(output_dir / "preemptive_decision_training_predictions.csv", index=False)
    print("preemptive decision metrics:", classifier_metrics)

    selected = SCAN if labels is None else [row for row in SCAN if row["label"] in set(labels)]
    rows = []
    decision_rows = []
    for item in selected:
        label = item["label"]
        for seed in eval_seeds:
            scenario_config = deepcopy(config)
            params = scenario_config.setdefault("routing", {}).setdefault("gwm_params", {})
            params["log_switch_outcomes"] = True
            params["log_preemptive_evaluations"] = True
            for key, value in item.items():
                if key in {"label", "drop_decision_classifier"}:
                    continue
                params[key] = value
            bundle = dict(model_bundle)
            if not item.get("drop_decision_classifier", False):
                bundle["preemptive_decision_classifier"] = classifier
            env = RoutingEnv(scenario_config, seed)
            metrics = env.run("gwm_routing", bundle)
            metrics.update({"scan_label": label})
            rows.append(metrics)
            for decision in env.gwm_decisions:
                if decision.get("fallback_reason") in {"preemptive_evaluation", "preemptive_switch"}:
                    decision_rows.append({**decision, "seed": seed, "scan_label": label})
            pd.DataFrame(rows).to_csv(output_dir / "preemptive_decision_runs_partial.csv", index=False)
            if decision_rows:
                pd.DataFrame(decision_rows).to_csv(output_dir / "preemptive_decision_decisions_partial.csv", index=False)
            print(
                f"scan={label:24s} seed={seed} pdr={metrics['pdr']:.3f} "
                f"breaks={metrics['route_breaks']} switches={metrics['preemptive_switches']}"
            )

    runs = pd.DataFrame(rows)
    runs.to_csv(output_dir / "preemptive_decision_runs.csv", index=False)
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
    summary.to_csv(output_dir / "preemptive_decision_summary.csv", index=False)
    if decision_rows:
        decisions = pd.DataFrame(decision_rows)
        decisions.to_csv(output_dir / "preemptive_decision_decisions.csv", index=False)
        if "preemptive_decision_prob" in decisions:
            decisions["decision_prob_bin"] = pd.qcut(decisions["preemptive_decision_prob"], 5, duplicates="drop")
            bins = (
                decisions.groupby(["scan_label", "decision_prob_bin"], observed=True)
                .agg(
                    samples=("chosen", "size"),
                    switches=("fallback_reason", lambda s: (s == "preemptive_switch").sum()),
                    prob_mean=("preemptive_decision_prob", "mean"),
                    future_pdr_gain=("future_pdr_gain", "mean"),
                    future_break_reduction=("future_break_reduction", "mean"),
                    future_utility_gain=("future_utility_gain", "mean"),
                    success_rate=("future_utility_gain", lambda s: (s > 0).mean()),
                )
                .reset_index()
            )
            bins.to_csv(output_dir / "preemptive_decision_prob_bins.csv", index=False)
    return output_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ns3_native_calibrated_preemptive_decision_gwm_10seed_fast.yaml")
    parser.add_argument("--output-dir", default="results/ns3_native_calibrated_preemptive_decision_10seed")
    parser.add_argument("--labels", nargs="*", default=None)
    parser.add_argument("--classifier-train-seeds", nargs="*", type=int, default=None)
    parser.add_argument("--model-train-seeds", nargs="*", type=int, default=None)
    parser.add_argument("--eval-seeds", nargs="*", type=int, default=None)
    args = parser.parse_args()
    run(args.config, args.output_dir, args.labels, args.classifier_train_seeds, args.eval_seeds, args.model_train_seeds)


if __name__ == "__main__":
    main()
