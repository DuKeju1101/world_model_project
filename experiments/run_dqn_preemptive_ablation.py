import argparse
import sys
from copy import deepcopy
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_dqn_next_hop_baseline import build_dqn_bundle
from models.dqn_next_hop import fit_dqn_switch_classifier
from simulator.routing_env import RoutingEnv


SCAN = [
    {"label": "dqn_reactive", "dqn_preemptive_switch": False},
    {"label": "dqn_margin_000", "dqn_preemptive_switch": True, "dqn_preemptive_mode": "margin", "dqn_preemptive_margin": 0.00},
    {"label": "dqn_margin_005", "dqn_preemptive_switch": True, "dqn_preemptive_mode": "margin", "dqn_preemptive_margin": 0.05},
    {"label": "dqn_margin_010", "dqn_preemptive_switch": True, "dqn_preemptive_mode": "margin", "dqn_preemptive_margin": 0.10},
    {"label": "dqn_margin_020", "dqn_preemptive_switch": True, "dqn_preemptive_mode": "margin", "dqn_preemptive_margin": 0.20},
    {"label": "dqn_classifier_050", "dqn_preemptive_switch": True, "dqn_preemptive_mode": "classifier", "dqn_switch_prob_min": 0.50},
    {"label": "dqn_classifier_060", "dqn_preemptive_switch": True, "dqn_preemptive_mode": "classifier", "dqn_switch_prob_min": 0.60},
    {
        "label": "dqn_hybrid_005_060",
        "dqn_preemptive_switch": True,
        "dqn_preemptive_mode": "hybrid",
        "dqn_preemptive_margin": 0.05,
        "dqn_switch_prob_min": 0.60,
    },
]


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def collect_dqn_switch_rows(config, seeds, bundle, output_dir):
    rows = []
    for seed in seeds:
        scenario_config = deepcopy(config)
        params = scenario_config.setdefault("routing", {}).setdefault("gwm_params", {})
        params["dqn_preemptive_switch"] = True
        params["dqn_preemptive_mode"] = "margin"
        params["dqn_preemptive_margin"] = -999.0
        params["dqn_preemptive_switch_cost"] = 0.03
        params["log_dqn_switch_outcomes"] = True
        env = RoutingEnv(scenario_config, seed)
        metrics = env.run("dqn_next_hop", bundle)
        for decision in env.gwm_decisions:
            if str(decision.get("fallback_reason", "")).startswith("dqn_preemptive"):
                rows.append({**decision, "seed": seed, "collector_pdr": metrics["pdr"]})
        pd.DataFrame(rows).to_csv(output_dir / "dqn_switch_training_rows_partial.csv", index=False)
        print(
            f"collect seed={seed} pdr={metrics['pdr']:.3f} "
            f"checks={metrics['preemptive_checks']} switches={metrics['preemptive_switches']} rows={len(rows)}"
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df[df["future_utility_gain"].notna()].copy()
    df.to_csv(output_dir / "dqn_switch_training_rows.csv", index=False)
    return df


def summarize(runs):
    rows = []
    for label, group in runs.groupby("scan_label"):
        row = {
            "scan_label": label,
            "pdr_mean": group["pdr"].mean(),
            "delay_mean": group["avg_delay"].mean(),
            "route_breaks_mean": group["route_breaks"].mean(),
            "overhead_mean": group["routing_overhead"].mean(),
            "switches_mean": group["preemptive_switches"].mean(),
            "checks_mean": group["preemptive_checks"].mean(),
            "n": len(group),
        }
        if len(group) > 1:
            row["pdr_ci95_half"] = 1.96 * group["pdr"].std(ddof=1) / (len(group) ** 0.5)
        else:
            row["pdr_ci95_half"] = 0.0
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["pdr_mean", "delay_mean"], ascending=[False, True])


def run(config_path, output_dir, labels=None, classifier_train_seeds=None, eval_seeds=None):
    config = load_config(config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(config["seed"]) + i for i in range(int(config["num_seeds"]))]
    classifier_train_seeds = [int(seed) for seed in (classifier_train_seeds or seeds)]
    eval_seeds = [int(seed) for seed in (eval_seeds or seeds)]
    history_window = int(config["routing"]["history_window"])
    bundle = build_dqn_bundle(config, classifier_train_seeds, history_window, output_dir)
    print("dqn training metrics:", bundle["metrics"])

    train_rows = collect_dqn_switch_rows(config, classifier_train_seeds, bundle, output_dir)
    classifier, classifier_metrics, classifier_table = fit_dqn_switch_classifier(train_rows, seed=int(config["seed"]))
    pd.DataFrame([classifier_metrics]).to_csv(output_dir / "dqn_switch_classifier_metrics.csv", index=False)
    pd.DataFrame(classifier_table).to_csv(output_dir / "dqn_switch_training_predictions.csv", index=False)
    print("dqn switch classifier metrics:", classifier_metrics)

    selected = SCAN if labels is None else [row for row in SCAN if row["label"] in set(labels)]
    rows = []
    decision_rows = []
    for item in selected:
        label = item["label"]
        for seed in eval_seeds:
            scenario_config = deepcopy(config)
            params = scenario_config.setdefault("routing", {}).setdefault("gwm_params", {})
            params["log_dqn_switch_outcomes"] = True
            params["dqn_preemptive_switch_cost"] = 0.03
            for key, value in item.items():
                if key == "label":
                    continue
                params[key] = value
            eval_bundle = dict(bundle)
            if "classifier" in str(item.get("dqn_preemptive_mode", "")):
                eval_bundle["dqn_switch_classifier"] = classifier
            if str(item.get("dqn_preemptive_mode", "")) == "hybrid":
                eval_bundle["dqn_switch_classifier"] = classifier
            env = RoutingEnv(scenario_config, seed)
            metrics = env.run("dqn_next_hop", eval_bundle)
            metrics.update({"scan_label": label})
            rows.append(metrics)
            for decision in env.gwm_decisions:
                if str(decision.get("fallback_reason", "")).startswith("dqn_preemptive"):
                    decision_rows.append({**decision, "seed": seed, "scan_label": label})
            pd.DataFrame(rows).to_csv(output_dir / "dqn_preemptive_runs_partial.csv", index=False)
            if decision_rows:
                pd.DataFrame(decision_rows).to_csv(output_dir / "dqn_preemptive_decisions_partial.csv", index=False)
            print(
                f"scan={label:20s} seed={seed} pdr={metrics['pdr']:.3f} "
                f"breaks={metrics['route_breaks']} switches={metrics['preemptive_switches']}"
            )
    runs = pd.DataFrame(rows)
    runs.to_csv(output_dir / "dqn_preemptive_runs.csv", index=False)
    summary = summarize(runs)
    summary.to_csv(output_dir / "dqn_preemptive_summary.csv", index=False)
    if decision_rows:
        pd.DataFrame(decision_rows).to_csv(output_dir / "dqn_preemptive_decisions.csv", index=False)
    return output_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ns3_native_calibrated_preemptive_decision_gwm_20seed.yaml")
    parser.add_argument("--output-dir", default="results/ns3_native_calibrated_dqn_preemptive_ablation")
    parser.add_argument("--labels", nargs="*", default=None)
    parser.add_argument("--classifier-train-seeds", nargs="*", type=int, default=None)
    parser.add_argument("--eval-seeds", nargs="*", type=int, default=None)
    args = parser.parse_args()
    run(args.config, args.output_dir, args.labels, args.classifier_train_seeds, args.eval_seeds)


if __name__ == "__main__":
    main()
