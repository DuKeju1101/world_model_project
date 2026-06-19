import argparse
import sys
from copy import deepcopy
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_preemptive_decision_classifier import collect_preemptive_training_rows
from experiments.run_switch_success_scan import build_model_bundle
from models.switch_success_classifier import fit_preemptive_decision_classifier
from simulator.routing_env import RoutingEnv


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def summarize(runs, output_dir):
    summary = (
        runs.groupby("scan_label", as_index=False)
        .agg(
            pdr_mean=("pdr", "mean"),
            delay_mean=("avg_delay", "mean"),
            route_breaks_mean=("route_breaks", "mean"),
            overhead_mean=("routing_overhead", "mean"),
            switches_mean=("preemptive_switches", "mean"),
            checks_mean=("preemptive_checks", "mean"),
            n=("seed", "nunique"),
        )
        .sort_values(["pdr_mean", "route_breaks_mean"], ascending=[False, True])
    )
    summary.to_csv(output_dir / "strict_ablation_summary.csv", index=False)
    return summary


def run(config_path, output_dir, label, model_train_seeds, eval_seeds, disable_preemptive=False, decision_min=None):
    config = load_config(config_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history_window = int(config["routing"]["history_window"])
    model_bundle = build_model_bundle(config, model_train_seeds, history_window, output_dir)

    classifier = None
    if decision_min is not None and not disable_preemptive:
        train_rows = collect_preemptive_training_rows(config, model_train_seeds, model_bundle, output_dir)
        classifier, classifier_metrics, classifier_table = fit_preemptive_decision_classifier(
            train_rows,
            seed=int(config["seed"]),
        )
        pd.DataFrame([classifier_metrics]).to_csv(output_dir / "preemptive_decision_metrics.csv", index=False)
        pd.DataFrame(classifier_table).to_csv(output_dir / "preemptive_decision_training_predictions.csv", index=False)
        print("preemptive decision metrics:", classifier_metrics)

    rows = []
    decision_rows = []
    for seed in eval_seeds:
        scenario_config = deepcopy(config)
        params = scenario_config.setdefault("routing", {}).setdefault("gwm_params", {})
        params["log_switch_outcomes"] = True
        params["log_preemptive_evaluations"] = True
        if disable_preemptive:
            params["preemptive_switch"] = False
        if decision_min is not None:
            params["preemptive_decision_mode"] = "replace_trigger"
            params["preemptive_decision_min"] = float(decision_min)
        bundle = dict(model_bundle)
        if classifier is not None:
            bundle["preemptive_decision_classifier"] = classifier
        env = RoutingEnv(scenario_config, seed)
        metrics = env.run("gwm_routing", bundle)
        metrics.update({"scan_label": label, "seed": seed})
        rows.append(metrics)
        for decision in env.gwm_decisions:
            if decision.get("fallback_reason") in {"preemptive_evaluation", "preemptive_switch"}:
                decision_rows.append({**decision, "seed": seed, "scan_label": label})
        pd.DataFrame(rows).to_csv(output_dir / "strict_ablation_runs_partial.csv", index=False)
        if decision_rows:
            pd.DataFrame(decision_rows).to_csv(output_dir / "strict_ablation_decisions_partial.csv", index=False)
        print(
            f"label={label:24s} seed={seed} pdr={metrics['pdr']:.3f} "
            f"breaks={metrics['route_breaks']} switches={metrics['preemptive_switches']}"
        )

    runs = pd.DataFrame(rows)
    runs.to_csv(output_dir / "strict_ablation_runs.csv", index=False)
    if decision_rows:
        pd.DataFrame(decision_rows).to_csv(output_dir / "strict_ablation_decisions.csv", index=False)
    summarize(runs, output_dir)


def parse_seeds(values):
    return [int(v) for v in values]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--model-train-seeds", nargs="+", type=int, required=True)
    parser.add_argument("--eval-seeds", nargs="+", type=int, required=True)
    parser.add_argument("--disable-preemptive", action="store_true")
    parser.add_argument("--decision-min", type=float, default=None)
    args = parser.parse_args()
    run(
        args.config,
        args.output_dir,
        args.label,
        parse_seeds(args.model_train_seeds),
        parse_seeds(args.eval_seeds),
        disable_preemptive=args.disable_preemptive,
        decision_min=args.decision_min,
    )


if __name__ == "__main__":
    main()
