import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def run(results_dir):
    results_dir = Path(results_dir)
    decisions_path = results_dir / "gwm_decisions.csv"
    runs_path = results_dir / "all_runs.csv"
    if not decisions_path.exists():
        raise FileNotFoundError(decisions_path)
    decisions = pd.read_csv(decisions_path)
    runs = pd.read_csv(runs_path)
    gwm_runs = runs[runs["router"] == "gwm_routing"][
        ["seed", "speed_label", "pdr", "avg_delay", "route_breaks", "drop_rate"]
    ]
    decisions = decisions.merge(gwm_runs, on=["seed", "speed_label"], how="left")

    bins = [-np.inf, -0.10, -0.03, 0.0, 0.03, 0.10, np.inf]
    labels = ["<-0.10", "-0.10..-0.03", "-0.03..0", "0..0.03", "0.03..0.10", ">0.10"]
    decisions["margin_to_shortest_bin"] = pd.cut(decisions["margin_to_shortest"], bins=bins, labels=labels)
    decisions["margin_to_lifetime_bin"] = pd.cut(decisions["margin_to_lifetime"], bins=bins, labels=labels)

    by_shortest = (
        decisions.groupby(["speed_label", "margin_to_shortest_bin"], observed=True)
        .agg(
            decisions=("chosen", "count"),
            fallback_rate=("used_fallback", "mean"),
            mean_margin=("margin_to_shortest", "mean"),
            run_pdr=("pdr", "mean"),
            run_breaks=("route_breaks", "mean"),
        )
        .reset_index()
    )
    by_lifetime = (
        decisions.groupby(["speed_label", "margin_to_lifetime_bin"], observed=True)
        .agg(
            decisions=("chosen", "count"),
            fallback_rate=("used_fallback", "mean"),
            mean_margin=("margin_to_lifetime", "mean"),
            run_pdr=("pdr", "mean"),
            run_breaks=("route_breaks", "mean"),
        )
        .reset_index()
    )
    by_shortest.to_csv(results_dir / "margin_to_shortest_summary.csv", index=False)
    by_lifetime.to_csv(results_dir / "margin_to_lifetime_summary.csv", index=False)
    print("Wrote", results_dir / "margin_to_shortest_summary.csv")
    print("Wrote", results_dir / "margin_to_lifetime_summary.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir")
    args = parser.parse_args()
    run(args.results_dir)


if __name__ == "__main__":
    main()
