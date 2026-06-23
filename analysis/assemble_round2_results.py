"""Assemble the round-2 rescue results requested by the project audit.

The round-2 feedback asked for two hard fixes:
1. rerun the three main scenarios with traffic-replay training histories;
2. add a native ns-3 AODV baseline.

This script keeps those outputs separate from earlier paper tables while
producing paper-ready summary and paired-stat CSV files.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "results" / "round2_traffic_replay"
OUT_DIR = ROOT / "results" / "paper_figures"

SCENARIOS = {
    "calibrated": "Calibrated",
    "high_mobility": "High mobility",
    "traffic_stress": "High load",
}

METHOD_ORDER = {
    "PWM-Route": 0,
    "MLP-Reg+PDS": 1,
    "MLP-Reg hybrid": 2,
    "MLP value": 3,
    "Shortest path": 4,
    "Link lifetime": 5,
    "Native AODV": 6,
}

BACKENDS = {
    "PWM-Route": "torch_gru_ensemble_traffic_replay",
    "MLP-Reg+PDS": "sklearn_mlp+gradient_boosting_gate_traffic_replay",
    "MLP-Reg hybrid": "sklearn_mlp+gradient_boosting_gate_traffic_replay",
    "MLP value": "sklearn_mlp_regressor_traffic_replay",
    "Shortest path": "deterministic_replay_heuristic",
    "Link lifetime": "deterministic_replay_heuristic",
    "Native AODV": "ns3_aodv_flowmonitor",
}


def ci95(series: pd.Series) -> float:
    if len(series) <= 1:
        return 0.0
    return float(1.96 * series.std(ddof=1) / (len(series) ** 0.5))


def paired_summary(proposed: pd.DataFrame, baseline: pd.DataFrame, baseline_name: str) -> dict[str, object]:
    merged = proposed[["seed", "pdr"]].merge(
        baseline[["seed", "pdr"]], on="seed", suffixes=("_pwm", "_baseline")
    )
    delta = merged["pdr_pwm"] - merged["pdr_baseline"]
    return {
        "baseline": baseline_name,
        "paired_n": len(merged),
        "mean_delta": float(delta.mean()),
        "ci95_half": ci95(delta),
        "wilcoxon_p": float(wilcoxon(delta).pvalue),
        "wins": int((delta > 1e-12).sum()),
        "losses": int((delta < -1e-12).sum()),
        "ties": int((delta.abs() <= 1e-12).sum()),
        "min_delta": float(delta.min()),
        "max_delta": float(delta.max()),
    }


def add_holm_adjustment(paired: pd.DataFrame) -> pd.DataFrame:
    paired = paired.copy()
    ordered = paired["wilcoxon_p"].sort_values().index.tolist()
    m = len(ordered)
    adjusted = pd.Series(index=paired.index, dtype=float)
    running = 0.0
    for rank, idx in enumerate(ordered, start=1):
        running = max(running, float(paired.loc[idx, "wilcoxon_p"]) * (m - rank + 1))
        adjusted.loc[idx] = min(running, 1.0)
    paired["holm_p"] = adjusted
    return paired


def collect_replay_runs() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    paired_rows: list[dict[str, object]] = []
    for scenario in SCENARIOS:
        scenario_dir = RUN_ROOT / scenario
        pwm = pd.read_csv(scenario_dir / "pwm" / "preemptive_decision_runs.csv")
        pwm = pwm[pwm["scan_label"].eq("decision_replace_050")].copy()
        pwm["method"] = "PWM-Route"

        mlp_next = pd.read_csv(scenario_dir / "mlp_next_hop" / "dqn_next_hop_runs.csv")
        mlp_next["method"] = mlp_next["router"].replace(
            {
                "dqn_next_hop": "MLP value",
                "shortest_path": "Shortest path",
                "link_lifetime": "Link lifetime",
            }
        )

        mlp_pre = pd.read_csv(scenario_dir / "mlp_preemptive" / "dqn_preemptive_runs.csv")
        mlp_pre = mlp_pre[mlp_pre["scan_label"].isin(["dqn_classifier_060", "dqn_hybrid_005_060"])].copy()
        mlp_pre["method"] = mlp_pre["scan_label"].replace(
            {
                "dqn_classifier_060": "MLP-Reg+PDS",
                "dqn_hybrid_005_060": "MLP-Reg hybrid",
            }
        )

        combined = pd.concat([pwm, mlp_pre, mlp_next], ignore_index=True, sort=False)
        combined["scenario"] = scenario
        for row in combined.to_dict("records"):
            rows.append(row)

        for method in ["MLP-Reg+PDS", "MLP-Reg hybrid", "MLP value", "Shortest path", "Link lifetime"]:
            baseline = combined[combined["method"].eq(method)].copy()
            paired_rows.append({"scenario": scenario, **paired_summary(pwm, baseline, method)})

    runs = pd.DataFrame(rows)
    paired = add_holm_adjustment(pd.DataFrame(paired_rows))
    return runs, paired


def summarize_runs(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scenario, method), group in runs.groupby(["scenario", "method"]):
        rows.append(
            {
                "scenario": scenario,
                "scenario_label": SCENARIOS[scenario],
                "method": method,
                "backend": BACKENDS[method],
                "pdr": float(group["pdr"].mean()),
                "pdr_ci95_half": ci95(group["pdr"]),
                "avg_delay": float(group["avg_delay"].mean()),
                "route_breaks": float(group["route_breaks"].mean()),
                "routing_cost": float(group["routing_overhead"].mean()),
                "preemptive_switches": float(group["preemptive_switches"].mean()),
                "n": int(len(group)),
            }
        )
    summary = pd.DataFrame(rows)
    summary["method_order"] = summary["method"].map(METHOD_ORDER)
    return summary.sort_values(["scenario", "method_order"]).drop(columns=["method_order"])


def add_native_aodv(summary: pd.DataFrame) -> pd.DataFrame:
    path = OUT_DIR / "table_native_aodv_summary.csv"
    if not path.exists():
        return summary
    native = pd.read_csv(path)
    native["scenario_label"] = native["scenario"].map(SCENARIOS)
    native["method"] = "Native AODV"
    native["avg_delay"] = native["avg_delay"]
    native["route_breaks"] = float("nan")
    native["routing_cost"] = native["routing_control_packets"]
    native["preemptive_switches"] = 0.0
    native = native[
        [
            "scenario",
            "scenario_label",
            "method",
            "backend",
            "pdr",
            "pdr_ci95_half",
            "avg_delay",
            "route_breaks",
            "routing_cost",
            "preemptive_switches",
            "n",
        ]
    ]
    combined = pd.concat([summary, native], ignore_index=True)
    combined["method_order"] = combined["method"].map(METHOD_ORDER)
    return combined.sort_values(["scenario", "method_order"]).drop(columns=["method_order"])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs, paired = collect_replay_runs()
    runs.to_csv(OUT_DIR / "table_round2_traffic_replay_runs.csv", index=False)
    paired.to_csv(OUT_DIR / "table_round2_traffic_replay_paired_stats.csv", index=False)

    summary = summarize_runs(runs)
    summary.to_csv(OUT_DIR / "table_round2_traffic_replay_summary.csv", index=False)
    add_native_aodv(summary).to_csv(OUT_DIR / "table_round2_rescue_main_summary.csv", index=False)

    print(f"Wrote round-2 summaries to {OUT_DIR}")


if __name__ == "__main__":
    main()
