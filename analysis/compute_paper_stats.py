"""Compute paired statistical evidence for the finalized ns-3 experiments."""

from __future__ import annotations

from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
CROSS_DIR = ROOT / "results" / "ns3_native_direct_utility_cross_scenario_validation_20eval_final"
OUT_DIR = ROOT / "results" / "paper_figures"

TARGETS = [
    ("shortest_path", "Shortest"),
    ("dqn_next_hop", "MLP value"),
    ("dqn_classifier_060", "MLP-Reg+PDS"),
    ("dqn_hybrid_005_060", "MLP-Reg hybrid"),
]


def holm_adjust(p_values: pd.Series) -> pd.Series:
    """Return family-wise Holm-adjusted p-values in the original order."""
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running_max = 0.0
    m = len(values)
    for rank, idx in enumerate(order):
        running_max = max(running_max, (m - rank) * values[idx])
        adjusted[idx] = min(1.0, running_max)
    return pd.Series(adjusted, index=p_values.index)


def exact_two_sided_sign_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def paired_stats(df: pd.DataFrame, scenario: str, baseline: str) -> dict[str, float | int | str]:
    gwm = df[(df["scenario"].eq(scenario)) & (df["method"].eq("gwm_direct_utility"))]
    other = df[(df["scenario"].eq(scenario)) & (df["method"].eq(baseline))]
    merged = gwm[["seed", "pdr", "avg_delay", "route_breaks", "routing_overhead"]].merge(
        other[["seed", "pdr", "avg_delay", "route_breaks", "routing_overhead"]],
        on="seed",
        suffixes=("_gwm", "_baseline"),
    )
    delta = merged["pdr_gwm"] - merged["pdr_baseline"]
    n = len(delta)
    mean = float(delta.mean())
    sd = float(delta.std(ddof=1)) if n > 1 else 0.0
    ci95 = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else 0.0
    wins = int((delta > 0).sum())
    losses = int((delta < 0).sum())
    ties = int((delta == 0).sum())
    if n > 1 and not np.allclose(delta, 0):
        wilcoxon_p = float(stats.wilcoxon(delta, zero_method="wilcox", alternative="two-sided").pvalue)
    else:
        wilcoxon_p = 1.0
    return {
        "scenario": scenario,
        "baseline": baseline,
        "n": n,
        "pdr_delta_mean": mean,
        "pdr_delta_ci95_half": ci95,
        "cohen_dz": float(mean / sd) if sd > 0 else np.nan,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "sign_test_p": exact_two_sided_sign_p(wins, losses),
        "wilcoxon_p": wilcoxon_p,
        "delay_delta_mean": float((merged["avg_delay_gwm"] - merged["avg_delay_baseline"]).mean()),
        "break_delta_mean": float((merged["route_breaks_gwm"] - merged["route_breaks_baseline"]).mean()),
        "overhead_delta_mean": float((merged["routing_overhead_gwm"] - merged["routing_overhead_baseline"]).mean()),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CROSS_DIR / "combined_runs.csv")
    rows = []
    for scenario in ["calibrated", "high_mobility", "traffic_stress"]:
        for baseline, _label in TARGETS:
            rows.append(paired_stats(df, scenario, baseline))
    out = pd.DataFrame(rows)
    out["wilcoxon_p_holm"] = holm_adjust(out["wilcoxon_p"])
    out["significant_holm_005"] = out["wilcoxon_p_holm"] < 0.05
    out.to_csv(OUT_DIR / "table_paired_stat_tests.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
