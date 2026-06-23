"""Plot vector figures for the round-2 traffic-replay main results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "paper_figures"
PAPER_FIG_DIR = ROOT / "paper" / "figures"

SCENARIO_ORDER = ["calibrated", "high_mobility", "traffic_stress"]
SCENARIO_LABELS = ["Calibrated", "High mobility", "High load"]
MAIN_METHODS = ["PWM-Route", "MLP-Reg+PDS", "MLP-Reg hybrid", "MLP value", "Shortest path"]
COLORS = {
    "PWM-Route": "#1f77b4",
    "MLP-Reg+PDS": "#ff7f0e",
    "MLP-Reg hybrid": "#2ca02c",
    "MLP value": "#8c564b",
    "Shortest path": "#7f7f7f",
}


def save(fig: plt.Figure, name: str) -> None:
    for directory in [OUT_DIR, PAPER_FIG_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
        fig.savefig(directory / name, bbox_inches="tight")


def plot_main_pdr() -> None:
    summary = pd.read_csv(OUT_DIR / "table_round2_traffic_replay_summary.csv")
    data = summary[summary["method"].isin(MAIN_METHODS)].copy()
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    width = 0.15
    offsets = [(-2 + i) * width for i in range(len(MAIN_METHODS))]
    x = range(len(SCENARIO_ORDER))
    for offset, method in zip(offsets, MAIN_METHODS):
        group = data[data["method"].eq(method)].set_index("scenario").loc[SCENARIO_ORDER]
        ax.bar(
            [i + offset for i in x],
            group["pdr"],
            width=width,
            yerr=group["pdr_ci95_half"],
            capsize=2.5,
            label=method,
            color=COLORS[method],
            linewidth=0.5,
            edgecolor="black",
        )
    ax.set_ylabel("PDR")
    ax.set_xticks(list(x), SCENARIO_LABELS)
    ax.set_ylim(0.0, 0.48)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "fig1_main_pdr_20seed.pdf")
    plt.close(fig)


def plot_paired_delta() -> None:
    paired = pd.read_csv(OUT_DIR / "table_round2_traffic_replay_paired_stats.csv")
    paired = paired[paired["baseline"].isin(MAIN_METHODS[1:])].copy()
    fig, ax = plt.subplots(figsize=(4.2, 3.5))
    width = 0.18
    baselines = MAIN_METHODS[1:]
    x = range(len(SCENARIO_ORDER))
    offsets = [(-1.5 + i) * width for i in range(len(baselines))]
    for offset, baseline in zip(offsets, baselines):
        group = paired[paired["baseline"].eq(baseline)].set_index("scenario").loc[SCENARIO_ORDER]
        ax.bar(
            [i + offset for i in x],
            group["mean_delta"],
            width=width,
            yerr=group["ci95_half"],
            capsize=2.5,
            label=baseline,
            color=COLORS[baseline],
            linewidth=0.5,
            edgecolor="black",
        )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_ylabel("PDR gain over baseline")
    ax.set_xticks(list(x), SCENARIO_LABELS, rotation=15, ha="right")
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, "fig2_paired_pdr_delta.pdf")
    plt.close(fig)


def switch_mechanism_rows() -> pd.DataFrame:
    rows = []
    for scenario, label in [("high_mobility", "High mobility"), ("traffic_stress", "High load")]:
        pwm = pd.read_csv(OUT_DIR.parent / "round2_traffic_replay" / scenario / "pwm" / "preemptive_decision_decisions.csv")
        pwm = pwm[pwm["scan_label"].eq("decision_replace_050")]
        mlp = pd.read_csv(
            OUT_DIR.parent / "round2_traffic_replay" / scenario / "mlp_preemptive" / "dqn_preemptive_decisions.csv"
        )
        mlp = mlp[mlp["scan_label"].eq("dqn_classifier_060")]
        for method, df in [("PWM-Route", pwm), ("MLP-Reg+PDS", mlp)]:
            switches = df[df["fallback_reason"].astype(str).str.contains("switch", na=False)]
            rows.append(
                {
                    "scenario": label,
                    "method": method,
                    "positive_switches_per_run": float((switches["future_utility_gain"] > 0).sum() / 20.0),
                    "future_pdr_gain_per_run": float(switches["future_pdr_gain"].sum() / 20.0),
                    "future_break_reduction_per_run": float(switches["future_break_reduction"].sum() / 20.0),
                    "switch_success_rate": float((switches["future_utility_gain"] > 0).mean()),
                }
            )
    return pd.DataFrame(rows)


def plot_switch_mechanism() -> None:
    data = switch_mechanism_rows()
    data.to_csv(OUT_DIR / "table_round2_switch_mechanism.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2))
    metrics = [
        ("positive_switches_per_run", "Positive-gain switches/run"),
        ("future_pdr_gain_per_run", "Cumulative future PDR gain/run"),
    ]
    width = 0.32
    for ax, (metric, ylabel) in zip(axes, metrics):
        x = range(2)
        for offset, method in [(-width / 2, "PWM-Route"), (width / 2, "MLP-Reg+PDS")]:
            group = data[data["method"].eq(method)].set_index("scenario").loc[["High mobility", "High load"]]
            ax.bar(
                [i + offset for i in x],
                group[metric],
                width=width,
                label=method,
                color=COLORS[method],
                linewidth=0.5,
                edgecolor="black",
            )
        ax.set_xticks(list(x), ["High mobility", "High load"])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "fig4_switch_mechanism.pdf")
    plt.close(fig)


def main() -> None:
    plot_main_pdr()
    plot_paired_delta()
    plot_switch_mechanism()
    print("Updated round-2 vector figures.")


if __name__ == "__main__":
    main()
