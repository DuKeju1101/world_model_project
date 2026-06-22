"""Generate paper-oriented figures and compact tables for ns-3 GWM results.

Inputs are the finalized 20-evaluation-seed result CSVs. Outputs are written to
results/paper_figures so the script can be rerun after future experiments.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CROSS_DIR = ROOT / "results" / "ns3_native_direct_utility_cross_scenario_validation_20eval_final"
MECH_DIR = ROOT / "results" / "ns3_native_direct_utility_mechanism_evidence_20eval"
GATE_DIR = ROOT / "results" / "ns3_native_direct_utility_gate_actual_scan_20eval_final"
OUT_DIR = ROOT / "results" / "paper_figures"

SCENARIO_LABELS = {
    "calibrated": "Calibrated",
    "high_mobility": "High mobility",
    "traffic_stress": "High load",
}

METHOD_LABELS = {
    "gwm_direct_utility": "PWM-Route",
    "dqn_classifier_060": "MLP-Reg+PDS",
    "dqn_hybrid_005_060": "MLP-Reg hybrid",
    "dqn_next_hop": "MLP value",
    "shortest_path": "Shortest",
    "link_lifetime": "Link lifetime",
}

COLORS = {
    "gwm_direct_utility": "#1f77b4",
    "dqn_classifier_060": "#ff7f0e",
    "dqn_hybrid_005_060": "#9467bd",
    "dqn_next_hop": "#8c564b",
    "shortest_path": "#2ca02c",
    "link_lifetime": "#7f7f7f",
    "decision_replace_050": "#1f77b4",
    "decision_replace_065": "#17becf",
    "decision_replace_070": "#aec7e8",
}


def savefig(fig: plt.Figure, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = pd.read_csv(CROSS_DIR / "summary.csv")
    combined = pd.read_csv(CROSS_DIR / "combined_runs.csv")
    paired = pd.read_csv(CROSS_DIR / "paired_deltas.csv")
    updated_gate = OUT_DIR / "table_gate_operating_points_updated.csv"
    gate = pd.read_csv(updated_gate) if updated_gate.exists() else pd.read_csv(GATE_DIR / "summary.csv")
    mech_cum = pd.read_csv(MECH_DIR / "switch_cumulative_summary.csv")
    return summary, combined, paired, gate, mech_cum


def plot_main_pdr(summary: pd.DataFrame) -> None:
    methods = [
        "shortest_path",
        "dqn_next_hop",
        "dqn_classifier_060",
        "dqn_hybrid_005_060",
        "gwm_direct_utility",
    ]
    scenarios = ["calibrated", "high_mobility", "traffic_stress"]

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    width = 0.15
    x = range(len(scenarios))
    offsets = [(-2 + i) * width for i in range(len(methods))]
    for offset, method in zip(offsets, methods):
        rows = (
            summary[summary["method"].eq(method)]
            .set_index("scenario")
            .reindex(scenarios)
        )
        ax.bar(
            [v + offset for v in x],
            rows["pdr"],
            width=width,
            yerr=rows["pdr_ci95_half"],
            capsize=2,
            label=METHOD_LABELS[method],
            color=COLORS[method],
            edgecolor="white",
            linewidth=0.5,
        )
    ax.set_xticks(list(x))
    ax.set_xticklabels([SCENARIO_LABELS[s] for s in scenarios])
    ax.set_ylabel("Packet delivery ratio")
    ax.set_ylim(0.20, 0.45)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper left")
    savefig(fig, "fig1_main_pdr_20seed")


def plot_paired_deltas(paired: pd.DataFrame) -> None:
    targets = ["dqn_classifier_060", "dqn_hybrid_005_060", "shortest_path"]
    rows = []
    for target in targets:
        comp = f"gwm_direct_utility - {target}"
        part = paired[paired["comparison"].eq(comp)].copy()
        part["target"] = target
        rows.append(part)
    data = pd.concat(rows, ignore_index=True)

    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    y = range(len(data))
    labels = [
        f"{SCENARIO_LABELS[r.scenario]} vs {METHOD_LABELS[r.target]}"
        for r in data.itertuples()
    ]
    colors = [COLORS.get(r.target, "#333333") for r in data.itertuples()]
    ax.barh(y, data["pdr_delta"], xerr=data["pdr_ci95_half"], color=colors, alpha=0.88)
    ax.axvline(0, color="#222222", linewidth=0.8)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Paired PDR gain of PWM-Route")
    ax.grid(axis="x", alpha=0.25)
    ax.invert_yaxis()
    savefig(fig, "fig2_paired_pdr_delta")


def plot_gate_tradeoff(summary: pd.DataFrame, gate: pd.DataFrame) -> None:
    scenarios = ["calibrated", "high_mobility", "traffic_stress"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=False)
    for ax, scenario in zip(axes, scenarios):
        gate_rows = gate[gate["scenario"].eq(scenario)].sort_values("label")
        ax.plot(
            gate_rows["overhead"],
            gate_rows["pdr"],
            marker="o",
            color=COLORS["decision_replace_050"],
            label="GWM threshold scan",
        )
        for row in gate_rows.itertuples():
            ax.annotate(row.label.replace("decision_replace_", "t="), (row.overhead, row.pdr), fontsize=7)

        for method in ("shortest_path", "dqn_classifier_060", "dqn_hybrid_005_060"):
            base = summary[(summary["scenario"].eq(scenario)) & (summary["method"].eq(method))]
            if base.empty:
                continue
            row = base.iloc[0]
            ax.scatter(row["overhead"], row["pdr"], s=36, color=COLORS[method], label=METHOD_LABELS[method])
        ax.set_title(SCENARIO_LABELS[scenario], fontsize=10)
        ax.set_xlabel("Routing cost (simulator units)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Packet delivery ratio")
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8, frameon=False)
    fig.subplots_adjust(top=0.78, wspace=0.28)
    savefig(fig, "fig3_gate_pdr_overhead_tradeoff")


def plot_mechanism(mech_cum: pd.DataFrame) -> None:
    scenarios = ["calibrated", "high_mobility", "traffic_stress"]
    methods = ["dqn_classifier_060", "dqn_hybrid_005_060", "gwm_direct_utility"]
    metrics = [
        ("total_future_pdr_gain_mean", "Cumulative future PDR gain"),
        ("successful_switches_mean", "Successful switches"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))
    width = 0.22
    x = range(len(scenarios))
    offsets = [(-1 + i) * width for i in range(len(methods))]
    for ax, (metric, ylabel) in zip(axes, metrics):
        for offset, method in zip(offsets, methods):
            rows = (
                mech_cum[mech_cum["method"].eq(method)]
                .set_index("scenario")
                .reindex(scenarios)
            )
            ax.bar(
                [v + offset for v in x],
                rows[metric],
                width=width,
                label=METHOD_LABELS[method],
                color=COLORS[method],
                edgecolor="white",
                linewidth=0.5,
            )
        ax.set_xticks(list(x))
        ax.set_xticklabels([SCENARIO_LABELS[s] for s in scenarios], rotation=15, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(ncol=1, fontsize=8, frameon=False)
    savefig(fig, "fig4_switch_mechanism")


def plot_decision_ablation() -> None:
    path = OUT_DIR / "table_decision_ablation_summary.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    scenarios = ["high_mobility", "traffic_stress"]
    labels = ["base_no_decision", "decision_replace_050"]
    label_names = {
        "base_no_decision": "No decision classifier",
        "decision_replace_050": "Decision classifier",
    }

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    width = 0.32
    x = range(len(scenarios))
    for idx, label in enumerate(labels):
        rows = df[df["scan_label"].eq(label)].set_index("scenario").reindex(scenarios)
        ax.bar(
            [v + (idx - 0.5) * width for v in x],
            rows["pdr_mean"],
            width=width,
            label=label_names[label],
            color="#7f7f7f" if label == "base_no_decision" else COLORS["gwm_direct_utility"],
            edgecolor="white",
            linewidth=0.5,
        )
    ax.set_xticks(list(x))
    ax.set_xticklabels([SCENARIO_LABELS[s] for s in scenarios])
    ax.set_ylabel("Packet delivery ratio")
    ax.set_ylim(0.25, 0.43)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    savefig(fig, "fig5_decision_classifier_ablation")


def plot_core_ablation() -> None:
    path = OUT_DIR / "table_core_ablation_summary.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    scenarios = ["high_mobility", "traffic_stress"]
    labels = ["no_preemptive", "switch_gain_label", "direct_utility_main"]
    label_names = {
        "no_preemptive": "No preemptive",
        "switch_gain_label": "Switch-gain label",
        "direct_utility_main": "Direct utility",
    }
    colors = {
        "no_preemptive": "#7f7f7f",
        "switch_gain_label": "#8c564b",
        "direct_utility_main": COLORS["gwm_direct_utility"],
    }

    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    width = 0.24
    x = range(len(scenarios))
    for idx, label in enumerate(labels):
        rows = df[df["ablation"].eq(label)].set_index("scenario").reindex(scenarios)
        ax.bar(
            [v + (idx - 1) * width for v in x],
            rows["pdr_mean"],
            width=width,
            label=label_names[label],
            color=colors[label],
            edgecolor="white",
            linewidth=0.5,
        )
    ax.set_xticks(list(x))
    ax.set_xticklabels([SCENARIO_LABELS[s] for s in scenarios])
    ax.set_ylabel("Packet delivery ratio")
    ax.set_ylim(0.22, 0.43)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    savefig(fig, "fig6_core_gwm_ablation")


def plot_training_data_scaling() -> None:
    path = OUT_DIR / "table_training_data_scaling_summary.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    scenarios = ["high_mobility", "traffic_stress"]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    markers = {"high_mobility": "o", "traffic_stress": "s"}
    colors = {"high_mobility": "#1f77b4", "traffic_stress": "#d62728"}
    for scenario in scenarios:
        rows = df[df["scenario"].eq(scenario)].sort_values("train_seeds")
        ax.errorbar(
            rows["train_seeds"],
            rows["pdr_mean"],
            yerr=rows["pdr_ci95_half"],
            marker=markers[scenario],
            color=colors[scenario],
            capsize=3,
            linewidth=1.8,
            label=SCENARIO_LABELS[scenario],
        )
    ax.set_xlabel("Training ns-3 seeds")
    ax.set_ylabel("Packet delivery ratio")
    ax.set_xticks([2, 5, 10])
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    savefig(fig, "fig7_training_data_scaling")


def plot_traditional_baselines() -> None:
    path = OUT_DIR / "table_ad_hoc_networks_main_with_traditional.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    df["method"] = df["method"].replace(
        {
            "aodv_like": "cached_shortest",
            "olsr_like": "per_packet_shortest",
            "gpsr_like": "greedy_geographic",
            "dqn_classifier_060": "mlp_reg_pds",
            "gwm_direct_utility": "pwm_route",
        }
    )
    df["scenario"] = df["scenario"].replace({"high_load": "traffic_stress", "High load": "traffic_stress"})
    scenarios = ["calibrated", "high_mobility", "traffic_stress"]
    methods = ["cached_shortest", "per_packet_shortest", "greedy_geographic", "mlp_reg_pds", "pwm_route"]
    labels = {
        "cached_shortest": "Cached shortest",
        "per_packet_shortest": "Per-packet shortest",
        "greedy_geographic": "Greedy geographic",
        "mlp_reg_pds": "MLP-Reg+PDS",
        "pwm_route": "PWM-Route",
    }
    colors = {
        "cached_shortest": "#2ca02c",
        "per_packet_shortest": "#17becf",
        "greedy_geographic": "#7f7f7f",
        "mlp_reg_pds": "#ff7f0e",
        "pwm_route": COLORS["gwm_direct_utility"],
    }
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    width = 0.15
    x = range(len(scenarios))
    offsets = [(-2 + i) * width for i in range(len(methods))]
    for offset, method in zip(offsets, methods):
        rows = df[df["method"].eq(method)].set_index("scenario").reindex(scenarios)
        ax.bar(
            [v + offset for v in x],
            rows["pdr"],
            width=width,
            yerr=rows["pdr_ci95_half"],
            capsize=2,
            label=labels[method],
            color=colors[method],
            edgecolor="white",
            linewidth=0.5,
        )
    ax.set_xticks(list(x))
    ax.set_xticklabels([SCENARIO_LABELS[s] for s in scenarios])
    ax.set_ylabel("Packet delivery ratio")
    ax.set_ylim(0.18, 0.45)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper left")
    savefig(fig, "fig8_traditional_baselines")


def write_tables(summary: pd.DataFrame, paired: pd.DataFrame, mech_cum: pd.DataFrame) -> None:
    main_methods = [
        "gwm_direct_utility",
        "dqn_classifier_060",
        "dqn_hybrid_005_060",
        "dqn_next_hop",
        "shortest_path",
    ]
    table = summary[summary["method"].isin(main_methods)].copy()
    table["method"] = table["method"].map(METHOD_LABELS)
    table["scenario"] = table["scenario"].map(SCENARIO_LABELS)
    table = table[["scenario", "method", "pdr", "pdr_ci95_half", "delay", "breaks", "overhead", "switches", "n"]]
    table.to_csv(OUT_DIR / "table_main_20seed.csv", index=False)

    keep_comparisons = [
        "gwm_direct_utility - dqn_classifier_060",
        "gwm_direct_utility - dqn_hybrid_005_060",
        "gwm_direct_utility - shortest_path",
    ]
    delta_table = paired[paired["comparison"].isin(keep_comparisons)].copy()
    delta_table["scenario"] = delta_table["scenario"].map(SCENARIO_LABELS)
    delta_table.to_csv(OUT_DIR / "table_paired_deltas.csv", index=False)

    mech = mech_cum[
        mech_cum["method"].isin(["gwm_direct_utility", "dqn_classifier_060", "dqn_hybrid_005_060"])
    ].copy()
    mech["scenario"] = mech["scenario"].map(SCENARIO_LABELS)
    mech["method"] = mech["method"].map(METHOD_LABELS)
    mech.to_csv(OUT_DIR / "table_switch_mechanism.csv", index=False)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary, _combined, paired, gate, mech_cum = load()
    plot_main_pdr(summary)
    plot_paired_deltas(paired)
    plot_gate_tradeoff(summary, gate)
    plot_mechanism(mech_cum)
    plot_decision_ablation()
    plot_core_ablation()
    plot_training_data_scaling()
    plot_traditional_baselines()
    write_tables(summary, paired, mech_cum)
    print(f"Wrote paper figures and tables to {OUT_DIR}")


if __name__ == "__main__":
    main()
