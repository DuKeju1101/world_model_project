"""Normalize paper-ready result identifiers and attach backend provenance."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "paper_figures"
CROSS_RUNS = ROOT / "results" / "ns3_native_direct_utility_cross_scenario_validation_20eval_final" / "combined_runs.csv"

PROVENANCE_SOURCES = {
    "calibrated": ROOT / "results" / "ns3_native_calibrated_direct_utility_decision050_20eval_audit",
    "high_mobility": ROOT / "results" / "ns3_native_high_mobility_direct_utility_decision_ablation_20eval",
    "high_load": ROOT / "results" / "ns3_native_high_load_pwm_route_decision050_20eval_audit",
}

METHOD_IDS = {
    "gwm_direct_utility": "pwm_route",
    "dqn_classifier_060": "mlp_reg_pds",
    "dqn_hybrid_005_060": "mlp_reg_hybrid",
    "dqn_next_hop": "mlp_value",
    "aodv_like": "cached_shortest",
    "olsr_like": "per_packet_shortest",
    "gpsr_like": "greedy_geographic",
}

BACKENDS = {
    "pwm_route": "torch_gru_ensemble",
    "PWM-Route": "torch_gru_ensemble",
    "mlp_reg_pds": "sklearn_mlp+gradient_boosting_gate",
    "MLP-Reg+PDS": "sklearn_mlp+gradient_boosting_gate",
    "mlp_reg_hybrid": "sklearn_mlp+gradient_boosting_gate",
    "MLP-Reg hybrid": "sklearn_mlp+gradient_boosting_gate",
    "mlp_value": "sklearn_mlp_regressor",
    "MLP value": "sklearn_mlp_regressor",
    "cached_shortest": "deterministic_heuristic",
    "Cached shortest": "deterministic_heuristic",
    "per_packet_shortest": "deterministic_heuristic",
    "Per-packet shortest": "deterministic_heuristic",
    "greedy_geographic": "deterministic_heuristic",
    "Greedy geographic": "deterministic_heuristic",
    "shortest_path": "deterministic_heuristic",
    "Shortest": "deterministic_heuristic",
    "link_lifetime": "deterministic_heuristic",
    "Link lifetime": "deterministic_heuristic",
}


def replace_comparison(value: object) -> object:
    if not isinstance(value, str):
        return value
    for old, new in METHOD_IDS.items():
        value = value.replace(old, new)
    return value


def normalize_csv(path: Path) -> None:
    df = pd.read_csv(path)
    for column in ("method", "router", "baseline"):
        if column in df.columns:
            df[column] = df[column].replace(METHOD_IDS)
    if "comparison" in df.columns:
        df["comparison"] = df["comparison"].map(replace_comparison)
    if "scenario" in df.columns:
        # Keep stable machine-readable scenario IDs; display tables already use "High load".
        df["scenario"] = df["scenario"].replace({"high_load": "traffic_stress", "Traffic stress": "traffic_stress"})

    method_column = "method" if "method" in df.columns else "router" if "router" in df.columns else None
    if method_column is not None and "backend" not in df.columns:
        df["backend"] = df[method_column].map(BACKENDS).fillna("not_applicable_or_recorded_separately")
    if "baseline" in df.columns:
        df["proposed_backend"] = "torch_gru_ensemble"
        df["baseline_backend"] = df["baseline"].map(BACKENDS).fillna("not_applicable_or_recorded_separately")
    df.to_csv(path, index=False)


def export_backend_provenance() -> None:
    if not CROSS_RUNS.exists() or not all(path.exists() for path in PROVENANCE_SOURCES.values()):
        return
    paper_runs = pd.read_csv(CROSS_RUNS)
    rows = []
    manifest = []
    for scenario, source_dir in PROVENANCE_SOURCES.items():
        metrics = pd.read_csv(source_dir / "prediction_metrics.csv").iloc[0]
        runs = pd.read_csv(source_dir / "preemptive_decision_runs.csv")
        runs = runs[runs["scan_label"].eq("decision_replace_050")].copy()
        paper_scenario = "traffic_stress" if scenario == "high_load" else scenario
        expected = paper_runs[
            paper_runs["scenario"].eq(paper_scenario) & paper_runs["method"].eq("gwm_direct_utility")
        ][["seed", "pdr"]]
        merged = runs[["seed", "pdr"]].merge(expected, on="seed", suffixes=("_source", "_paper"))
        max_delta = float((merged["pdr_source"] - merged["pdr_paper"]).abs().max())
        for row in merged.itertuples(index=False):
            rows.append(
                {
                    "scenario": scenario,
                    "seed": int(row.seed),
                    "method": "pwm_route",
                    "pdr": float(row.pdr_source),
                    "paper_pdr": float(row.pdr_paper),
                    "pdr_delta": float(row.pdr_source - row.pdr_paper),
                    "backend": str(metrics["model"]),
                    "ensemble_size": int(metrics["ensemble_size"]),
                    "target_mode": str(metrics["target_mode"]),
                    "source_run": str(source_dir.relative_to(ROOT)).replace("\\", "/"),
                }
            )
        manifest.append(
            {
                "scenario": scenario,
                "source_run": str(source_dir.relative_to(ROOT)).replace("\\", "/"),
                "backend": str(metrics["model"]),
                "ensemble_size": int(metrics["ensemble_size"]),
                "target_mode": str(metrics["target_mode"]),
                "pdr_mean": float(runs["pdr"].mean()),
                "paper_seed_count": int(len(merged)),
                "max_seed_pdr_delta": max_delta,
                "verification": "exact_main_run_match" if max_delta == 0.0 else "mismatch",
            }
        )
    pd.DataFrame(rows).to_csv(OUT_DIR / "backend_provenance_runs.csv", index=False)
    pd.DataFrame(manifest).to_csv(OUT_DIR / "model_backend_manifest.csv", index=False)


def main() -> None:
    export_backend_provenance()
    for path in sorted(OUT_DIR.glob("*.csv")):
        normalize_csv(path)
    print(f"Normalized paper-ready CSV files in {OUT_DIR}")


if __name__ == "__main__":
    main()
