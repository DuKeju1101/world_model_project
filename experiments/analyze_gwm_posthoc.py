import argparse
from pathlib import Path

import pandas as pd


def summarize_run(result_dir):
    result_dir = Path(result_dir)
    rows = []
    summary_path = result_dir / "summary_table.csv"
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        for _, row in summary.iterrows():
            rows.append(
                {
                    "section": "summary",
                    "scenario": row.get("speed_label", ""),
                    "router": row.get("router", ""),
                    "metric": "pdr",
                    "value": row.get("pdr_mean"),
                }
            )
            rows.append(
                {
                    "section": "summary",
                    "scenario": row.get("speed_label", ""),
                    "router": row.get("router", ""),
                    "metric": "route_breaks",
                    "value": row.get("route_breaks_mean"),
                }
            )

    decisions_path = result_dir / "gwm_decisions.csv"
    if decisions_path.exists():
        decisions = pd.read_csv(decisions_path)
        numeric_cols = [
            col
            for col in [
                "margin_to_shortest",
                "margin_to_lifetime",
                "uncertainty",
                "calibrated_confidence",
                "switch_gain_pred",
                "preemptive_score_gain",
                "future_pdr_gain",
                "future_break_reduction",
                "future_utility_gain",
            ]
            if col in decisions.columns
        ]
        agg = {"decisions": ("chosen", "size"), "fallback_rate": ("used_fallback", "mean")}
        if "confidence_passed" in decisions.columns:
            agg["confidence_pass_rate"] = ("confidence_passed", "mean")
        for col in numeric_cols:
            agg[f"{col}_mean"] = (col, "mean")
            agg[f"{col}_p90"] = (col, lambda s: s.quantile(0.90))
        decision_summary = decisions.groupby("speed_label", as_index=False).agg(**agg)
        decision_summary.to_csv(result_dir / "posthoc_decision_summary.csv", index=False)

        if "calibrated_confidence" in decisions.columns and "switch_gain_pred" in decisions.columns:
            confidence_rows = decisions.dropna(subset=["calibrated_confidence"]).copy()
            if len(confidence_rows) >= 5:
                confidence_rows["confidence_bin"] = pd.qcut(
                    confidence_rows["calibrated_confidence"],
                    5,
                    duplicates="drop",
                )
                confidence_bins = (
                    confidence_rows.groupby("confidence_bin", observed=True)
                    .agg(
                        decisions=("chosen", "size"),
                        fallback_rate=("used_fallback", "mean"),
                        switch_gain_pred_mean=("switch_gain_pred", "mean"),
                        uncertainty_mean=("uncertainty", "mean") if "uncertainty" in decisions.columns else ("chosen", "size"),
                    )
                    .reset_index()
                )
                confidence_bins.to_csv(result_dir / "posthoc_confidence_bins.csv", index=False)

        if "preemptive_score_gain" in decisions.columns:
            switches = decisions[decisions.get("fallback_reason", "").eq("preemptive_switch")].copy()
            if len(switches):
                switches["score_gain_bin"] = pd.qcut(switches["preemptive_score_gain"], 5, duplicates="drop")
                switch_bins = (
                    switches.groupby("score_gain_bin", observed=True)
                    .agg(
                        switches=("chosen", "size"),
                        future_pdr_gain=("future_pdr_gain", "mean")
                        if "future_pdr_gain" in switches.columns
                        else ("chosen", "size"),
                        future_break_reduction=("future_break_reduction", "mean")
                        if "future_break_reduction" in switches.columns
                        else ("chosen", "size"),
                        future_utility_gain=("future_utility_gain", "mean")
                        if "future_utility_gain" in switches.columns
                        else ("chosen", "size"),
                    )
                    .reset_index()
                )
                switch_bins.to_csv(result_dir / "posthoc_preemptive_switch_bins.csv", index=False)

    calibration_path = result_dir / "confidence_calibration_training.csv"
    if calibration_path.exists():
        calibration = pd.read_csv(calibration_path)
        calibration_summary = calibration.describe(include="all")
        calibration_summary.to_csv(result_dir / "posthoc_calibration_describe.csv")
        if "predicted_gain" in calibration.columns and "switch_success" in calibration.columns:
            calibration["predicted_gain_bin"] = pd.qcut(calibration["predicted_gain"], 5, duplicates="drop")
            calibration_bins = (
                calibration.groupby("predicted_gain_bin", observed=True)
                .agg(
                    samples=("switch_success", "size"),
                    switch_success_rate=("switch_success", "mean"),
                    true_gain_mean=("true_gain", "mean"),
                    predicted_gain_mean=("predicted_gain", "mean"),
                    utility_error_mean=("utility_error", "mean"),
                )
                .reset_index()
            )
            calibration_bins.to_csv(result_dir / "posthoc_calibration_bins.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dirs", nargs="+")
    args = parser.parse_args()
    for result_dir in args.result_dirs:
        summarize_run(result_dir)
        print(f"posthoc written: {result_dir}")


if __name__ == "__main__":
    main()
