"""Summarize native ns-3 AODV FlowMonitor results for paper comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
TRACE_ROOT = ROOT / "data" / "ns3_native_aodv"
OUT_DIR = ROOT / "results" / "paper_figures"


def ci95(values: pd.Series) -> float:
    values = pd.Series(values, dtype=float).dropna()
    if len(values) < 2:
        return 0.0
    return float(stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))


def main() -> None:
    rows = []
    for scenario in ("calibrated", "high_mobility", "traffic_stress"):
        for path in sorted((TRACE_ROOT / scenario).glob("seed_*/aodv_summary.csv")):
            row = pd.read_csv(path).iloc[0].to_dict()
            row.update(
                {
                    "scenario": scenario,
                    "method": "native_aodv",
                    "backend": "ns3_aodv_flowmonitor",
                    "routing_control_packets": int(row.pop("controlPackets")),
                    "routing_control_bytes": int(row.pop("controlBytes")),
                }
            )
            rows.append(row)
    runs = pd.DataFrame(rows).sort_values(["scenario", "seed"])
    if runs.groupby("scenario")["seed"].nunique().to_dict() != {
        "calibrated": 20,
        "high_mobility": 20,
        "traffic_stress": 20,
    }:
        raise RuntimeError("Expected exactly 20 native AODV seeds per scenario")
    runs.to_csv(OUT_DIR / "table_native_aodv_runs.csv", index=False)

    summary = (
        runs.groupby(["scenario", "method", "backend"], as_index=False)
        .agg(
            pdr=("pdr", "mean"),
            pdr_ci95_half=("pdr", ci95),
            avg_delay=("avgDelay", "mean"),
            throughput_kbps=("throughputKbps", "mean"),
            routing_control_packets=("routing_control_packets", "mean"),
            routing_control_bytes=("routing_control_bytes", "mean"),
            n=("seed", "nunique"),
        )
    )
    summary.to_csv(OUT_DIR / "table_native_aodv_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
