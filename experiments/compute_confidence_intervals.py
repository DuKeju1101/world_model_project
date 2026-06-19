import argparse
from pathlib import Path

import numpy as np
import pandas as pd


T_CRITICAL_95 = {
    1: np.nan,
    2: 12.706,
    3: 4.303,
    4: 3.182,
    5: 2.776,
    6: 2.571,
    7: 2.447,
    8: 2.365,
    9: 2.306,
    10: 2.262,
    11: 2.228,
    12: 2.201,
    13: 2.179,
    14: 2.160,
    15: 2.145,
    16: 2.131,
    17: 2.120,
    18: 2.110,
    19: 2.101,
    20: 2.093,
}


def t_value(n):
    return T_CRITICAL_95.get(int(n), 1.96)


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(np.mean(values)) if n else np.nan
    sd = float(np.std(values, ddof=1)) if n > 1 else 0.0
    half = float(t_value(n) * sd / np.sqrt(n)) if n > 1 else np.nan
    return mean, sd, half, mean - half, mean + half


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--primary-router", default="gwm_routing")
    args = parser.parse_args()
    runs = pd.read_csv(args.runs)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for router, group in runs.groupby("router"):
        for metric in ["pdr", "avg_delay", "route_breaks", "routing_overhead", "preemptive_switches"]:
            mean, sd, half, low, high = mean_ci(group[metric])
            rows.append(
                {
                    "router": router,
                    "metric": metric,
                    "n": len(group),
                    "mean": mean,
                    "sd": sd,
                    "ci95_half_width": half,
                    "ci95_low": low,
                    "ci95_high": high,
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "metric_ci95.csv", index=False)

    paired_rows = []
    primary = runs[runs.router == args.primary_router][["seed", "pdr", "avg_delay", "route_breaks"]]
    primary = primary.rename(columns={col: f"primary_{col}" for col in ["pdr", "avg_delay", "route_breaks"]})
    for router in sorted(r for r in runs.router.unique() if r != args.primary_router):
        other = runs[runs.router == router][["seed", "pdr", "avg_delay", "route_breaks"]]
        merged = primary.merge(other, on="seed", suffixes=("", "_other"))
        for metric in ["pdr", "avg_delay", "route_breaks"]:
            diff = merged[f"primary_{metric}"] - merged[metric]
            mean, sd, half, low, high = mean_ci(diff)
            paired_rows.append(
                {
                    "comparison": f"{args.primary_router}_minus_{router}",
                    "metric": metric,
                    "n": len(diff),
                    "mean_delta": mean,
                    "sd": sd,
                    "ci95_half_width": half,
                    "ci95_low": low,
                    "ci95_high": high,
                    "wins_or_ties": int((diff >= 0).sum()),
                }
            )
    pd.DataFrame(paired_rows).to_csv(out_dir / "paired_delta_ci95.csv", index=False)
    print((out_dir / "metric_ci95.csv").as_posix())
    print((out_dir / "paired_delta_ci95.csv").as_posix())


if __name__ == "__main__":
    main()
