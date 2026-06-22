import argparse
from pathlib import Path

import pandas as pd


def read_gwm_summary(path):
    summary = pd.read_csv(Path(path) / "summary_table.csv")
    row = summary[summary["router"] == "gwm_routing"].iloc[0]
    return {
        "pdr": float(row["pdr_mean"]),
        "delay": float(row["delay_mean"]),
        "breaks": float(row["route_breaks_mean"]),
        "switches": float(row["preemptive_switches_mean"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", required=True)
    parser.add_argument("--no-preemptive", required=True)
    parser.add_argument("--no-calibrator", required=True)
    parser.add_argument("--no-graph", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    full_runs = pd.read_csv(Path(args.full) / "all_runs.csv")
    gwm = full_runs[full_runs.router == "gwm_routing"][["seed", "pdr"]].rename(columns={"pdr": "gwm_pdr"})
    paired = gwm.copy()
    for router in ["shortest_path", "greedy_geographic", "link_lifetime"]:
        paired = paired.merge(
            full_runs[full_runs.router == router][["seed", "pdr"]].rename(columns={"pdr": f"{router}_pdr"}),
            on="seed",
        )
    rows = []
    for router in ["shortest_path", "greedy_geographic", "link_lifetime"]:
        diff = paired["gwm_pdr"] - paired[f"{router}_pdr"]
        rows.append(
            {
                "comparison": f"full_gwm_vs_{router}",
                "mean_pdr_delta": float(diff.mean()),
                "wins_or_ties": int((diff >= 0).sum()),
                "num_seeds": int(len(diff)),
            }
        )
    for name, path in [
        ("full", args.full),
        ("no_preemptive", args.no_preemptive),
        ("no_calibrator", args.no_calibrator),
        ("no_graph", args.no_graph),
    ]:
        row = read_gwm_summary(path)
        rows.append({"comparison": name, **row})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
