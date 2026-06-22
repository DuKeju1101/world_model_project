import argparse
from pathlib import Path

import pandas as pd


def validate_trace(trace_dir):
    trace_dir = Path(trace_dir)
    mobility_path = trace_dir / "mobility.csv"
    links_path = trace_dir / "links.csv"
    if not mobility_path.exists() or not links_path.exists():
        raise FileNotFoundError(f"Missing mobility.csv or links.csv in {trace_dir}")

    mobility = pd.read_csv(mobility_path)
    links = pd.read_csv(links_path)
    mobility_required = {"time", "node", "x", "y", "vx", "vy"}
    links_required = {"time", "src", "dst", "distance", "pdr", "delay", "reachable"}
    missing_mobility = mobility_required - set(mobility.columns)
    missing_links = links_required - set(links.columns)
    if missing_mobility:
        raise ValueError(f"{mobility_path} missing columns: {sorted(missing_mobility)}")
    if missing_links:
        raise ValueError(f"{links_path} missing columns: {sorted(missing_links)}")

    active = links[links["reachable"] > 0]
    time_count = int(mobility["time"].nunique())
    node_count = int(mobility["node"].nunique())
    density = float(links.groupby("time")["reachable"].mean().mean())
    active_pdr = float(active["pdr"].mean()) if len(active) else 0.0
    active_delay = float(active["delay"].mean()) if len(active) else 0.0
    max_time = float(mobility["time"].max())
    summary = {
        "trace_dir": str(trace_dir),
        "time_count": time_count,
        "max_time": max_time,
        "node_count": node_count,
        "link_rows": int(len(links)),
        "mean_density": density,
        "active_link_pdr_mean": active_pdr,
        "active_link_delay_mean": active_delay,
    }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_dirs", nargs="+")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    rows = [validate_trace(path) for path in args.trace_dirs]
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
