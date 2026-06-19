from pathlib import Path

import matplotlib.pyplot as plt


def plot_metric_by_speed(df, metric, output_dir):
    output_dir = Path(output_dir)
    pivot = df.groupby(["speed_label", "speed_order", "router"], as_index=False)[metric].mean()
    plt.figure(figsize=(7, 4.2))
    for router, sub in pivot.groupby("router"):
        sub = sub.sort_values("speed_order")
        plt.plot(sub["speed_label"], sub[metric], marker="o", label=router)
    plt.xlabel("Speed level")
    plt.ylabel(metric)
    plt.grid(alpha=0.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    path = output_dir / f"{metric}_vs_speed.png"
    plt.savefig(path, dpi=160)
    plt.close()
    return path
