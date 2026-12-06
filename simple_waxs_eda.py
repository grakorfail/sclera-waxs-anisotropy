from __future__ import annotations  ##syntax
## ease of use plugins
from datetime import datetime ##allows figure timestamping
from pathlib import Path ##provides path objects for clean checks
##analysis plugins
import matplotlib.pyplot as plt  ##creates plots
import numpy as np  ## numerical analysis
import pandas as pd ##statistics

CSV_PATH = Path(__file__).resolve().parent / "stats" / "aligned_beta_points_long.csv"

# Overrides default colour palettes for visuals - can change if needed
GROUP_COLORS: dict[str, str] = {
    "Non-glaucoma": "#008080", #teal/blue
    "Glaucoma": "#D55E00", #red/orange

#define radial bins for segment analysis

  }
RADIAL_BINS = [0.0, 1.5, 2.5, 4.0, 6.0, 10.0]
RADIAL_LABELS = ["0.0-1.5 mm", "1.5-2.5 mm", "2.5-4.0 mm", "4.0-6.0 mm", "6.0-10.0 mm"]
GROUPS = ["Non-glaucoma", "Glaucoma"]
ZONES = ["Peripapillary (<=2.5 mm)", "Midposterior (>2.5 mm)"]

#bin data and sort 
def main() -> None:
    run_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    df = pd.read_csv(CSV_PATH).dropna(subset=["eye_id", "group", "x_mm", "y_mm", "beta"])
    df = df[np.isfinite(df["beta"])].copy()
    df["r_mm"] = np.hypot(df["x_mm"], df["y_mm"])
    df["radial_bin"] = pd.cut(df["r_mm"], bins=RADIAL_BINS, labels=RADIAL_LABELS, include_lowest=True)
    df["zone"] = np.where(df["r_mm"] <= 2.5, ZONES[0], ZONES[1])

# 1. Zone boxplot by group
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True)
    for ax, zone in zip(axes, ZONES):
        sub = df[df["zone"] == zone]
        bp = ax.boxplot(
            [sub[sub["group"] == g]["beta"].to_numpy() for g in GROUPS],
            tick_labels=GROUPS,
            patch_artist=True,
            widths=0.5,
        )
        for patch, grp in zip(bp["boxes"], GROUPS):
            patch.set_facecolor(GROUP_COLORS[grp])
            patch.set_alpha(0.45)
        for median_line in bp["medians"]:
            median_line.set_color("black")
            median_line.set_linewidth(1.6)
        ax.set_title(f"{zone} [{run_ts}]")
        ax.set_xlabel("Group")
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)

axes[0].set_ylabel("Anisotropy (β)")
    fig.suptitle(f"WAXS Anisotropy (β) by Zone and Group — {run_ts}", fontsize=12)
    fig.tight_layout()
    plt.show()

    # 2. Binned radial profile (mean +/- 1 SD)
    radial_summary = (
        df.groupby(["group", "radial_bin"], observed=False)["beta"]
        .agg(mean="mean", std="std")
        .reset_index()
    )

fig, ax = plt.subplots(figsize=(9.2, 4.6))
    x_idx = np.arange(len(RADIAL_LABELS))
    for grp in GROUPS:
        sub = (
            radial_summary[radial_summary["group"] == grp]
            .set_index("radial_bin")
            .reindex(RADIAL_LABELS)
        )
        ax.errorbar(
            x_idx,
            sub["mean"].to_numpy(),
            yerr=sub["std"].to_numpy(),
            fmt="o-",
            color=GROUP_COLORS[grp],
            ecolor=GROUP_COLORS[grp],
            elinewidth=1.4,
            capsize=4,
            linewidth=2.0,
            label=f"{grp} (mean ± 1 SD)",
        )

    ax.set_xticks(x_idx)
    ax.set_xticklabels(RADIAL_LABELS, rotation=15, ha="right")
    ax.set_xlabel("Radial Distance Bin from ONH Center")
    ax.set_ylabel("Anisotropy (β)")
    ax.set_title(f"Binned Radial Profile of Collagen Anisotropy (β) [{run_ts}]")
    ax.legend(title="Group")
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
  




