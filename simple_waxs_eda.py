import re
from pathlib import Path
#packages imported as most recent version once requirements is run
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
#IMPORTANT - DATA PATH DEFINED
NPZ_PATH = Path(__file__).resolve().parent / "beta_data.npz" #if you want to use a different dummy dataset, then change the name here once it has been generated. 

GROUP_COLORS = {
    "Non-glaucoma": "#008080",
    "Glaucoma": "#D55E00", #you can change these colours if needed - they are simply set this way for visual clarity
}
#Define the binning/zone criteria for radial plots
RADIAL_BINS = [0.0, 1.5, 2.5, 4.0, 6.0, 10.0] 
RADIAL_LABELS = ["0.0-1.5 mm", "1.5-2.5 mm", "2.5-4.0 mm", "4.0-6.0 mm", "6.0-10.0 mm"]
GROUPS = ["Non-glaucoma", "Glaucoma"]
ZONES = ["Peripapillary (<=2.5 mm)", "Midposterior (>2.5 mm)"]

#define the 2D array from the 1D x/y data in the numpy array
def load_npz_points(npz_path: Path) -> pd.DataFrame:
    npz = np.load(npz_path)
    xx, yy = np.meshgrid(npz["x_mm"], npz["y_mm"])
    frames = []

    for key in npz.files:
        if not key.startswith("beta_"):
            continue
        eye_id = key.replace("beta_", "", 1)
        m = re.match(r"^([gn])s([MF])(\d+)([lr])$", eye_id) #this naming classification is not stricly necessary but is generated in the dummy dataset to mimicks the original data
        if not m:
            continue
        grp_code, _, _, _ = m.groups()
        group = "Glaucoma" if grp_code == "g" else "Non-glaucoma"
##form the grid
        grid = npz[key]
        mask = np.isfinite(grid)
        frames.append(
            pd.DataFrame(
                { "eye_id": eye_id, "group": group, "x_mm": xx[mask], "y_mm": yy[mask], "beta": grid[mask].astype(float),}
            )
        )

    return pd.concat(frames, ignore_index=True)

#this code prints the statstical data in the terminal
def print_summary_stats(df: pd.DataFrame) -> None:
    print("\n=== WAXS Anisotropy (beta) Summary Statistics ===")
    print(f"Total valid points: {len(df):,} | Total eyes: {df['eye_id'].nunique()}")

    eye_counts = (
        df.groupby("group", observed=False)
        .agg(n_eyes=("eye_id", "nunique"), n_points=("beta", "size"))
    )
    print("\n--- Overall by Group ---")
    print(eye_counts.to_string())

    zone_stats = (
        df.groupby(["zone", "group"], observed=False)["beta"]
        .agg(
            n="count",
            mean="mean",
            std="std",
            median="median",
            q25=lambda s: s.quantile(0.25),
            q75=lambda s: s.quantile(0.75),
        )
        .round(4)
    )
    print("\n--- By Zone and Group ---")
    print(zone_stats.to_string())

    radial_stats = (
        df.groupby(["radial_bin", "group"], observed=False)["beta"]
        .agg(n="count", mean="mean", std="std", median="median")
        .round(4)
    )
    print("\n--- By Radial Bin and Group ---")
    print(radial_stats.to_string())
    print()

def main() -> None:
    df = load_npz_points(NPZ_PATH).dropna(subset=["eye_id", "group", "x_mm", "y_mm", "beta"])
    df = df[np.isfinite(df["beta"])].copy()
    df["r_mm"] = np.hypot(df["x_mm"], df["y_mm"])
    df["radial_bin"] = pd.cut(df["r_mm"], bins=RADIAL_BINS, labels=RADIAL_LABELS, include_lowest=True)
    df["zone"] = np.where(df["r_mm"] <= 2.5, ZONES[0], ZONES[1])

    print_summary_stats(df)

  

    # Figure 1. Zone boxplot by group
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
        ax.set_title(zone)
        ax.set_xlabel("Group")
        ax.grid(True, axis="y", linestyle=":", alpha=0.5)

    axes[0].set_ylabel("Anisotropy (β)")
    fig.suptitle("WAXS Anisotropy (β) by Zone and Group", fontsize=12)
    fig.tight_layout()
    plt.show()

    #At this point, the figure will open in an editing window. you can then save it. Once closed, the second figure will then generate.

    # Figure 2. Binned radial profile (mean +/- 1 SD)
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
        mean_vals = sub["mean"].to_numpy()
        sd_vals = sub["std"].to_numpy()
        color = GROUP_COLORS[grp]

        ax.plot(x_idx, mean_vals, marker="o", color=color, linewidth=2.2, label=grp)
        ax.fill_between(
            x_idx,
            mean_vals - sd_vals,
            mean_vals + sd_vals,
            color=color,
            alpha=0.22,
        )
#optional labelling - feel free to change
    ax.set_xticks(x_idx)
    ax.set_xticklabels(RADIAL_LABELS, rotation=15, ha="right")
    ax.set_xlabel("Radial Distance from ONH Center (mm)")
    ax.set_ylabel("Anisotropy (β)")
    ax.set_title("Radial Profile of Collagen Anisotropy from ONH")
    ax.legend(title="Group", loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()















