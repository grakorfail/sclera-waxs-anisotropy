from __future__ import annotations  ##syntax
## ease of use plugins
from datetime import datetime ##allows figure timestamping
from pathlib import Path ##provides path objects for clean checks
##analysis plugins
import matplotlib.pyplot as plt  ##creates plots
import numpy as np  ## numerical analysis
import pandas as pd ##statistics

NPZ_PATH = Path(__file__).resolve().parent / "data" / "aligned_5_eyes_beta.npz"

GROUP_COLORS = {
    "Non-glaucoma": "#008080",
    "Glaucoma": "#D55E00",
}

RADIAL_BINS = [0.0, 1.5, 2.5, 4.0, 6.0, 10.0]
RADIAL_LABELS = ["0.0-1.5 mm", "1.5-2.5 mm", "2.5-4.0 mm", "4.0-6.0 mm", "6.0-10.0 mm"]
GROUPS = ["Non-glaucoma", "Glaucoma"]
ZONES = ["Peripapillary (<=2.5 mm)", "Midposterior (>2.5 mm)"]


def load_npz_points(npz_path: Path) -> pd.DataFrame:
    npz = np.load(npz_path)
    xx, yy = np.meshgrid(npz["x_mm"], npz["y_mm"])
    frames = []

    for key in npz.files:
        if not key.startswith("beta_"):
            continue
        eye_id = key.replace("beta_", "", 1)
        m = re.match(r"^([gn])s([MF])([A-Z])(\d+)([lr])$", eye_id)
        if not m:
            continue
        grp_code, _, _, _, _ = m.groups()
        group = "Glaucoma" if grp_code == "g" else "Non-glaucoma"

        grid = npz[key]
        mask = np.isfinite(grid)
        frames.append(
            pd.DataFrame(
                {
                    "eye_id": eye_id,
                    "group": group,
                    "x_mm": xx[mask],
                    "y_mm": yy[mask],
                    "beta": grid[mask].astype(float),
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def main() -> None:
    run_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    df = load_npz_points(NPZ_PATH).dropna(subset=["eye_id", "group", "x_mm", "y_mm", "beta"])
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




