import re
from pathlib import Path

# Packages imported from the project virtual environment (see requirements.txt).
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# IMPORTANT - DATA PATH DEFINED: resolves relative to this script's directory
# so it works portably across machines. Change the filename if switching between
# the dummy dataset ("beta_data.npz") and aligned real data ("aligned_5_eyes_beta.npz").
NPZ_PATH = Path(__file__).resolve().parent / "beta_data.npz"

GROUP_COLORS = {
    "Non-glaucoma": "#008080",
    "Glaucoma": "#D55E00",  # High-contrast colourblind-friendly palette.
}

# Radial distance bins (mm) from the optic nerve head (ONH) origin.
RADIAL_BINS = [0.0, 1.5, 2.5, 4.0, 6.0, 10.0]
RADIAL_LABELS = ["0.0-1.5 mm", "1.5-2.5 mm", "2.5-4.0 mm", "4.0-6.0 mm", "6.0-10.0 mm"]
GROUPS = ["Non-glaucoma", "Glaucoma"]
ZONES = ["Peripapillary (<=2.5 mm)", "Midposterior (>2.5 mm)"]


def load_npz_points(npz_path: Path) -> pd.DataFrame:
    """Load finite WAXS anisotropy (beta) points and ONH coordinates from an .npz archive."""
    npz = np.load(npz_path)

    # Expand 1D x/y coordinate axes into a 2D spatial grid matching each beta array.
    xx, yy = np.meshgrid(npz["x_mm"], npz["y_mm"])
    frames = []

    for key in npz.files:
        if not key.startswith("beta_"):
            continue

        eye_id = key.removeprefix("beta_")

        # Supports both synthetic IDs (e.g., "nsM01l") and multi-letter sample IDs
        # from the aligned dataset (e.g., "gsMC82l", "nsFC67r").
        m = re.match(r"^([gn])s([MF])([A-Za-z]*)(\d+)([lr])$", eye_id)
        if not m:
            continue

        grp_code, _, _, _, _ = m.groups()
        group = "Glaucoma" if grp_code == "g" else "Non-glaucoma"

        grid = npz[key]
        mask = np.isfinite(grid)
        if not np.any(mask):
            continue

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

    if not frames:
        raise ValueError(f"No valid eye frames loaded from {npz_path}. Keys: {list(npz.files)}")

    return pd.concat(frames, ignore_index=True)


def build_eye_radial_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate point-level beta values into an eye-by-radial-bin feature table."""
    # Aggregate to one mean beta per eye and radial bin first so each row represents
    # an individual eye rather than thousands of spatially correlated grid pixels.
    eye_radial = (
        df.groupby(["eye_id", "group", "radial_bin"], observed=False)["beta"]
        .mean()
        .unstack("radial_bin")
        .reindex(columns=RADIAL_LABELS)
    )

    # Drop radial bins that have no valid values across any eye.
    eye_radial = eye_radial.dropna(axis=1, how="all")

    # Fill any remaining missing bin for a specific eye using that eye's mean
    # across its observed radial bins so PCA receives a complete numeric matrix.
    eye_features = eye_radial.apply(lambda row: row.fillna(row.mean()), axis=1)
    return eye_features


def run_radial_pca(eye_features: pd.DataFrame) -> None:
    """Fit standardised PCA on eye-level radial profiles, print summaries, and plot."""
    n_eyes, n_features = eye_features.shape
    max_components = min(n_eyes, n_features)

    # At least 2 eyes and 2 radial bins are required for a meaningful multi-axis PCA.
    if n_eyes < 2 or n_features < 2:
        print(f"Skipping PCA: need at least 2 eyes and 2 radial bins (got {n_eyes} eyes, {n_features} bins).")
        return

    # Standardise each radial bin across eyes (mean = 0, SD = 1) so bins with
    # larger numerical spread do not disproportionately dominate the components.
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(eye_features.to_numpy(dtype=float))

    # Guard against any zero-variance columns producing NaNs or infinities.
    x_scaled = np.nan_to_num(x_scaled, nan=0.0, posinf=0.0, neginf=0.0)

    n_components = min(2, max_components)
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(x_scaled)

    print("\n=== PCA on Eye-Level Radial Anisotropy Profiles ===")
    print(f"Eyes analysed: {n_eyes} | Radial bins used: {n_features} | Components kept: {n_components}")
    for idx, var_ratio in enumerate(pca.explained_variance_ratio_, start=1):
        print(f"PC{idx} explained variance: {var_ratio * 100:.2f}%")

    # Loadings show how each radial bin contributes to each principal component.
    loadings_df = pd.DataFrame(
        pca.components_.T,
        index=eye_features.columns,
        columns=[f"PC{i + 1}" for i in range(n_components)],
    )
    print("\n--- Radial Bin Loadings ---")
    print(loadings_df.round(4).to_string())
    print()

    # Plot PC scores coloured by group and labelled with each eye ID.
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    eye_groups = eye_features.index.get_level_values("group")
    eye_ids = eye_features.index.get_level_values("eye_id")

    for grp in GROUPS:
        grp_mask = (eye_groups == grp).to_numpy()
        if not np.any(grp_mask):
            continue

        pc1_vals = scores[grp_mask, 0]
        pc2_vals = scores[grp_mask, 1] if n_components >= 2 else np.zeros_like(pc1_vals)

        ax.scatter(
            pc1_vals,
            pc2_vals,
            color=GROUP_COLORS[grp],
            label=grp,
            s=75,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.6,
        )

        # Label each point with its eye_id for quick inspection of clusters/outliers.
        for eid, x_val, y_val in zip(eye_ids[grp_mask], pc1_vals, pc2_vals):
            ax.annotate(
                eid,
                (x_val, y_val),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=8.5,
            )

    pc1_pct = pca.explained_variance_ratio_[0] * 100
    ax.set_xlabel(f"PC1 ({pc1_pct:.1f}% variance)")
    if n_components >= 2:
        pc2_pct = pca.explained_variance_ratio_[1] * 100
        ax.set_ylabel(f"PC2 ({pc2_pct:.1f}% variance)")
        ax.set_title("PCA of Eye-Level Radial Anisotropy Profiles")
    else:
        ax.set_yticks([])
        ax.set_ylabel("Placeholder Axis (1 component)")
        ax.set_title("PCA (PC1) of Eye-Level Radial Anisotropy Profiles")

    ax.axhline(0, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axvline(0, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.legend(title="Group", loc="best", frameon=False)
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()

    # Figure opens in an interactive window where it can be saved manually before closing.
    plt.show()


def main() -> None:
    df = load_npz_points(NPZ_PATH).dropna(subset=["eye_id", "group", "x_mm", "y_mm", "beta"])
    df = df[np.isfinite(df["beta"])].copy()

    # Compute radial distance from ONH origin and assign radial bins and anatomical zones.
    df["r_mm"] = np.hypot(df["x_mm"], df["y_mm"])
    df["radial_bin"] = pd.cut(df["r_mm"], bins=RADIAL_BINS, labels=RADIAL_LABELS, include_lowest=True)
    df["zone"] = np.where(df["r_mm"] <= 2.5, ZONES[0], ZONES[1])

    eye_features = build_eye_radial_matrix(df)
    run_radial_pca(eye_features)


if __name__ == "__main__":
    main()
