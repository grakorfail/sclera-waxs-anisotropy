##this file runs exactly the same as the other python script. If you want to tweak the thresholds and generate another dataset to test the rigidity of the waxs script, feel free!

from pathlib import Path
import numpy as np

out_path = Path(__file__).resolve().parent / "beta_data.npz" #change this name if you want to generate another dataset and NOT overrid the eisting dummy set.
rng = np.random.default_rng(42)

x_mm = np.linspace(-7.5, 7.5, 61) #these figures are based on the grid size of the original WAXS data. Expanding the number of points can increase resolution, but the limits here are realistic to the experiment
y_mm = np.linspace(-7.5, 7.5, 61)
xx, yy = np.meshgrid(x_mm, y_mm)
rr = np.hypot(xx, yy)
#generate 5 different datasets, corresponding to the 5 datasets in the initial pipeline
eyes = {
    "beta_nsM01l": ("Non-glaucoma", 0.0),
    "beta_nsF02r": ("Non-glaucoma", 0.02),
    "beta_gsM03l": ("Glaucoma", -0.04),
    "beta_gsF04r": ("Glaucoma", -0.02),
    "beta_gsM05r": ("Glaucoma", -0.03),
}

payload = {"x_mm": x_mm, "y_mm": y_mm}
#feel free to change these numbers to mess with the dataset.
for key, (group, offset) in eyes.items():
    # Higher anisotropy near ONH that tapers radially, with realistic noise
    base = 0.48 * np.exp(-rr / 7.5) + 0.12 + offset
    if group == "Glaucoma":
        base = base - 0.05 * np.exp(-((rr - 2.0) ** 2) / 3.0)

    grid = base + rng.normal(0.0, 0.06, size=rr.shape)
    # Mask outside a circular scleral footprint (~7.5 mm radius) and add sparse NaNs
    grid[rr > 7.5] = np.nan
    nan_mask = rng.random(size=rr.shape) < 0.03
    grid[nan_mask] = np.nan
    payload[key] = np.clip(grid, 0.0, 1.0)

np.savez(out_path, **payload)
print(f"Saved dummy dataset to {out_path}") # dataset should save to the file where the virtual environment is locally contained. 
