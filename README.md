# sclera-waxs-anisotropy
Python pipeline to process scleral anisotropy data for SWBio Data Science Assignment
## Intro
This script is designed to fulfil the individual assingment component of the Data Science & Machine Learning module in the SWBio DTP. It involves the use of wide angle X-ray scattering (WAXS) data taken from five samples of the posterior scleral region of the eye. This data was processed prior to this script as part of my first rotation project in order to produce gridlike data of \beta - the degree of anisotropy of the collagen in that unit of the grid. This data was then compiled into a .npz dataset to be analysed for patterns in glaucoma/non-glaucoma samples. The script produces a box plot showing anisotropy in the peripappilar and midposteriod region, averaged by radius, as well as an overlaid line graph of radial anisotropy for the glaucoma and non-glaucoma samples respectively. 

## Contents
### Dataset
The required dataset obtained from raw WAXS data (beta_data.npz) is included in the repository - it is a dummy generated dataset based on point-level WAXS anisotropy measurements with columns including `eye_id`, `group` (`Non-glaucoma` vs. `Glaucoma`), ONH-relative coordinates (`x_mm`, `y_mm`), and `beta`. The underlying WAXS dataset on which the python script was built originates from rotation project work tied to an existing publication/manuscript and is not publicly redistributed in this repository to respect data-sharing and publication restrictions. The dummy dataset contains matching coordinate grids and eye-ID schema so the analysis pipeline can be run and tested reproducibly without exposing restricted data. **Note: the dataset has already been generated and is provided in the repository. If you want to generate a different dataset to test the pipeline, then you can use `make_dummy_data.py`and change the output name - but make sure to change the data input name in the script.**
### Packages
Core dependencies (`matplotlib`, `numpy`, `pandas`) are listed in `requirements.txt` and installed via prebuilt binary wheels (`--only-binary=:all:`) inside a virtual environment.
### Script
The main script, `simple_waxs_eda.py`, contains the analysis code. 

## What the Script does
1. **Loads CSV Data (`load_dataset`)**
   - Reads `beta_data.npz` by a relative path (or a custom CSV path passed via `--csv`), raising a clear error if the file is missing.
2. **Computes Radial Distance & Bins (`prepare_features`)**
   - Drops rows with missing or non-finite `beta` values, computes radial distance `r_mm = hypot(x_mm, y_mm)`, groups points into radial distance bins (`0.0–1.5 mm` up to `6.0–10.0 mm`), and labels anatomical zones (`Peripapillary (<=2.5 mm)` vs. `Midposterior (>2.5 mm)`).
3. **Prints Summary Statistics (`print_summaries`)**
   - Prints point counts, mean, standard deviation, and median $\beta$ grouped by disease group, anatomical zone, and radial distance bin.
4. **Displays Exploratory Figures (`plot_exploratory_figures`)**
   - Opens a **Zone Comparison** boxplot figure (`Non-glaucoma` in teal `#008080`, `Glaucoma` in red-orange `#D55E00`) and a **Binned Radial Profile** (`mean ± 1 SD`) figure via `plt.show()`.

## Setup & Run
1. ### Clone Github Repository
Open a terminal (or Command Prompt), clone the repository and change into the project directory first: `git clone https://github.com/grakorfail/sclera-waxs-anisotropy.git` 

2. ### Terminal + Virtual Environment 
Navigate to the repository folder (`cd sclera-waxs-anisotropy`) and create a virtual environment. For Windows, for example, `python -m venv .venv` or `uv venv`
`.venv/Scripts/activate.ps1`. Your terminal should then display (sclera-waxs-anisotropy) before the command prompt.


3. ### Upgrade `pip` and install requirements
Install the required packages: `python -m pip install --upgrade pip`
`pip install --only-binary=:all: -r requirements.txt`

4. ### If necessary, run the dummy data generating script
`python make_dummy_data.py` - this should output beta_data.npz into the repository folder.

4. ### Run the analysis script
`python simple_waxs_eda.py`

