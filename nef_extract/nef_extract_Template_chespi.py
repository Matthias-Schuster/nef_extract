from nef_setup import setup_nef_project

# ==========================================
# 1. AUTO-ROUTING, SYSTEM SETUP & FILE CHECK
# ==========================================
FILE_NAME = "my_specific_data.nef"

PROJECT_NAME, paths = setup_nef_project(__file__, nef_filename=FILE_NAME)
import extract_functions as ef

# ==========================================
# 2. I/O HUB
# ==========================================
input_nef = paths["input_nef"]
out_dir = paths["project_out"]

# Plot style (PLOT_STYLES at the top of extract_functions/plotting.py): "default", "paper",
# "presentation" or your own. Single changes, e.g. show=False (only save (about 15 CheSPI plots per shift list)),
# formats=["png", "svg"] or color_csp="navy".
ef.set_style("default")

# %% =======================================
# 3. DATA EXTRACTION
# ==========================================
all_sequences, all_shifts, all_peaks = ef.extract_all_nef_data(input_nef, report=True)

# %% =======================================
# 4. CheSPI (secondary structure populations, CheZOD Z-scores, DSSP 3/8-state)
# ==========================================
# CheSPI is downloaded automatically into external/CheSPI/ on the first run.
# One folder per shift list in results/<project>/CheSPI/ (Excel, plots, PyMOL colours).
# Sample conditions are not stored in the NEF file: set them here (random coil shifts).
chespi = ef.run_chespi(
    all_sequences,
    all_shifts,
    output_dir=out_dir / "CheSPI",
    shift_lists=None,        # None = all shift lists, or e.g. ["default"]
    pH=7.0,
    temperature=298,         # K
    ionic_strength=0.15,     # M
)

# Replot one result (e.g. after changing the plot style)
# ef.plot_chespi(chespi["default"])
