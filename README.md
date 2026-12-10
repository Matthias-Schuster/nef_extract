# nef_extract: NMR Data Extraction & Analysis Pipeline

`nef_extract` is a Python toolkit to extract, analyse and visualise NMR data from NEF (NMR Exchange Format) files.

It automates the tedious steps: extracting peak lists, calculating chemical shift perturbations (CSPs) and intensity ratios (e.g. PRE), fitting relaxation data, exporting CYANA files and mapping the results onto 3D structures with PyMOL.

## ✨ Features

* **NEF parsing:** sequences, chemical shift lists and peak lists, incl. spectrum metadata and the noise SD stored by CCPN.
* **CSPs & intensities:** nucleus-weighted CSPs and intensity ratios / attenuation (1 − I/I₀), with error bars and detection limits from the spectral noise.
* **Plots:** bar plots and combined CSP/attenuation plots with a CSP significance threshold, in exchangeable plot styles.
* **Structure mapping:** CSPs, attenuation, R1/R2 or hetNOE as B-factors of PDB/CIF files, with styled PyMOL sessions (`.pse`).
* **Dynamics:** T1/T2 fits (errors from repeated delays, the noise or the fit) and {1H}-15N hetNOE.
* **CheSPI:** secondary structure populations, CheZOD Z-scores and DSSP predictions from the chemical shifts.
* **Export:** CYANA files (`.seq`, `.prot`, `.peaks`) and input files for the NMR_plot scripts.
* **Auto-routing:** input and results folders follow from the name of your script.

## ⚙️ Installation

The package uses `pandas`, `numpy`, `matplotlib`, `biopython`, `biopandas`, `pymol-open-source` and `pynmrstar`. Install them with the provided conda environment:

```bash
git clone https://github.com/Matthias-Schuster/nef_extract.git
cd nef_extract
conda env create -f environment.yml
conda activate nef_extract
```

To use an existing environment instead:

```bash
conda compare -n your_env_name environment.yml
conda env update -n your_env_name -f environment.yml
```

## 📂 Project structure

```text
nef_extract/
├── extract_functions/              # the package
│   ├── parsing.py                  # NEF extraction (sequences, shifts, peak lists)
│   ├── csp.py                      # master pivot, CSP & intensity analysis, CSP threshold
│   ├── plotting.py                 # plots + PLOT_STYLES
│   ├── pymol_pdb.py                # structure mapping & PyMOL sessions
│   ├── dynamics.py                 # T1/T2 fits & hetNOE
│   ├── chespi.py                   # CheSPI download, input files and results
│   ├── cyana.py                    # CYANA export
│   ├── spectra_plot.py             # input files for the NMR_plot scripts
│   └── utils.py                    # shared helpers
├── nef_extract/                    # templates: COPY AND RENAME
│   ├── nef_extract_Template_*.py
│   └── nef_setup.py                # auto-routing
├── input/                          # your .nef and .pdb/.cif files
├── external/CheSPI/                # downloaded by run_chespi (not in git)
└── results/<Project>/
    ├── analysis_1.xlsx             # results tables (one per analysis)
    ├── spectra_metadata.txt        # 2D spectra for the NMR_plot scripts
    ├── spectra_metadata_all.txt    # 1D, 2D and 3D spectra
    ├── plots/                      # bar plots, combined plots, dynamics
    ├── structures/                 # .pdb files and PyMOL .pse sessions
    ├── csv/                        # peak label CSVs for the NMR_plot scripts
    ├── cyana/                      # .seq, .prot and .peaks files
    └── CheSPI/<shift list>/        # CheSPI results
```

## 🚀 Quick start

1. Copy a template to `nef_extract/nef_extract_<Project>.py`. `<Project>` becomes the name of the results folder.
2. Put your NEF file (and structure) into `input/` and set `FILE_NAME` in the script.
3. Run the script. The **spectrum menu** prints the numbers you use to select spectra.

| Template | Use it for |
|---|---|
| `_all` | everything; switch parts on/off at the top (`SPECTRA_PLOT`, `CYANA_EXPORT`, `CSP_CALCULATION`, `DYNAMICS`, `CHESPI`) |
| `_CSP` | CSPs and intensity ratios (sections 3–4) |
| `_CSP_excel` | CSPs from a hand-corrected pivot table (section 3) |
| `_dynamics` | T1, T2, hetNOE (section 5) |
| `_chespi` | CheSPI secondary structure (section 6) |
| `_cyana` | CYANA export only (section 2) |

All options are described in the docstrings of the functions.

## 1. Extraction

Every template starts like this. The spectrum menu gives you the numbers (`s[0]`, `s[1]`, ...) for all analyses.

```python
FILE_NAME = "my_specific_data.nef"

all_sequences, all_shifts, all_peaks = ef.extract_all_nef_data(input_nef)

# (optional) rename the spectra: a template dict is printed in the terminal
ef.generate_rename_template(all_peaks)
spec_rename_map = {"old_spectrum_name": "new spectrum name"}
all_peaks = {spec_rename_map.get(k, k): v for k, v in all_peaks.items()}

s = ef.print_spectrum_menu(all_peaks)   # spectrum numbers (and noise SD)

# input files for the NMR_plot scripts (after renaming, so the names match)
ef.export_spectra_plot(all_peaks, output_dir=out_dir, nef_file=input_nef)
```

<details>
<summary>Files for the NMR_plot scripts</summary>

* `spectra_metadata.txt`: only the 2D spectra.
* `spectra_metadata_all.txt`: all 1D, 2D and 3D spectra in the input format of `NMR_plot_Template_all.py`, in `# --- 1D ---` / `# --- 2D ---` / `# --- 3D ---` blocks. 1D spectra get `1` as contour (= scaling factor); 3D spectra and spectra without peaks have no label CSV. With `nef_file=input_nef` spectra without peaks are listed too.
* `csv/<name>_pos.csv`: peak positions. 2D: one peak per residue. 1D/3D: every peak, with `position_1..n` and the assigned atom per dimension (`atom_1..n`, e.g. `A24 HA`).
</details>

## 2. CYANA export

All sequences, chemical shifts and peak lists in CYANA format with one call (`_cyana`, or `CYANA_EXPORT = True` in `_all`):

```python
ef.export_cyana_project(all_sequences, all_shifts, all_peaks, output_dir=out_dir / "cyana")
```

* Atom names are converted to CYANA nomenclature (e.g. `QQG`/`QQD` for Val/Leu methyls), the CCPN i−1 names (`3-1`) to residue numbers.
* CYANA has no chain codes. Chains of one shift list that share residue numbers (e.g. constructs) get one `.prot` file each; a warning appears if a `.seq` file or a peak list mixes such chains. For a complex in one CYANA calculation renumber the chains first (e.g. in CCPN).

## 3. CSP & intensity analysis

First all similar 2D spectra are combined into a master pivot table. Every analysis then compares spectra with a reference, calculates CSPs and intensity ratios and saves the result as an Excel file.

```python
master_pivot = ef.create_master_pivot(
    all_peaks,
    output_dir=out_dir,
    ref_spectrum=s[0],             # needed if 15N and 13C spectra are mixed
)
project_data = {"pivot": master_pivot, "sequences": all_sequences, "spectra": s,
                "out_dir": out_dir, "input_dir": input_dir}

analysis_1 = ef.add_analysis_to_master(
    project_data,
    ref_spectra=0,                 # reference: menu number or name
    spectra_to_analyze=s,          # one number, a list [1, 2] or s for all
    align=True,                    # one row per residue of the NEF sequence
    normalization_factor=0.95,     # ratios divided by their 0.95 quantile
    filename="analysis_1",         # results/<Project>/analysis_1.xlsx
)
```

* **CSP:** Δδ = √((w₁·Δδ₁)² + (w₂·Δδ₂)²) with 1H = 1, 15N = 0.142 and 13C = 0.33, taken from the NEF dimensions. Change them with `alpha`, e.g. `alpha={"13C": 0.25}` (typical values in the docstring).
* The reference itself and spectra that are not in the master pivot (not 2D or other dimensions) are left out automatically, with a message.
* **Disappeared peaks:** peaks of the reference that are missing in a spectrum are marked in the column group `Not_Observed`: purple × in the plots, purple in PyMOL.
* **Several peaks per residue** (e.g. Trp indole, Asn/Gln side chains): the backbone H/N peak is used.
* **Errors and detection limit (e.g. PRE):** with a noise SD the analysis adds error bars and a detection limit per residue; ratios below it are grey (≈ 0). See [section 7](#7-noise-for-the-error-bars).

<details>
<summary>Alignment and chains (<code>align</code>, <code>seq_index</code>)</summary>

With `align=True` the results are put on the NEF sequence: one row per residue, residues without peaks stay empty. Peaks that are not in the sequence (unassigned or other numbering) are left out and counted in a message. Residues are matched by number and residue type.

* **Sequence with one chain:** the chain is ignored, e.g. the peaks of a fragment are shown on the numbering of the full-length protein.
* **Sequence with several chains:** the chain is matched too, so the chains stay separate (complex, or several constructs as chains).

`seq_index` chooses the sequence, in the order printed after reading: with several chains `0` is `<name>_all` with all chains, then one entry per chain. CSPs are always calculated between peaks of the same chain.
</details>

<details>
<summary>Correcting the peak matching by hand (<code>_CSP_excel</code>)</summary>

If the automatic matching fails for some residues: copy `spectra_analysis.xlsx` to `spectra_analysis_mod.xlsx`, correct the `Master_Pivot` sheet by hand and pass the file path as `"pivot"` in `project_data`. Keep the `Info` sheet in the file: it stores the spectrum dimensions (for the correct CSP weights, important for 13C spectra) and the noise SDs.
</details>

## 4. Plots & structures

The results table knows its project folder, so the plot functions need few arguments.

```python
# bar plots per spectrum (CSP, intensity ratio, volume ratio)
ef.plot_nmr_metrics(analysis_1, ylim_csp=0.5, cutoff="sigma", CSP=True, Int=True)

# CSP and attenuation in one plot
ef.plot_combined(analysis_1, ylim_csp=0.5, Int=True)

# CSPs on the structure (searched in input/)
ef.csp_to_pdb(analysis_1, pdb="input.pdb", CSP=True, Int=False)
```

* `show_plot=False` only saves the files (handy with many spectra), `formats=["png", "svg"]` also saves SVG or PDF. Both work in every plot function.
* The legend shows the analysis settings (normalization, error bars, detection limit, threshold); `show_info=False` hides it.

**CSP threshold (`cutoff`):**

| `cutoff` | Threshold line |
|---|---|
| `"sigma"` (default) | 1σ₀ of each spectrum (`cutoff_sigma=2` is stricter) |
| `"lowest"` | smallest σ₀ of the analysis, the same line for all spectra. For spectra measured under the same conditions |
| `0.02` | fixed value in ppm, e.g. the CSP between two reference spectra |
| `None` | no line |

The value is printed, shown in the legend and stored in `analysis_1.attrs["csp_threshold"]`.

<details>
<summary>How σ₀ is calculated</summary>

Iterative sigma clipping (Schumann et al., *J. Biomol. NMR* 2007): CSPs above 3σ are left out and σ (standard deviation to zero) is calculated again, until nothing changes. The result σ₀ describes the unperturbed residues.

σ starts from the median, so strong shifts do not raise the threshold, even if up to about half of the residues shift. Many small real shifts still raise σ₀ a little. Therefore `"lowest"` uses the least perturbed spectrum as the noise estimate for all spectra (spectra with fewer than 20 CSPs are not used). If most residues shift, no statistical threshold works: use a fixed value. The function is also available on its own: `ef.csp_threshold(values)`.
</details>

**Structures (`csp_to_pdb`):**

* The structure is searched in `input/`; sub-folders like `pdb="ASF1A/input.pdb"` work too.
* All spectra of one metric share one colour scale, so the sessions can be compared (`common_scale=False`: one scale per spectrum, `max_val=...`: fixed).
* Grey: no data (prolines, unassigned, no peak in the reference, chains that were not mapped). Purple: disappeared peaks.
* Several chains: the NEF chain codes are matched to the PDB chains; choose one with `chain="B"`.
* With several spectra a combined session with all of them is saved too.

**Plot styles:** everything that defines the look (figure size, fonts, widths, colours, file formats, dpi, show) is in the dictionary `PLOT_STYLES` at the top of `extract_functions/plotting.py`. `"default"` is the standard, `"paper"` (Arial, no titles, PNG + SVG) and `"presentation"` (larger fonts) are examples.

```python
ef.set_style("paper")                                         # all following plots
ef.set_style("default", show=False, formats=["png", "svg"])   # with single changes
ef.PLOT_STYLES["poster"] = {"label_size": 20, "tick_size": 14}   # own style
ef.get_style()                                                # settings of the active style
```

* A new style only needs the values that differ from `"default"`. Add it to `PLOT_STYLES` in `plotting.py` to use it in every project.
* Arguments of the plot functions (e.g. `color_csp="navy"`) always win over the style.
* Fonts of a style only apply to these plots, not to other plots of the Python session.
* A misspelled setting (e.g. `lable_size`) gives an error with the correct name.

## 5. Dynamics (T1, T2, hetNOE)

Use `_dynamics` (or `DYNAMICS = True` in `_all`). The delays are not stored in the NEF file: give one per spectrum, in the same order as `spectra`. Repeated delays are recommended, their scatter defines the error bars (otherwise the errors come from the fit). Peaks are matched via their assignment (or the CCPN `@` name if unassigned).

```python
t1 = ef.fit_relaxation(
    all_peaks,
    delays=[10, 50, 100, 200, 400, 800, 10],   # ms, one per spectrum
    spectra=[6, 7, 8, 9, 10, 11, 12],           # numbers from the spectrum menu
    experiment="T1",                            # "T1", "T2", "T1rho", ...
    project_data=project_data,
    model="exp2",                               # "exp3" adds an offset: I0·exp(−R·t) + C
    align=True,
)
t2 = ef.fit_relaxation(all_peaks, delays=[17, 34, 51, 85, 136, 17], spectra=[0, 1, 2, 3, 4, 5],
                       experiment="T2", project_data=project_data, align=True)

ef.plot_relaxation_curves(t2)                         # every decay with its fit
ef.plot_relaxation_rates(t2)                          # R2 and T2 per residue
ef.plot_relaxation_rates(t2, show="time", ylim=400)   # only T2 (ms); show="rate": only R2

noe = ef.calc_hetnoe(all_peaks, sat=13, ref=14, project_data=project_data)
ef.plot_relaxation_rates(noe)                         # hetNOE per residue

ef.plot_dynamics_overview([t1, t2, noe])   # stacked R1 / R2 / hetNOE
ef.csp_to_pdb(t2, pdb="input.pdb")         # R2 on the structure, missing residues grey
```

* Rates in s⁻¹, times in ms. Results are saved as e.g. `T2_analysis.xlsx` (sheets Results, Delays, Settings).
* hetNOE: folded ~0.7–0.85, flexible loops/termini and disordered proteins 0.5 to −1. Values far above 1 mean that `sat` and `ref` are swapped.

## 6. CheSPI secondary structure

Use `_chespi` (or `CHESPI = True` in `_all`). [CheSPI](https://github.com/protein-nmr/CheSPI) (Nielsen & Mulder, *J. Biomol. NMR* 2021, [doi:10.1007/s10858-021-00374-w](https://doi.org/10.1007/s10858-021-00374-w)) derives secondary structure populations, CheZOD Z-scores and DSSP 3/8-state probabilities from the chemical shifts. Please cite it when you use the results.

On the first run `run_chespi` downloads the script (fixed version, checked with its checksum) into `external/CheSPI/`; no shell commands are needed.

```python
chespi = ef.run_chespi(all_sequences, all_shifts, output_dir=out_dir / "CheSPI",
                       pH=7.0, temperature=298, ionic_strength=0.15)   # set your sample conditions
ef.plot_chespi(chespi["default"])   # replot one result
```

Every shift list (and every chain in it) gets its own folder:

```text
CheSPI/<shift list>/
    chespi_results.xlsx      # per residue: Z-score, PC1-3, populations, SS3/SS8, secondary shifts; Info sheet
    colCheSPI_<name>.pml     # CheSPI colours for PyMOL (your residue numbers)
    00_summary/              # ΔδCα−ΔδCβ, CheSPI colours (height = CheZOD Z) and populations
    01_secondary_shifts/     # secondary shifts vs. POTENCI random coil per nucleus (re-referenced)
    02_CheSPI/               # CheSPI colours, populations, CheZOD Z, PC1, PC2, DSSP 8-state;
                             # overview (4 panels) and overview_SS8 (with DSSP 8-state)
    chespi_files/            # input .str, chespi.log and the original CheSPI output
```

* The sample conditions are not stored in the NEF. They define the random coil shifts (POTENCI), so set them for your sample.
* H/N shifts alone work, but CA/CB/CO give much more reliable results.
* Checks before and after CheSPI (printed and in the Info sheet): a shift list is skipped if the residue names of the shifts do not fit the sequence (e.g. sequence numbered 1–151, shifts 121–271; the message gives the offset). A warning appears if the C', CA, CB or N shifts fit the random coil of the previous or next residue better than their own, i.e. the assignment is shifted by one residue (typical for C' from CON spectra put on residue i instead of i−1).
* CheSPI re-references the shifts if this improves the fit; the offsets are printed and stored in the Info sheet. The secondary shifts in the Excel file and the plots include this correction, so they are the values CheSPI uses.

How to read the values (Nielsen & Mulder 2021):

| Value | Meaning |
|---|---|
| CheZOD Z | Order (deviation from random coil, sign ignored). Z ≥ 8 fully formed structure (CheSPI uses Z < 8 as disordered), 3 ≤ Z < 8 partially formed / fractionally populated structure, Z < 3 disordered (CheZOD: Nielsen & Mulder, *Front. Mol. Biosci.* 2016, [doi:10.3389/fmolb.2016.00004](https://doi.org/10.3389/fmolb.2016.00004)). Fully formed helices / strands reach about 13–15. Lines at Z = 3 and 8 in the plots. |
| PC1 | Type of structure: > 0 helical, < 0 extended, ≈ 0 disordered |
| PC2 | Within a class, mainly H-bonding: < 0 turn-like, > 0 regular helix or strand |
| P_H, P_T, P_E, P_N | Populations of helix (DSSP G/H/I), turn (T), extended (E/B) and non-folded (S + coil), sum = 1 |
| SS3 / SS8, P8_* | Prediction of the DSSP class of a single structure (3 / 8 classes, best path of CheSPI's genetic algorithm) with its probability, and the probabilities of all classes (P3_*, P8_*). The predicted class can differ from the most probable one. These are not populations: most useful for folded proteins, for IDPs mostly coil. |
| CheSPI colour | From PC1 / PC2: red helix, blue extended, green turn, grey disordered, orange / yellow helix ends |

Residues without shifts: CheSPI uses a 3-residue window, so a residue next to a gap still gets values from its neighbours. Residues with no shifts in the window (and the first and last residue) have no result; they are empty in the Excel file and in the plots.

Colours of the secondary shift plots: red = helix-like, blue = extended-like. For Cβ, Hα, N and HN **negative** values are helix-like, so the colour follows the structure and not the sign.

## 7. Noise for the error bars

Error bars of intensity ratios (PRE), hetNOE and T1/T2 need the **standard deviation (SD) of the spectral noise**.

**In CCPN:** right-click in the spectrum → **Estimate Noise...** (`EN`) → value **SD** → **Set Noise Level**. Do this for every spectrum separately (not *Set Noise Level To All*). CCPN stores the SD in the NEF export; the spectrum menu shows it and the analyses use it automatically.

Do **not** use the *Noise Level* (contour base): it is mean + 3.5·SD, so the errors would be about 3.5× too large.

```python
# the SD from the NEF is used first, the value given here only for spectra without one
analysis = ef.add_analysis_to_master(project_data, ref_spectra=4, spectra_to_analyze=[2, 3], noise=1.3e8)
noe = ef.calc_hetnoe(all_peaks, sat=13, ref=14, noise=(None, None))   # (sat, ref)
```

* `noise` can be one number, a list (one value per spectrum, same order) or a dict `{spectrum name or menu number: SD}`.
* T1/T2 use the repeated delays; the NEF SD only with `use_nef_noise=True`.
* A summary after each analysis shows which SD was used for every spectrum.
* The error formulas are described in the docstrings (`add_analysis_to_master`, `calc_hetnoe`, `fit_relaxation`).

## 🤝 Contributing

Contributions, issues and feature requests are welcome!

## 📝 License

Distributed under the MIT License. CheSPI is not part of this repository: it is downloaded from its own repository and keeps its authors' terms.
