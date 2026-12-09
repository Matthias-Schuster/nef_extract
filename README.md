# nef_extract: NMR Data Extraction & Analysis Pipeline

Python toolkit to extract, analyse and visualise NMR data from NEF files: peak lists, chemical shift perturbations (CSPs), intensity ratios (e.g. PRE), relaxation, CheSPI secondary structure, CYANA export and PyMOL structure mapping.

## ✨ Features

* **NEF parsing:** sequences, chemical shift lists and peak lists, incl. spectrum metadata and the CCPN noise SD.
* **CSPs & intensities:** nucleus-weighted CSPs, intensity ratios / attenuation with error bars and detection limits from the noise.
* **Plots:** bar plots and combined CSP/attenuation plots, CSP significance threshold, plot styles (`default`, `paper`, `presentation`).
* **Structure mapping:** CSPs, attenuation, R1/R2 or hetNOE on PDB/CIF structures as PyMOL sessions.
* **Dynamics:** T1/T2 fits and {1H}-15N hetNOE.
* **CheSPI:** secondary structure populations and CheZOD Z-scores from the chemical shifts.
* **Export:** CYANA files (`.seq`, `.prot`, `.peaks`) and input files for the NMR_plot scripts.
* **Auto-routing:** input and results folders follow from the name of your script.

## ⚙️ Installation

```bash
git clone https://github.com/Matthias-Schuster/nef_extract.git
cd nef_extract
conda env create -f environment.yml
conda activate nef_extract
```

Existing environment: `conda env update -n your_env_name -f environment.yml`.

## 📂 Project structure

```text
nef_extract/
├── extract_functions/        # the package (parsing, csp, plotting, pymol_pdb, dynamics, chespi, cyana, ...)
├── nef_extract/              # templates: COPY AND RENAME
│   ├── nef_extract_Template_all.py        # everything (switch parts on/off)
│   ├── nef_extract_Template_CSP.py        # CSPs / intensities
│   ├── nef_extract_Template_CSP_excel.py  # CSPs from a hand-corrected pivot
│   ├── nef_extract_Template_dynamics.py   # T1, T2, hetNOE
│   ├── nef_extract_Template_chespi.py     # CheSPI
│   ├── nef_extract_Template_cyana.py      # CYANA export only
│   └── nef_setup.py                       # auto-routing
├── input/                    # your .nef and .pdb/.cif files
├── results/<Project>/        # Excel tables, plots/, structures/, cyana/, csv/, CheSPI/
└── external/CheSPI/          # downloaded by run_chespi (not in git)
```

## 🚀 Quick start

1. Copy a template to `nef_extract/nef_extract_<Project>.py`. `<Project>` becomes the name of the results folder.
2. Put your NEF file into `input/` and set `FILE_NAME` in the script.
3. Run the script. The **spectrum menu** prints the numbers you use to select spectra.

All options are described in the docstrings of the functions.

## 1. Extraction

```python
all_sequences, all_shifts, all_peaks = ef.extract_all_nef_data(input_nef)

ef.generate_rename_template(all_peaks)          # prints a rename dict to copy
spec_rename_map = {"old name": "new name"}       # optional
all_peaks = {spec_rename_map.get(k, k): v for k, v in all_peaks.items()}

s = ef.print_spectrum_menu(all_peaks)            # s[0], s[1], ... = spectrum names
ef.export_spectra_plot(all_peaks, output_dir=out_dir, nef_file=input_nef)   # NMR_plot input
```

`export_spectra_plot` writes `spectra_metadata.txt` (2D), `spectra_metadata_all.txt` (1D/2D/3D) and `csv/<name>_pos.csv` (peak labels). Call it after renaming.

## 2. CSP & intensity analysis

```python
master_pivot = ef.create_master_pivot(all_peaks, output_dir=out_dir, ref_spectrum=s[0])
project_data = {"pivot": master_pivot, "sequences": all_sequences, "spectra": s,
                "out_dir": out_dir, "input_dir": input_dir}

analysis_1 = ef.add_analysis_to_master(
    project_data,
    ref_spectra=0,                 # reference (menu number or name)
    spectra_to_analyze=s,          # one number, a list [1, 2] or s for all
    align=True,                    # add all residues of the NEF sequence
    normalization_factor=0.95,     # ratios divided by their 0.95 quantile
    filename="analysis_1",         # saved as Excel
)
```

* **Pivot:** combines all 2D spectra with the dimensions of `ref_spectrum`; set it when 15N and 13C spectra are mixed. The reference itself and non-matching spectra are left out with a message.
* **CSP:** Δδ = √((w₁·Δδ₁)² + (w₂·Δδ₂)²) with 1H = 1, 15N = 0.142, 13C = 0.33 (from the NEF dimensions). Change them with `alpha={"13C": 0.25}`.
* **Alignment:** `align=True` puts the results on the NEF sequence (one row per residue), matched by residue number and type. Sequence with one chain: the chain is ignored (e.g. fragment peaks on the full-length numbering). Several chains: also matched by chain. Choose the sequence with `seq_index` (0 = all chains, then one per chain, as printed after reading).
* **Several peaks per residue** (e.g. Trp indole, Asn/Gln side chains): the backbone H/N peak is used.
* **Disappeared peaks:** peaks of the reference that are missing in a spectrum are marked in `Not_Observed`: purple × in the plots, purple in PyMOL.
* **Errors (e.g. PRE):** with a noise SD you get error bars and a detection limit; ratios below it are grey (≈ 0). See [Noise](#7-noise-for-the-error-bars).
* **Hand-corrected matching:** copy `spectra_analysis.xlsx`, correct the `Master_Pivot` sheet (keep the `Info` sheet) and pass the file path as `"pivot"` (`Template_CSP_excel`).

## 3. Plots & structures

```python
ef.plot_nmr_metrics(analysis_1, ylim_csp=0.5, cutoff="sigma", CSP=True, Int=True)
ef.plot_combined(analysis_1, ylim_csp=0.5, Int=True)       # CSP + attenuation
ef.csp_to_pdb(analysis_1, pdb="input.pdb", CSP=True, Int=False)
```

**CSP threshold (`cutoff`)**, based on iterative sigma clipping (Schumann et al., *J. Biomol. NMR* 2007): CSPs above 3σ are left out until σ stops changing (σ₀). σ starts from the median, so strong shifts do not raise the threshold, even if up to about half of the residues shift.

| `cutoff` | Line |
|---|---|
| `"sigma"` (default) | 1σ₀ of each spectrum (`cutoff_sigma=2` is stricter) |
| `"lowest"` | smallest σ₀ of the analysis for all spectra; σ₀ is printed for every spectrum. Use it for spectra measured under the same conditions: real shifts only raise σ₀ |
| `0.02` | fixed value in ppm, e.g. the CSP between two reference spectra |
| `None` | no line |

**Structures (`csp_to_pdb`):**
* The structure is searched in `input/` (sub-folders like `pdb="ASF1A/input.pdb"` work).
* All spectra of a metric share one colour scale (`common_scale=False`: one per spectrum, `max_val=...`: fixed).
* Grey: no data (prolines, unassigned, no peak in the reference, other chains). Purple: disappeared peaks.
* Several chains: NEF chain codes are matched to the PDB chains, or choose one with `chain="B"`.

**Plot styles:** all looks (sizes, fonts, colours, formats, dpi) are in `PLOT_STYLES` at the top of `extract_functions/plotting.py`.

```python
ef.set_style("paper")                                   # Arial, no titles, PNG + SVG
ef.set_style("default", show=False, formats=["png", "svg"])
ef.PLOT_STYLES["poster"] = {"label_size": 20}           # own style: only the changed values
```

Arguments of the plot functions (e.g. `color_csp="navy"`, `show_plot=False`) always win over the style.

## 4. Dynamics (T1, T2, hetNOE)

The delays are not in the NEF: give one per spectrum, in the same order. Repeated delays define the error bars.

```python
t2 = ef.fit_relaxation(all_peaks, delays=[17, 34, 51, 85, 136, 17], spectra=[0, 1, 2, 3, 4, 5],
                       experiment="T2", project_data=project_data, align=True)
noe = ef.calc_hetnoe(all_peaks, sat=12, ref=13, project_data=project_data)

ef.plot_relaxation_curves(t2)              # every decay with its fit
ef.plot_relaxation_rates(t2)               # R2 and T2 per residue
ef.plot_dynamics_overview([t1, t2, noe])   # stacked R1 / R2 / hetNOE
ef.csp_to_pdb(t2, pdb="input.pdb")
```

Rates in s⁻¹, times in ms. `model="exp3"` adds an offset. hetNOE: folded ~0.7–0.85, flexible regions 0.5 to −1; values far above 1 mean that sat and ref are swapped.

## 5. CheSPI secondary structure

[CheSPI](https://github.com/protein-nmr/CheSPI) (Nielsen & Mulder, *J. Biomol. NMR* 2021, [doi:10.1007/s10858-021-00374-w](https://doi.org/10.1007/s10858-021-00374-w)): populations, CheZOD Z-scores and DSSP predictions. Please cite it. It is downloaded on the first run (fixed version, checksum).

```python
chespi = ef.run_chespi(all_sequences, all_shifts, output_dir=out_dir / "CheSPI",
                       pH=7.0, temperature=298, ionic_strength=0.15)
ef.plot_chespi(chespi["default"])
```

* Set the sample conditions: they are not in the NEF and define the random coil shifts.
* One folder per shift list (and chain): `chespi_results.xlsx`, plots, PyMOL colours.
* H/N shifts alone work, but CA/CB/CO give much more reliable results.

## 6. CYANA export

```python
ef.export_cyana_project(all_sequences, all_shifts, all_peaks, output_dir=out_dir / "cyana")
```

CYANA has no chain codes. Chains of one shift list that share residue numbers (e.g. constructs) get one `.prot` file each; a warning appears if a `.seq` file or a peak list mixes such chains. For a complex in one CYANA calculation renumber the chains first (e.g. in CCPN).

## 7. Noise for the error bars

Error bars need the **SD of the spectral noise**. In CCPN: **Estimate Noise** (`EN`) → **SD** → **Set Noise Level**, for every spectrum separately. The SD is then stored in the NEF and used automatically.

* Do **not** use the *Noise Level* (contour base = mean + 3.5·SD): the errors would be 3.5× too large.
* Without a NEF value: `noise=` as one number, a list (one per spectrum) or a dict `{name or menu number: SD}`; hetNOE: `(sat, ref)`.
* T1/T2 use the repeated delays (NEF SD only with `use_nef_noise=True`).
* A summary after each analysis shows which SD was used.

## 📝 License

MIT. CheSPI is not part of this repository and keeps its authors' terms.
