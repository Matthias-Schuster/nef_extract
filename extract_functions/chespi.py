import contextlib
import hashlib
import random
import re
import runpy
import ssl
import sys
import types
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .cyana import _chain_key
from .utils import get_one_letter, parse_sequence_code

# =============================================================================
# CheSPI (Nielsen & Mulder, J. Biomol. NMR 2021, doi 10.1007/s10858-021-00374-w)
#
# CheSPI is not installable and has no license file, so it is not part of this
# repository: run_chespi() downloads the NMR-STAR 3.1 version of the script
# (POKY team, chespi_for_nmrstar31.py) from GitHub into external/CheSPI/ and runs
# it unchanged in an isolated way (own working folder, log file, no plot window,
# SSL and random state of your Python session restored afterwards).
# =============================================================================

CHESPI_COMMIT = "1e6a4cd2fabc335cdc2951aa8490424d9e69c9e1"  # protein-nmr/CheSPI, 2023-08-11
CHESPI_SCRIPT = "chespi_for_nmrstar31.py"
CHESPI_SHA256 = "3c1fd61998284f20aa650b86a9cb47eaf53bf8f596a9b86197158cfcbd3cd1d1"
CHESPI_URL = (
    f"https://raw.githubusercontent.com/protein-nmr/CheSPI/{CHESPI_COMMIT}/{CHESPI_SCRIPT}"
)
DEFAULT_CHESPI_DIR = Path(__file__).resolve().parents[1] / "external" / "CheSPI"

STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

# NEF atom names -> names used by CheSPI (BMRB). CheSPI averages HA2/HA3 (Gly) and
# HB2/HB3 itself; all other atoms are not used and therefore not written.
CHESPI_ATOMS = {
    "H": "H",
    "N": "N",
    "C": "C",
    "CA": "CA",
    "CB": "CB",
    "HA": "HA",
    "HA2": "HA2",
    "HA3": "HA3",
    "HAx": "HA2",
    "HAy": "HA3",
    "HA%": "HA",
    "HB": "HB",
    "HB2": "HB2",
    "HB3": "HB3",
    "HBx": "HB2",
    "HBy": "HB3",
    "HB%": "HB",
}

SS8_CLASSES = ["H", "G", "I", "E", "-", "T", "S", "B"]  # CheSPI order (DSSP)


# =============================================================================
# 1. Download
# =============================================================================


def get_chespi(chespi_dir=None, update=False):
    """
    Returns the path of the CheSPI script, downloads it first if needed.

    The script is taken from a fixed commit of github.com/protein-nmr/CheSPI and
    checked with its SHA-256 sum. ``update=True`` downloads it again.
    Default folder: ``<nef_extract>/external/CheSPI/`` (not part of git).
    """
    chespi_dir = Path(chespi_dir) if chespi_dir else DEFAULT_CHESPI_DIR
    script = chespi_dir / CHESPI_SCRIPT

    if script.exists() and not update:
        return script

    chespi_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading CheSPI ({CHESPI_COMMIT[:7]}) -> {script}")
    with urllib.request.urlopen(CHESPI_URL, timeout=60) as response:
        data = response.read()

    digest = hashlib.sha256(data).hexdigest()
    if digest != CHESPI_SHA256:
        raise RuntimeError(
            f"Downloaded CheSPI script has an unexpected checksum ({digest}), not saved."
        )

    tmp = script.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(script)
    return script


# =============================================================================
# 2. Input: NEF shift list -> NMR-STAR 3.1
# =============================================================================


def _safe_name(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(name)).strip("_") or "shifts"


def _chain_sequence(sequences_dict, chain):
    """Sequence DataFrame of one chain (from any of the NEF sequence tables)."""
    for df in sequences_dict.values():
        if chain is None or "chain_code" not in df.columns:
            continue
        sub = df[df["chain_code"].apply(_chain_key) == _chain_key(chain)]
        if not sub.empty:
            if "index" in sub.columns:
                sub = sub.sort_values("index")
            return sub.reset_index(drop=True)
    # Single sequence without chain codes
    if len(sequences_dict) == 1:
        return next(iter(sequences_dict.values())).reset_index(drop=True)
    return None


def _build_sequence(seq_df):
    """
    Residue numbers and one-letter codes of a chain. Non-standard residues at the
    termini are removed (CheSPI only knows the 20 amino acids).
    """
    codes = [parse_sequence_code(v) for v in seq_df["sequence_code"]]
    letters = [get_one_letter(v) for v in seq_df["residue_name"]]
    residues = [(int(c), aa) for c, aa in zip(codes, letters) if pd.notna(c)]

    while residues and residues[0][1] not in STANDARD_AA:
        residues.pop(0)
    while residues and residues[-1][1] not in STANDARD_AA:
        residues.pop()

    inside = [f"{aa}{c}" for c, aa in residues if aa not in STANDARD_AA]
    if inside:
        raise ValueError(f"non-standard residues inside the sequence: {', '.join(inside)}")
    if len({c for c, _ in residues}) != len(residues):
        raise ValueError("duplicate residue numbers in the sequence")
    if len(residues) < 10:
        raise ValueError("CheSPI needs at least 10 residues")
    return [c for c, _ in residues], "".join(aa for _, aa in residues)


def _check_numbering(df, codes, sequence):
    """
    Stops if the residue names of the shifts do not fit the sequence (e.g. sequence
    numbered 1-151 but shifts 121-271): CheSPI would use the shifts for the wrong residues.
    """
    named = df[df["residue_name"].notna()] if "residue_name" in df.columns else df.iloc[:0]
    names = {int(n): get_one_letter(r) for n, r in zip(named["seq_num"], named["residue_name"])}
    letters = dict(zip(codes, sequence))
    common = [n for n in names if n in letters and names[n] != "X"]
    wrong = [n for n in common if names[n] != letters[n]]
    if len(names) < 3:
        return
    # fine if the names fit and most shift residues are in the sequence
    if len(wrong) <= max(1, 0.05 * len(common)) and len(common) >= 0.5 * len(names):
        return
    # numbering offset that makes the residue names fit
    best, best_hits = None, 0
    for off in range(min(codes) - max(names), max(codes) - min(names) + 1):
        hits = sum(1 for n, aa in names.items() if letters.get(n + off) == aa)
        if hits > best_hits:
            best, best_hits = off, hits
    hint = ""
    if best and best_hits >= 0.9 * len(names):
        hint = (f" They fit if the shift numbers are shifted by {best:+d} "
                f"(numbering of the sequence and the shifts differs in the NEF).")
    if common:
        detail = (f"{len(wrong)} of {len(common)} residues, "
                  f"{len(names) - len(common)} outside the sequence")
    else:
        detail = f"none of the {len(names)} residues is in the sequence"
    raise ValueError(f"residue names of the shifts do not fit the sequence ({detail})." + hint)


def _prepare_shifts(shift_df, chain, codes, sequence=None):
    """
    Shifts of one chain with the CheSPI atom names and the position (1..N) in the
    sequence. Like export_cyana_prot: '@' rows are removed, the CCPN i-1 names
    ('3-1') only fill gaps. With ``sequence`` the residue names are checked.
    """
    df = shift_df
    if "chain_code" in df.columns:
        df = df[df["chain_code"].apply(_chain_key) == _chain_key(chain)]
    df = df[~df["sequence_code"].astype(str).str.startswith("@", na=False)].copy()

    df["seq_num"] = df["sequence_code"].apply(parse_sequence_code)
    df["chespi_atom"] = df["atom_name"].astype(str).map(CHESPI_ATOMS)
    df = df.dropna(subset=["seq_num", "chespi_atom", "value"])

    seq_str = df["sequence_code"].astype(str)
    is_i_minus_1 = seq_str.str.fullmatch(r"\s*-?\d+(?:\.0+)?\s*-\s*\d+\s*", na=False)
    df = pd.concat([df[~is_i_minus_1], df[is_i_minus_1]])
    df = df.drop_duplicates(subset=["seq_num", "chespi_atom"])
    if sequence is not None:
        _check_numbering(df[~is_i_minus_1.reindex(df.index, fill_value=False)], codes, sequence)

    position = {c: i + 1 for i, c in enumerate(codes)}
    df["position"] = df["seq_num"].map(position)
    dropped = df["position"].isna().sum()
    if dropped:
        print(f"   ⚠️  {dropped} shifts outside the sequence ignored")
    df = df.dropna(subset=["position"])
    df["position"] = df["position"].astype(int)
    return df.sort_values(["position", "chespi_atom"])


def write_chespi_star(shifts, sequence, path, name, pH, temperature, ionic_strength):
    """
    Minimal NMR-STAR 3.1 file for chespi_for_nmrstar31.py. The shift loop must be
    the last block: CheSPI reads every line after its header as a shift.
    """
    aa3 = {
        "A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE",
        "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS", "L": "LEU",
        "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG",
        "S": "SER", "T": "THR", "V": "VAL", "W": "TRP", "Y": "TYR",
    }
    lines = [
        f"data_{name}",
        "",
        "save_entity_1",
        "   loop_",
        "      _Entity_comp_index.ID",
        "      _Entity_comp_index.Comp_ID",
    ]
    lines += [f"      {i:4d}  {aa3[aa]}" for i, aa in enumerate(sequence, start=1)]
    lines += [
        "   stop_",
        "save_",
        "",
        "save_sample_conditions_1",
        "   loop_",
        "      _Sample_condition_variable.Type",
        "      _Sample_condition_variable.Val",
        "      _Sample_condition_variable.Val_units",
        f"      pH                {pH:.2f}   pH",
        f"      temperature       {temperature:.1f}  K",
        "      pressure          1.0    atm",
        f"      'ionic strength'  {ionic_strength:.3f}  M",
        "   stop_",
        "save_",
        "",
        "save_assigned_chem_shift_list_1",
        "   loop_",
        "      _Atom_chem_shift.ID",
        "      _Atom_chem_shift.Seq_ID",
        "      _Atom_chem_shift.Comp_ID",
        "      _Atom_chem_shift.Atom_ID",
        "      _Atom_chem_shift.Atom_type",
        "      _Atom_chem_shift.Val",
        "      _Atom_chem_shift.Val_err",
        "      _Atom_chem_shift.Ambiguity_code",
    ]
    for idx, (_, row) in enumerate(shifts.iterrows(), start=1):
        pos, atom = int(row["position"]), row["chespi_atom"]
        err = pd.to_numeric(row.get("value_uncertainty", np.nan), errors="coerce")
        err = f"{err:.3f}" if pd.notna(err) and err > 0 else "."
        lines.append(
            f"      {idx:5d}  {pos:4d}  {aa3[sequence[pos - 1]]}  {atom:<4s}  {atom[0]}"
            f"  {float(row['value']):8.3f}  {err}  1"
        )
    lines += ["   stop_", "save_", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# 3. Run the CheSPI script (isolated)
# =============================================================================


# Files CheSPI writes into its working folder (removed before a new run, so that no
# result of an earlier run with other conditions or shifts is read)
CHESPI_OUTPUT = ["*_chespi.str", "cheSPIplot*", "chespi.log", "colCheSPI*", "colors*.txt",
                 "components*.txt", "max3_*", "max8_*", "outPOTENCI_*", "outpepKalc_*",
                 "populations*.txt", "probs3_*", "probs8_*", "shifts*.txt", "short3_*",
                 "short8_*"]


def _clean_work_dir(work_dir):
    for pattern in CHESPI_OUTPUT:
        for f in work_dir.glob(pattern):
            if f.is_file():
                f.unlink()


def _run_chespi_script(script, star_file, sequence, pH, temperature, ionic_strength,
                       physical_state, seed):
    """
    Runs the CheSPI script on ``star_file`` inside its folder. Output (stdout and
    stderr) goes to chespi.log. Restores working folder, sys.argv, SSL context,
    random state and open figures afterwards.
    """
    import matplotlib.pyplot as plt
    import pylab

    work_dir = star_file.parent
    log = work_dir / "chespi.log"

    old_argv = sys.argv
    old_ssl = ssl._create_default_https_context  # CheSPI disables SSL checks globally
    old_show = pylab.show
    old_random, old_np_random = random.getstate(), np.random.get_state()
    old_figs = set(plt.get_fignums())

    # requests_html is only needed for BMRB downloads (not used here)
    stub_added = "requests_html" not in sys.modules
    if stub_added:
        stub = types.ModuleType("requests_html")

        def _no_download(*args, **kwargs):
            raise RuntimeError("BMRB download is not supported in nef_extract")

        stub.HTMLSession = _no_download
        sys.modules["requests_html"] = stub

    try:
        sys.argv = [str(script), star_file.name]
        pylab.show = lambda *args, **kwargs: None
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        plt.figure(figsize=(12, 10))  # CheSPI draws into the current figure

        with contextlib.chdir(work_dir), open(log, "w") as fh, \
                contextlib.redirect_stdout(fh), contextlib.redirect_stderr(fh):
            runpy.run_path(
                str(script),
                run_name="__main__",
                init_globals={
                    "sequence": sequence,
                    "pH": float(pH),
                    "temperature": float(temperature),
                    "ionic_strength": float(ionic_strength),
                    "atm": 1.0,
                    "physical_state": physical_state,
                },
            )
    except SystemExit as exc:
        raise RuntimeError(f"CheSPI stopped ({exc}), see {log}") from None
    except Exception as exc:
        raise RuntimeError(f"CheSPI failed ({type(exc).__name__}: {exc}), see {log}") from exc
    finally:
        sys.argv = old_argv
        ssl._create_default_https_context = old_ssl
        pylab.show = old_show
        random.setstate(old_random)
        np.random.set_state(old_np_random)
        if stub_added:
            sys.modules.pop("requests_html", None)
        for num in set(plt.get_fignums()) - old_figs:
            plt.close(num)
    return log


# =============================================================================
# 4. Read the CheSPI output
# =============================================================================


def _read_rows(path, ncols, label_col=False):
    """'AA pos v1 v2 ...' (label_col: 'AA pos label v1 v2') -> {pos: [values]}."""
    data = {}
    if not path.exists():
        return data
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) < 2 + ncols:
            continue
        try:
            pos = int(p[1])
            if label_col:
                data[pos] = [p[2]] + [float(v) for v in p[3:2 + ncols]]
            else:
                data[pos] = [float(v) for v in p[2:2 + ncols]]
        except ValueError:
            continue
    return data


def _read_shifts(path):
    """shifts<ID>.txt -> ({atom: {pos: SCS}}, {atom: re-referencing offset})."""
    scs, offsets = {}, {}
    if not path.exists():
        return scs, offsets
    for line in path.read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "off" and len(p) >= 3:
            offsets[p[1]] = float(p[2])
        elif len(p) >= 5:
            try:
                scs.setdefault(p[1], {})[int(p[0])] = float(p[-1])
            except ValueError:
                continue
    return scs, offsets


def _check_assignment(shifts, work_dir, min_n=10, ratio=0.6):
    """
    Checks whether the C', CA, CB and N shifts fit the random coil shifts (POTENCI) of
    their own residue clearly worse than those of the previous or next residue. This
    finds assignments that are shifted by one residue (e.g. C' from a CON spectrum on
    residue i instead of i-1). Returns a list of warnings.
    """
    files = list(work_dir.glob("outPOTENCI_*.txt"))
    if not files:
        return []
    lines = max(files, key=lambda f: f.stat().st_mtime).read_text().splitlines()
    header = lines[0].lstrip("#").split()
    rc = {}
    for line in lines[1:]:
        p = line.split()
        if len(p) != len(header):
            continue
        for atom, val in zip(header[2:], p[2:]):
            try:
                if float(val) != 0.0:
                    rc[(int(p[0]), atom)] = float(val)
            except ValueError:
                pass

    warnings = []
    names = {"C": "C'", "CA": "CA", "CB": "CB", "N": "N"}
    for atom, label in names.items():
        sub = shifts[shifts["chespi_atom"] == atom]
        obs = dict(zip(sub["position"], sub["value"].astype(float)))
        med = {}
        for k in (-1, 0, 1):
            dev = [abs(v - rc[(pos + k, atom)]) for pos, v in obs.items()
                   if (pos + k, atom) in rc and (pos, atom) in rc]
            if len(dev) >= min_n:
                med[k] = float(np.median(dev))
        if 0 not in med:
            continue
        best = min(med, key=med.get)
        if best != 0 and med[best] < ratio * med[0]:
            which = "previous residue (i-1)" if best == -1 else "next residue (i+1)"
            warnings.append(
                f"{label} shifts fit the random coil of the {which} better than their own "
                f"residue (median deviation {med[best]:.2f} vs {med[0]:.2f} ppm): "
                f"assignment shifted by one residue? Results unreliable."
            )
    return warnings


# Weights of the nuclei in CheSPI (refined_weights in the script); the offsets in the
# log are in units of shift / weight
CHESPI_WEIGHTS = {"C": 0.1846, "CA": 0.1982, "CB": 0.1544, "HA": 0.02631, "H": 0.06708,
                  "N": 0.4722, "HB": 0.02154}


def _applied_offsets(log_path, run_id, file_offsets):
    """
    Re-referencing offsets (ppm) that CheSPI really applied for the components.

    CheSPI runs its shift analysis several times: 'ofcor' / 'nocor' estimate offsets,
    the final run ('ofcornew' / 'nocornew') applies the offsets of 'ofcor' / 'nocor'.
    The 'off' lines in shifts<ID>.txt are new estimates of that final run and can differ
    slightly, so the applied values are read from the log. Falls back to the file values
    if the log has no such lines.
    """
    if not log_path.exists():
        return file_offsets
    lines = log_path.read_text().splitlines()
    final = None
    for line in lines:
        p = line.split()
        if len(p) >= 2 and p[-2] == run_id and p[-1] in ("ofcornew", "nocornew"):
            final = p[-1][:-3]  # 'ofcor' or 'nocor'
    if final is None:
        return file_offsets
    applied = {atom: 0.0 for atom in file_offsets}
    for line in lines:
        p = line.split()
        # using offset correction: AT offset adAIC n ID label
        if line.startswith("using offset correction:") and len(p) >= 8 \
                and p[-2] == run_id and p[-1] == final and p[3] in CHESPI_WEIGHTS:
            applied[p[3]] = round(float(p[4]) * CHESPI_WEIGHTS[p[3]], 4)
    return applied


def _read_colors(path):
    """colors<ID>.txt -> {pos: (r, g, b)} with values 0-255."""
    colors = {}
    if not path.exists():
        return colors
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) >= 5:
            colors[int(p[0])] = tuple(int(v) for v in p[2:5])
    return colors


def _collect_results(work_dir, run_id, color_id, codes, sequence):
    """All CheSPI text files -> one DataFrame per residue (original numbering)."""
    pops = _read_rows(work_dir / f"populations{run_id}.txt", 4)       # H, T, N, E
    comps = _read_rows(work_dir / f"components{run_id}.txt", 4)       # Z, PC1, PC2, PC3
    probs8 = _read_rows(work_dir / f"probs8_{run_id}.txt", 8)
    probs3 = _read_rows(work_dir / f"probs3_{run_id}.txt", 3)         # H, S, C
    max8 = _read_rows(work_dir / f"max8_{run_id}.txt", 3, label_col=True)
    max3 = _read_rows(work_dir / f"max3_{run_id}.txt", 3, label_col=True)
    scs, file_offsets = _read_shifts(work_dir / f"shifts{run_id}.txt")
    offsets = _applied_offsets(work_dir / "chespi.log", run_id, file_offsets)
    colors = _read_colors(work_dir / f"colors{color_id}.txt")

    def get(dct, pos, i):
        return dct[pos][i] if pos in dct else np.nan

    rows = []
    for pos, (code, aa) in enumerate(zip(codes, sequence), start=1):
        row = {"sequence_code": code, "res_single": aa}
        for i, key in enumerate(["CheZOD_Z", "PC1", "PC2", "PC3"]):
            row[key] = get(comps, pos, i)
        for i, key in enumerate(["P_helix", "P_turn", "P_coil", "P_extended"]):
            row[key] = get(pops, pos, i)
        for i, key in enumerate(["helix", "strand", "coil"]):
            row[f"P3_{key}"] = get(probs3, pos, i)
        for i, key in enumerate(SS8_CLASSES):
            row[f"P8_{key}"] = get(probs8, pos, i)
        # SS3 / SS8 = CheSPI prediction (best path of its genetic algorithm). CheSPI writes
        # it together with the probability of the most probable class, which can be another
        # class; use the probability of the predicted class instead
        row["SS3"] = get(max3, pos, 0)
        row["SS3_prob"] = row.get({"H": "P3_helix", "S": "P3_strand", "C": "P3_coil"}
                                  .get(row["SS3"], ""), np.nan)
        row["SS8"] = get(max8, pos, 0)
        row["SS8_prob"] = row.get(f"P8_{row['SS8']}", np.nan)
        # CheSPI writes observed - POTENCI without its re-referencing; subtract the
        # offsets so that the values are the ones CheSPI used for the components
        for atom in ["CA", "CB", "C", "N", "H", "HA", "HB"]:
            if atom in scs:
                row[f"SCS_{atom}"] = scs[atom].get(pos, np.nan) - offsets.get(atom, 0.0)
        rgb = colors.get(pos)
        row["CheSPI_color"] = "#%02x%02x%02x" % rgb if rgb else np.nan
        if pos not in comps:
            # no shifts in the 3-residue window: CheSPI still guesses SS3/SS8 from the
            # sequence alone (posterior 0); leave these residues empty
            for key in row:
                if key.startswith(("SS3", "SS8", "P3_", "P8_", "CheSPI_color")):
                    row[key] = np.nan
        rows.append(row)

    return pd.DataFrame(rows), offsets


def _write_pml(df, path, name):
    """PyMOL script with the CheSPI colours, original residue numbers."""
    prefix = f"chespi_{_safe_name(name)}"
    lines = ["color grey80"]
    for _, row in df.dropna(subset=["CheSPI_color"]).iterrows():
        hexstr = row["CheSPI_color"].lstrip("#")
        rgb = [int(hexstr[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        code = int(row["sequence_code"])
        lines.append(f"set_color {prefix}_{code}, [{rgb[0]:.3f}, {rgb[1]:.3f}, {rgb[2]:.3f}]")
        lines.append(f"color {prefix}_{code}, resi {code}")
    Path(path).write_text("\n".join(lines) + "\n")


# =============================================================================
# 5. Main function
# =============================================================================


def run_chespi(
    sequences_dict,
    shifts_dict,
    output_dir,
    shift_lists=None,
    pH=7.0,
    temperature=298.0,
    ionic_strength=0.15,
    physical_state="native",
    plots=True,
    show_plot=None,
    seed=0,
    chespi_dir=None,
    update=False,
):
    """
    Runs CheSPI (secondary structure populations, CheZOD Z-scores, DSSP 3/8-state
    probabilities) for every chemical shift list of the NEF file.

    Each shift list (and chain) gets its own folder ``output_dir/<shift list>/``:
      * ``chespi_results.xlsx``: one row per residue (sheets CheSPI and Info)
      * ``colCheSPI_<name>.pml``: CheSPI colours for PyMOL (your residue numbers)
      * ``00_summary/``, ``01_secondary_shifts/``, ``02_CheSPI/``: plots (plots=True)
      * ``chespi_files/``: input .str, chespi.log and the original CheSPI output

    Parameters
    ----------
    sequences_dict, shifts_dict : from extract_all_nef_data
    shift_lists : None (all) or a list of shift list names
    pH, temperature (K), ionic_strength (M) : sample conditions for the random coil
        shifts (POTENCI). They are not stored in the NEF file.
    physical_state : passed to CheSPI ('native' as in CheSPI)
    plots, show_plot : save the plots / also show them (e.g. in the Spyder plot pane).
        show_plot=None follows the plot style (ef.set_style(..., show=...), default
        True); up to 17 figures per shift list, show_plot=False only saves them.
    seed : random seed for the 8-state prediction (genetic algorithm) so that repeated
        runs give the same result; None = not fixed. Your session's random state is
        restored afterwards.
    chespi_dir, update : folder of the downloaded CheSPI script / download again

    Returns
    -------
    dict {name: DataFrame}. CheSPI renumbers internally (1..N); all results use your
    residue numbers again. Shift lists that fail are skipped with a warning.

    Notes
    -----
    Populations: helix, turn, coil (non-folded) and extended, sum = 1.
    CheZOD Z-score: < 3 disordered, 3-8 partially ordered, > 8 ordered.
    PC1 > 0 helical, < 0 extended; PC2 < 0 turn-like.
    CheSPI re-references the shifts if this improves the fit (offsets in the Info sheet).
    Please cite: Nielsen & Mulder, J. Biomol. NMR 75, 273-291 (2021).
    """
    print("\n--- CheSPI ---")
    script = get_chespi(chespi_dir, update=update)
    output_dir = Path(output_dir)

    names = list(shifts_dict) if shift_lists is None else list(shift_lists)
    missing = [n for n in names if n not in shifts_dict]
    if missing:
        raise KeyError(f"Shift lists not found: {missing}. Available: {list(shifts_dict)}")

    results = {}
    for list_name in names:
        shift_df = shifts_dict[list_name]

        # Chains with assigned shifts in this list
        if "chain_code" in shift_df.columns:
            assigned = ~shift_df["sequence_code"].astype(str).str.startswith("@", na=False)
            chains = shift_df.loc[assigned, "chain_code"].apply(_chain_key)
            chains = [c for c in chains.value_counts().index if c]
        else:
            chains = [None]
        if not chains:
            print(f"⚠️  {list_name}: no assigned shifts, skipped")
            continue

        for chain in chains:
            name = list_name if len(chains) == 1 else f"{list_name}_{chain}"
            safe = _safe_name(name)
            try:
                seq_df = _chain_sequence(sequences_dict, chain)
                if seq_df is None:
                    raise ValueError(f"no sequence found for chain '{chain}'")
                codes, sequence = _build_sequence(seq_df)
                shifts = _prepare_shifts(shift_df, chain, codes, sequence)
                if shifts.empty:
                    raise ValueError("no backbone shifts (H, N, C, CA, CB, HA, HB)")

                list_dir = output_dir / safe
                work_dir = list_dir / "chespi_files"
                work_dir.mkdir(parents=True, exist_ok=True)
                _clean_work_dir(work_dir)
                star_file = work_dir / f"{safe}.str"
                write_chespi_star(shifts, sequence, star_file, safe,
                                  pH, temperature, ionic_strength)

                counts = shifts["chespi_atom"].value_counts()
                print(f"▶ {name} (chain {chain}, residues {codes[0]}-{codes[-1]}): "
                      + ", ".join(f"{a} {n}" for a, n in counts.items()))
                if not counts.index.isin(["CA", "CB", "C"]).any():
                    print("   ⚠️  only H/N shifts: CheSPI is much less reliable without "
                          "CA/CB/CO, check the re-referencing offsets")

                _run_chespi_script(script, star_file, sequence, pH, temperature,
                                   ionic_strength, physical_state, seed)

                df, offsets = _collect_results(work_dir, f"{safe}_chespi", safe, codes, sequence)
                if df["P_helix"].isna().all():
                    raise RuntimeError(f"CheSPI wrote no results, see {work_dir / 'chespi.log'}")
                checks = _check_assignment(shifts, work_dir)
                for warning in checks:
                    print(f"   ⚠️  {warning}")

                df.attrs = {
                    "name": name,
                    "chain": chain,
                    "output_dir": str(list_dir),
                    "offsets": offsets,
                    "warnings": checks,
                    "conditions": {"pH": pH, "temperature": temperature,
                                   "ionic_strength": ionic_strength},
                }

                info = pd.DataFrame(
                    [
                        ("shift list", list_name),
                        ("chain", chain),
                        ("residues", f"{codes[0]}-{codes[-1]} ({len(codes)})"),
                        ("pH", pH),
                        ("temperature (K)", temperature),
                        ("ionic strength (M)", ionic_strength),
                        ("physical state", physical_state),
                        ("seed", seed),
                        ("shifts used", ", ".join(f"{a} {n}" for a, n in counts.items())),
                    ]
                    + [(f"re-referencing offset {a} (ppm)", v) for a, v in offsets.items()]
                    + [("assignment check", w) for w in checks or ["OK (no shifted assignment found)"]]
                    + [
                        ("SCS_* columns", "observed - POTENCI random coil - re-referencing "
                                          "offset (the values CheSPI uses)"),
                        ("CheZOD_Z", "order: >= 8 fully formed structure (CheSPI 2021: "
                                     "< 8 disordered), 3-8 partially formed, < 3 disordered "
                                     "(CheZOD, Nielsen & Mulder 2016); fully formed helix / "
                                     "strand about 13-15"),
                        ("PC1", "> 0 helical, < 0 extended, ~0 disordered"),
                        ("PC2", "< 0 turn-like, > 0 regular helix or strand"),
                        ("P_helix/turn/extended/coil", "populations of DSSP G/H/I, T, E/B "
                                                       "and S/coil ('non-folded'), sum = 1"),
                        ("P8_*", "DSSP 8-state probabilities: H alpha, G 3-10, I pi helix, "
                                 "E strand, B bridge, T turn, S bend, - coil"),
                        ("SS3 / SS8", "CheSPI prediction (best path of its genetic algorithm) "
                                      "and its probability; can differ from the most "
                                      "probable class in P3_* / P8_*"),
                    ]
                    + [
                        ("CheSPI version", f"protein-nmr/CheSPI {CHESPI_COMMIT[:7]} ({CHESPI_SCRIPT})"),
                        ("citation", "Nielsen & Mulder, J. Biomol. NMR 75, 273-291 (2021)"),
                    ],
                    columns=["parameter", "value"],
                )
                with pd.ExcelWriter(list_dir / "chespi_results.xlsx") as writer:
                    df.to_excel(writer, sheet_name="CheSPI", index=False)
                    info.to_excel(writer, sheet_name="Info", index=False)
                _write_pml(df, list_dir / f"colCheSPI_{safe}.pml", name)

                if plots:
                    from .plotting import plot_chespi
                    plot_chespi(df, output_dir=list_dir, show_plot=show_plot)

                off_txt = ", ".join(f"{a} {v:+.3f}" for a, v in offsets.items() if abs(v) > 0)
                print(f"   ✅ {list_dir}" + (f"  (re-referenced: {off_txt} ppm)" if off_txt else ""))
                results[name] = df

            except (ValueError, RuntimeError) as exc:
                print(f"⚠️  {name}: {exc} -> skipped")

    print("--------------\n")
    return results
