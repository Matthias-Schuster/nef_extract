import pandas as pd
import numpy as np
from pathlib import Path

from .utils import parse_sequence_code

# =============================================================================
# CYANA / Xeasy Export Functions
# =============================================================================


def _chain_key(chain):
    """Chain code as text ('A', 1.0 -> '1'); '' for missing or unassigned ('@-') chains."""
    if pd.isna(chain):
        return ""
    try:
        chain = str(int(float(chain)))
    except (TypeError, ValueError):
        chain = str(chain).strip()
    return "" if chain.startswith("@") else chain


def _chain_numbers(df, chain_col, seq_col):
    """Yields (chain, residue number) of every row (only numeric residue numbers)."""
    if chain_col not in df.columns or seq_col not in df.columns:
        return
    for chain, seq in zip(df[chain_col], df[seq_col]):
        num = parse_sequence_code(seq)
        chain = _chain_key(chain)
        if chain and pd.notna(num):
            yield chain, int(num)


def _chain_ranges(pairs, ranges=None):
    """{chain: (min, max)} of (chain, number) pairs, in order of appearance."""
    ranges = {} if ranges is None else ranges
    for chain, num in pairs:
        lo, hi = ranges.get(chain, (num, num))
        ranges[chain] = (min(lo, num), max(hi, num))
    return ranges


def _overlapping(ranges):
    """True if at least two chains share residue numbers."""
    chains = list(ranges)
    return any(
        ranges[a][0] <= ranges[b][1] and ranges[b][0] <= ranges[a][1]
        for i, a in enumerate(chains) for b in chains[i + 1:]
    )


def _peak_pairs(df):
    """(chain, number) of every assigned dimension of a peak list."""
    dims = len(df.attrs.get("dimensions", [])) or 1
    for i in range(1, dims + 1):
        yield from _chain_numbers(df, f"chain_code_{i}", f"sequence_code_{i}")


_CHAIN_HINT = ("CYANA has no chain codes: for a joint calculation renumber the chains "
               "(e.g. in CCPN) so that they do not overlap.")


def export_cyana_seq(sequences_dict, output_dir="results/cyana_export"):
    """
    Exports protein sequence to CYANA .seq format.
    Format: <RES_NAME> <SEQ_NUM>
    Warns if a file contains several chains with the same residue numbers.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    for name, df in sequences_dict.items():
        filename = out_path / f"{name}.seq"
        with open(filename, "w") as f:
            for _, row in df.iterrows():
                res = str(row.get("residue_name", "")).strip()
                num = str(row.get("sequence_code", "")).strip()
                if res and num and num != "nan":
                    f.write(f"{res} {num}\n")

        if _overlapping(_chain_ranges(_chain_numbers(df, "chain_code", "sequence_code"))):
            print(f"ℹ️ {filename.name}: several chains with the same residue numbers – use the "
                  f".seq file of one chain. {_CHAIN_HINT}")

    print(f"✅ Exported {len(sequences_dict)} .seq files to {output_dir}/")


# NEF/CCPN atom names -> CYANA/XEASY nomenclature
CYANA_ATOM_MAP = {
    "H": "H",
    "N": "N",
    "C": "C",
    "CA": "CA",
    "CB": "CB",
    "ND2": "ND2",
    "ND1": "ND1",
    "NE2": "NE2",
    "CG": "CG",
    "CG1": "CG1",
    "CG2": "CG2",
    "CGx": "CG1",
    "CGy": "CG2",
    "CG%": "CG1",
    "CD": "CD",
    "CD1": "CD1",
    "CD2": "CD2",
    "CDx": "CD1",
    "CDy": "CD2",
    "CD%": "CD1",
    "CE": "CE",
    "CE1": "CE1",
    "CE2": "CE2",
    "CEx": "CE1",
    "CEy": "CE2",
    "CE%": "CE1",
    "HA": "HA",
    "HA%": "QA",
    "HAx": "HA2",
    "HAy": "HA3",
    "HB": "HB",
    "HBx": "HB2",
    "HBy": "HB3",
    "HB%": "QB",
    "HG": "HG",
    "HGx": "HG2",
    "HGy": "HG3",
    "HGx%": "QG1",
    "HGy%": "QG2",
    "HG%": "QG",
    "HG1x": "HG12",
    "HG1y": "HG13",
    "HG1%": "QG1",
    "HG2%": "QG2",
    "HDx": "HD2",
    "HDy": "HD3",
    "HDx%": "QD1",
    "HDy%": "QD2",
    "HD%": "QD",
    "HD1x": "HD12",
    "HD1": "HD1",
    "HD1y": "HD13",
    "HD1%": "QD1",
    "HD2%": "QD2",
    "HD2x": "HD21",
    "HD2y": "HD22",
    "HEx": "HE2",
    "HEy": "HE3",
    "HEx%": "QE1",
    "HEy%": "QE2",
    "HE%": "QE",
    "HE1x": "HE12",
    "HE1y": "HE13",
    "HE1%": "QE1",
    "HE2%": "QE2",
    "HE2x": "HE21",
    "HE2y": "HE22",
}

# Val and Leu: both methyl groups together are a double pseudo atom in CYANA
VAL_LEU_OVERRIDES = {
    "HG%": "QQG",
    "HD%": "QQD",
}

# Phe and Tyr: the ring protons are numbered like their carbons (HD1 on CD1, HE1 on CE1).
# The general map uses HDx -> HD2 / HEx -> HE2 (correct for CH2 groups of Pro, Arg, Lys),
# which would put HDx and CDx on different sides of the ring.
AROMATIC_OVERRIDES = {
    "HDx": "HD1",
    "HDy": "HD2",
    "HEx": "HE1",
    "HEy": "HE2",
}


def get_cyana_atom_name(atom_name, residue_name):
    """
    Maps NEF/standard atom names to CYANA/XEASY nomenclature.
    Applies the double pseudoatoms (QQG/QQD) for Valine and Leucine and the ring
    numbering of Phe/Tyr (HDx -> HD1 like CDx -> CD1).
    """
    res = str(residue_name).upper()
    atm = str(atom_name)

    if res in ("VAL", "LEU") and atm in VAL_LEU_OVERRIDES:
        return VAL_LEU_OVERRIDES[atm]
    if res in ("PHE", "TYR") and atm in AROMATIC_OVERRIDES:
        return AROMATIC_OVERRIDES[atm]
    return CYANA_ATOM_MAP.get(atm, atm)


def _prot_lines(df):
    """Lines of a CYANA .prot file (df with seq_num and cyana_atom)."""
    # Conflict Logic: Concat standard (>0) first, then fill gaps with special
    # Ensure 'i-1' math strings (like '3-1') are explicitly routed to the special dataframe
    seq_txt = df["sequence_code"].astype(str)
    is_math_string = seq_txt.str.contains("-", na=False) & ~seq_txt.str.startswith("-", na=False)

    standard = df[(df["seq_num"] > 0) & ~is_math_string]
    special = df[~df.index.isin(standard.index)]

    # This drop_duplicates logic handles the (2 CA) vs (3-1 CA) conflict
    merged = pd.concat([standard, special]).drop_duplicates(subset=["seq_num", "cyana_atom"])

    def format_line(row, idx):
        shift = f"{float(row.get('value', 0.0)):10.3f}"
        err_val = row.get("value_uncertainty", np.nan)
        if pd.notna(err_val) and str(err_val).strip() != "":
            err = f"{float(err_val):8.3f}"
        else:
            err = "   0.000"
        atom_name = f"{row.get('cyana_atom', ''):6}"
        seq = f"{int(row.get('seq_num', 0)):10}"
        return f"{str(idx + 1):5} {shift} {err} {atom_name} {seq}\n"

    return [format_line(row, i) for i, (_, row) in enumerate(merged.iterrows())]


def export_cyana_prot(shifts_dict, output_dir="results/cyana_export"):
    """
    Simplified CYANA .prot exporter using Pandas-native logic.
    1. Removes any row containing '@'.
    2. Converts the CCPN i-1 nomenclature ('3-1' -> 2), without eval().
    3. Merges special/negative shifts only if (SeqNum, Atom) is missing.
    4. Uses get_cyana_atom_name() for nomenclature mapping.
    5. Several chains with the same residue numbers in one shift list (e.g. different
       constructs or a complex) get one file per chain, <list>_<chain>.prot, so no
       shift is lost.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    n_files = 0
    for name, df in shifts_dict.items():
        # 1. Row-wise cleaning: Remove any row where sequence_code starts '@'
        df = df[~df["sequence_code"].astype(str).str.startswith("@", na=False)].copy()

        # 2. Transform Sequence Codes: convert the i-1 nomenclature like '3-1' -> 2
        chains = df["chain_code"] if "chain_code" in df.columns else pd.Series("", index=df.index)
        df["seq_num"] = df["sequence_code"].apply(parse_sequence_code)
        df = df.dropna(subset=["seq_num"])
        df["_chain"] = chains.loc[df.index].apply(_chain_key)

        # 3. Transform Atom Names: Apply CYANA mapping via helper
        blank = pd.Series("", index=df.index)
        df["cyana_atom"] = [
            get_cyana_atom_name(str(atm), str(res))
            for atm, res in zip(df.get("atom_name", blank), df.get("residue_name", blank))
        ]

        # 4. One file, or one file per chain if chains share residue numbers
        ranges = _chain_ranges(zip(df["_chain"], df["seq_num"].astype(int)))
        if _overlapping(ranges):
            # rows without chain code keep the name of the shift list
            files = {f"{name}_{c}" if c else name: df[df["_chain"] == c] for c in ranges}
            print(f"ℹ️ Shift list '{name}': chains {', '.join(ranges)} share residue numbers "
                  f"– one .prot file per chain. {_CHAIN_HINT}")
        else:
            files = {name: df}

        for file_name, part in files.items():
            with open(out_path / f"{file_name}.prot", "w") as f:
                f.writelines(_prot_lines(part))
            n_files += 1

    print(f"✅ Exported {n_files} .prot files to {output_dir}/")


def generate_xeasy_header(spectrum_type, dimensions):
    """
    Generates the XEASY header dynamically while preserving column order.
    Naming Rules:
      - 1D/2D: Uses base atom names (H, N, C). Homonuclear 2D uses H1, H2.
      - 3D+: Uses specific names (HN, HC) to distinguish directly attached protons.
      - Special Case: Two carbons are assigned C1, C2.
    """
    num_dimensions = len(dimensions)
    if num_dimensions == 0:
        return f"# Number of dimensions 0\n#FORMAT xeasy0D\n#SPECTRUM {spectrum_type}\n"

    # 1. Standardize base labels (strip isotopes)
    labels = [
        str(dim).upper().replace("15N", "N").replace("13C", "C").replace("1H", "H")
        for dim in dimensions
    ]

    # 2. Identify indices of specific atoms
    hydrogen_indices = [i for i, lbl in enumerate(labels) if lbl == "H"]
    carbon_indices = [i for i, lbl in enumerate(labels) if lbl == "C"]

    has_nitrogen = "N" in labels
    has_carbon = len(carbon_indices) > 0

    # Explicitly define our dimensionality threshold for HN/HC naming
    is_3d_or_higher = num_dimensions >= 3

    # 3. Apply assignment logic
    if len(carbon_indices) == 2:
        labels[carbon_indices[0]] = "C2"
        labels[carbon_indices[1]] = "C1"

        if len(hydrogen_indices) == 1:
            labels[hydrogen_indices[0]] = "H1"
        elif len(hydrogen_indices) >= 2:
            labels[hydrogen_indices[0]] = "H1"
            labels[hydrogen_indices[1]] = "H2"

    else:
        if len(hydrogen_indices) == 2:
            first_h_idx = hydrogen_indices[0]
            second_h_idx = hydrogen_indices[1]

            if is_3d_or_higher:
                labels[second_h_idx] = "H"
                if has_nitrogen:
                    labels[first_h_idx] = "HN"
                elif has_carbon:
                    labels[first_h_idx] = "HC"
                else:
                    labels[first_h_idx] = "H1"
                    labels[second_h_idx] = "H2"
            else:
                labels[first_h_idx] = "H1"
                labels[second_h_idx] = "H2"

        elif len(hydrogen_indices) == 1:
            h_idx = hydrogen_indices[0]

            if is_3d_or_higher:
                if has_nitrogen:
                    labels[h_idx] = "HN"
                elif has_carbon:
                    labels[h_idx] = "HC"
                else:
                    labels[h_idx] = "H"
            else:
                labels[h_idx] = "H"

    # 4. Build the header string sequentially
    iname_lines = "".join(f"#INAME {i+1} {lbl}\n" for i, lbl in enumerate(labels))
    header = (
        f"# Number of dimensions {num_dimensions}\n"
        f"#FORMAT xeasy{num_dimensions}D\n"
        f"{iname_lines}#SPECTRUM {spectrum_type} {' '.join(labels)}\n"
    )

    return header


def export_cyana_peaks(peak_dict, output_dir="results/cyana_export"):
    """
    Exports every peak list to CYANA / XEASY .peaks format (volume, or the height if
    there is no volume; CCPN peak id as peak number). Keeps the dimension order of the NEF.
    Warns if a peak list assigns several chains with the same residue numbers.
    """

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    types_map = {
        "HNCO": "HNCO",
        "HNcaCO": "HNcaCO",
        "HNCA": "HNCA",
        "HNcoCA": "HNcoCA",
        "HNCA/CB": "CBCANH",
        "HNcoCA/CB": "CBCAcoNH",
        "15N HSQC/HMQC": "N15HSQC",
        "13C HSQC/HMQC": "C13HSQC",
        "15N NOESY-HSQC": "N15NOESY",
        "13C NOESY-HSQC": "C13NOESY",
        "HBcb/HAcacoNH": "HBHAcoNH",
        "hCCH-TOCSY": "CCHTOCSY",
        "HcCH-TOCSY": "HCCHTOCSY",
    }

    def get_assignment(row, dim):
        """Extracts and maps sequence/atom info sequentially."""
        seq_col = f"sequence_code_{dim}"
        res_col = f"residue_name_{dim}"
        atm_col = f"atom_name_{dim}"

        seq = row.get(seq_col, np.nan)
        res = row.get(res_col, "")
        atm = row.get(atm_col, "")

        if pd.isna(seq) or pd.isna(atm) or not str(atm) or str(seq).startswith("@"):
            return "0"

        seq_num = parse_sequence_code(seq)
        if pd.isna(seq_num):
            return "0"
        return f"{get_cyana_atom_name(atm, res)}.{int(seq_num)}"

    for name, df in peak_dict.items():
        if df.empty:
            continue

        exp_type = df.attrs.get("experiment_type", "Unknown")
        dims = df.attrs.get("dimensions", [])
        num_dims = len(dims)

        if exp_type not in types_map:
            print(f"⚠️  Warning: Spectrum '{name}' has an unmapped experiment type: '{exp_type}'")

        spec_type = types_map.get(exp_type, exp_type).replace("'", "")

        header = generate_xeasy_header(spec_type, dims)
        dim_indices = tuple(range(1, num_dims + 1))
        id_pad = 11 if num_dims == 3 else 7

        lines = []
        for idx, row in df.iterrows():
            # Use the CCPN peak id so peaks can be traced back; fall back to the row number
            try:
                pid = str(int(row.get("peak_id"))).ljust(id_pad)
            except (TypeError, ValueError):
                pid = str(idx + 1).ljust(id_pad)

            # Use the volume if available, otherwise the height
            vol = row.get("volume", np.nan)
            if pd.isna(vol):
                vol = row.get("height", np.nan)
            vol_str = (
                f"{float(vol):.9e}".ljust(21) if pd.notna(vol) else "0.000000000e+00".ljust(21)
            )

            pos_str = "".join(
                f"{float(row.get(f'position_{i}', 0)):.4f}".ljust(11) for i in dim_indices
            )
            assign_str = "".join(get_assignment(row, i).ljust(10) for i in dim_indices)

            line = f"{pid}{pos_str}1 U   {vol_str} 0.000000E+00 e 0  {assign_str}".strip()
            lines.append(line)

        if _overlapping(_chain_ranges(_peak_pairs(df))):
            print(f"⚠️ Peak list '{name}': assignments to several chains with the same residue "
                  f"numbers – CYANA cannot tell them apart. {_CHAIN_HINT}")

        file_path = out_path / f"{name.replace(' ', '_').replace('/', '_')}.peaks"
        with open(file_path, "w") as f:
            f.write(header)
            if lines:
                f.write("\n".join(lines) + "\n")

    n_written = sum(not df.empty for df in peak_dict.values())
    print(f"✅ Exported {n_written} .peaks files sequentially to {output_dir}/")


def export_cyana_project(sequences_dict, shifts_dict, peak_dict, output_dir):
    """
    Wrapper to export all CYANA files to the specific project directory at once.
    Chains of one shift list that share residue numbers get their own .prot files.
    """
    print("\n--- Exporting to CYANA ---")
    export_cyana_seq(sequences_dict, output_dir=output_dir)
    export_cyana_prot(shifts_dict, output_dir=output_dir)
    export_cyana_peaks(peak_dict, output_dir=output_dir)
    print("--------------------------\n")
