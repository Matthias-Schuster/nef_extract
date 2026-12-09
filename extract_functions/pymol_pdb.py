import re

import numpy as np
import pandas as pd
from pathlib import Path

from .utils import is_unassigned

# =============================================================================
# CSP to PDB Functions
# =============================================================================

RAMP_COLORS = ["blue", "white", "orange", "red"]


def _chain_sel(chain):
    """PyMOL selection of a chain ('' = blank chain id)."""
    return f"chain {chain}" if str(chain).strip() else 'chain ""'


def _resi_sel(numbers):
    """PyMOL residue selection, e.g. 'resi 1+2+\\-3' (negative numbers escaped)."""
    return "resi " + "+".join(str(n).replace("-", "\\-") for n in numbers)


def _keys_sel(keys, chain_map):
    """PyMOL selection of mapping keys (residue numbers or (chain, number)); None if empty."""
    keys = list(keys)
    if not keys:
        return None
    if chain_map is None:
        return _resi_sel(sorted(keys))
    per_chain = {}
    for c, n in keys:
        per_chain.setdefault(c, []).append(n)
    return " or ".join(
        f"({_chain_sel(c)} and {_resi_sel(sorted(ns))})" for c, ns in per_chain.items()
    )


def _style_pymol_object(cmd, obj_name, lo, hi, grey_sel=None, putty=True, extra=None):
    """Colours an object by its B-factor (blue-white-orange-red), optionally as putty.

    grey_sel: PyMOL selection (inside the object) that is coloured grey, e.g. residues
    without data or chains that were not mapped.
    extra: list of (selection, colour), e.g. peaks that disappeared in the spectrum.
    """
    cmd.show_as("cartoon", obj_name)
    cmd.spectrum("b", "blue_white_orange_red", selection=obj_name, minimum=lo, maximum=hi)
    if grey_sel:
        cmd.color("grey70", f"{obj_name} and ({grey_sel})")
    for sel, colour in extra or []:
        cmd.color(colour, f"{obj_name} and ({sel})")
    if putty:
        cmd.cartoon("putty", obj_name)


def _target_chains(pdb_chains, nef_chains, chain):
    """
    Which PDB chain every NEF chain is mapped onto ({nef chain: pdb chain}), or None if
    the structure has only one chain (then residue numbers alone are used, as before).
    """
    if chain is not None:
        if str(chain) not in pdb_chains:
            raise ValueError(f"chain '{chain}' is not in the structure (chains: "
                             f"{', '.join(pdb_chains)}).")
        return {c: str(chain) for c in nef_chains}
    if len(pdb_chains) <= 1:
        return None
    same = {c: c for c in nef_chains if c in pdb_chains}
    if same:
        print(f"ℹ️ Structure with chains {', '.join(pdb_chains)}: mapping NEF chain(s) "
              f"{', '.join(same)} onto the PDB chain(s) with the same name.")
        return same
    print(f"⚠️ Structure with chains {', '.join(pdb_chains)}, but the NEF chain(s) "
          f"{', '.join(nef_chains)} have other names – mapping onto chain {pdb_chains[0]}. "
          "Use chain='...' for another chain.")
    return {c: pdb_chains[0] for c in nef_chains}


def csp_to_pdb(
    analysis_df,
    pdb=None,
    output_dir=None,
    max_val=None,
    CSP=True,
    Int=False,
    Vol=False,
    Dyn=True,
    min_val=None,
    combined=True,
    chain=None,
    common_scale=True,
    color_not_observed="purple",
):
    """
    Maps NMR metrics (CSPs, Intensity, Volume, or R1/R2/hetNOE) onto a structure,
    generates PyMOL sessions, and cleans up all temporary conversion files.

    Args:
        analysis_df (pd.DataFrame):
            The master analysis DataFrame containing the metrics to map.
        pdb (str or Path):
            The structure file to map onto. If a simple filename is provided
            (e.g., "input.pdb" or "ASF1A/input.pdb"), it is searched in the project's
            'input' folder.
        output_dir (str or Path, optional):
            Directory to save the structures. If None, automatically reads from DataFrame.
        max_val (float, optional):
            Manual maximum value for the color scale (B-factor column).
        CSP, Int, Vol (bool, optional):
            Toggles for which metrics to map onto the structure. Intensities and volumes
            are mapped as attenuation 1 - I/I0 (negative ratios count as I/I0 = 0).
        Dyn (bool, optional):
            Maps R1/R2/hetNOE if the DataFrame comes from ``fit_relaxation`` or
            ``calc_hetnoe``. Residues without data (or with a failed fit) are grey and
            get the thinnest putty tube. Defaults to True.
        min_val (float, optional):
            Manual minimum of the color scale. Defaults to 0 for CSPs/intensities and
            to the smallest value for dynamics data.
        combined (bool, optional):
            Additionally saves all mapped spectra in one session
            ``<analysis_name>_combined.pse``. Each spectrum is a group (putty structure,
            plain cartoon and its own colour scale); only the first one with data is
            visible, toggle the others in the object panel. Defaults to True.
        chain (str, optional):
            PDB chain to map onto. Default: a structure with one chain is used as it is;
            with several chains the NEF chain codes are matched to the PDB chain names,
            otherwise the first chain is used (with a message). Other chains are grey.
        common_scale (bool, optional):
            True (default): all spectra of one metric (e.g. all CSPs of this analysis)
            get the same colour scale (0 to the largest value of all spectra), so the
            sessions can be compared. False: every spectrum is scaled to its own maximum.
            Ignored if ``max_val`` is given.
        color_not_observed (str, optional):
            PyMOL colour of residues whose peak is in the reference but missing in the
            spectrum (broadened beyond detection or shifted too far, column group
            'Not_Observed'). They get the thickest putty tube. Default "purple".
            None: shown like residues without data.

    Colours: the B-factor scale (blue-white-orange-red) for residues with a value,
    grey for residues without data (no peak in the reference, prolines, unassigned,
    chains that were not mapped) and ``color_not_observed`` for disappeared peaks.
    """

    from Bio.PDB import MMCIFParser, PDBIO
    from biopandas.pdb import PandasPdb
    from pymol import cmd

    # --- 1. Auto-Routing the Input PDB ---
    if pdb is None:
        print("❌ Error: No structure file provided.")
        return

    pdb_path = Path(pdb)

    # If you pass a simple filename (like "input.pdb"), route it to the project's 'input' folder
    if not pdb_path.is_absolute() and not pdb_path.exists():
        input_dir = analysis_df.attrs.get("input_dir")
        if input_dir is None:
            # results/<project>/ -> <root>/input
            base_dir = Path(analysis_df.attrs.get("output_dir", Path("results").resolve()))
            input_dir = base_dir.parent.parent / "input"
        pdb_path = Path(input_dir) / pdb

    if not pdb_path.exists():
        print(f"❌ Error: File not found: {pdb_path}")
        return

    # Check file extension
    suffix = pdb_path.suffix.lower()
    if suffix not in [".pdb", ".cif"]:
        print(f"❌ Error: {suffix} is not a valid format. Use .pdb or .cif")
        return

    # --- 2. Auto-Routing the Output Directory ---
    if output_dir is not None:
        base_path = Path(output_dir) / "structures"
    else:
        # Output directory stored in df.attrs by the analysis
        base_dir = analysis_df.attrs.get("output_dir", Path("results"))
        base_path = Path(base_dir) / "structures"

    analysis_name = analysis_df.attrs.get("analysis_name", "")
    if analysis_name:
        out_path = base_path / analysis_name
    else:
        out_path = base_path

    out_path.mkdir(parents=True, exist_ok=True)

    # --- 3. Temp File Setup ---
    is_cif = suffix == ".cif"
    working_pdb = str(out_path / f"TEMP_CONV_{pdb_path.stem}.pdb")

    # --- Configuration Map ---
    config = {
        "CSPs": {"active": CSP, "prefix": "CSP", "calc_attenuation": False},
        "Norm_Height": {"active": Int, "prefix": "Int", "calc_attenuation": True},
        "Norm_Volume": {"active": Vol, "prefix": "Vol", "calc_attenuation": True},
        "Ratio_Height": {"active": Int, "prefix": "Int", "calc_attenuation": True},
        "Ratio_Volume": {"active": Vol, "prefix": "Vol", "calc_attenuation": True},
    }

    # Dynamics results (fit_relaxation / calc_hetnoe): map only the 'value' column
    dyn_metric = analysis_df.attrs.get("dynamics_metric")
    if dyn_metric:
        config[dyn_metric] = {
            "active": Dyn,
            "prefix": dyn_metric,
            "calc_attenuation": False,
            "columns": ["value"],
            "dynamics": True,
        }

    # Filter for metrics that are requested AND exist in the DataFrame
    present = set(analysis_df.columns.get_level_values(0))
    active_metrics = [cat for cat, s in config.items() if s["active"] and cat in present]

    # (obj_name, pdb file, lo, hi, grey selection, extra colours) of every saved session,
    # for the combined one
    mapped = []

    try:
        # --- 1. PREPARATION & CONVERSION ---
        if is_cif:
            print(f"🔄 Converting {pdb_path.name} for processing...")
            parser = MMCIFParser(QUIET=True)
            structure = parser.get_structure("struct", str(pdb_path))
            io = PDBIO()
            io.set_structure(structure)
            io.save(working_pdb)
        else:
            working_pdb = str(pdb_path)

        # --- 2. DATA VALIDATION ---
        if not active_metrics:
            print("⚠️ No selected metric data found in 'analysis_df'.")
            return

        # Numeric residue numbers. Unassigned peaks (e.g. '@12' or peak numbers with
        # residue name 'unassigned') become NaN so they are never mapped onto the structure.
        seq_codes = pd.Series(
            pd.to_numeric(analysis_df.index.get_level_values("sequence_code"), errors="coerce"),
            index=analysis_df.index,
        )
        unassigned_rows = [
            is_unassigned(r) for r in analysis_df.index.get_level_values("residue_name")
        ]
        seq_codes[unassigned_rows] = np.nan
        res_names = analysis_df.index.get_level_values("residue_name")
        nef_chain_col = [str(c) for c in analysis_df.index.get_level_values("chain_code")]

        # --- FAILSAFE 3: Chains and residue mapping overlap ---
        try:
            temp_check = PandasPdb().read_pdb(working_pdb)
            pdb_df = temp_check.df["ATOM"]
            pdb_chains = sorted(pdb_df["chain_id"].astype(str).unique())
            nef_chains = list(dict.fromkeys(
                c for c, n in zip(nef_chain_col, seq_codes) if pd.notna(n)
            ))
            chain_map = _target_chains(pdb_chains, nef_chains, chain)

            # Mapping key of every DataFrame row: (pdb chain, number) or number; None = not mapped
            if chain_map is None:
                row_keys = [int(n) if pd.notna(n) else None for n in seq_codes]
                pdb_keys = pdb_df["residue_number"].tolist()
            else:
                row_keys = [
                    (chain_map[c], int(n)) if pd.notna(n) and c in chain_map else None
                    for c, n in zip(nef_chain_col, seq_codes)
                ]
                pdb_keys = list(zip(pdb_df["chain_id"].astype(str), pdb_df["residue_number"]))

            # Overlap check with residue names (numbering AND residue type)
            pdb_residues = set(zip(pdb_keys, pdb_df["residue_name"].str.upper()))
            df_residues = {
                (k, str(r).upper()) for k, r in zip(row_keys, res_names) if k is not None
            }
            n_skipped = sum(k is None for k in row_keys)
            if n_skipped:
                print(f"ℹ️ {n_skipped} rows without a numeric residue number (or of another "
                      "chain) are not mapped.")

            overlap = pdb_residues.intersection(df_residues)

            def num(k):
                return k[1] if isinstance(k, tuple) else k

            pdb_nums = {num(k) for k, _ in pdb_residues}
            df_nums = {num(k) for k, _ in df_residues}

            if not overlap:
                pdb_range = f"{min(pdb_nums)}-{max(pdb_nums)}" if pdb_nums else "N/A"
                df_range = f"{min(df_nums)}-{max(df_nums)}" if df_nums else "N/A"
                print("❌ Error: No residue numbering AND type overlap between DataFrame and PDB!")
                print(f"   PDB Residues: {pdb_range}")
                print(f"   DF Residues:  {df_range}")
                return

            elif len(overlap) < len(df_residues):
                unmapped_nums = sorted(num(k) for k, _ in df_residues - overlap)
                print(
                    f"⚠️ Warning: only {len(overlap)} of {len(df_residues)} DataFrame residues "
                    "match the structure (number and residue type); the others are not "
                    f"coloured: {unmapped_nums}"
                )
            else:
                print(f"✅ Successfully mapped all {len(overlap)} DataFrame residues to the PDB.")

        except ValueError as e:
            print(f"❌ {e}")
            return
        except Exception as e:
            print(f"❌ Failed to parse structure for safety check: {e}")
            return

        valid_rows = np.array([k is not None for k in row_keys])

        # --- 4. THE MAPPING LOOP ---
        for category in active_metrics:
            settings = config[category]
            prefix = settings["prefix"]
            is_dyn = settings.get("dynamics", False)
            spec_list = list(settings.get("columns", analysis_df[category].columns))

            # Values to map per spectrum (attenuation for intensities, failed fits removed)
            values = {}
            for spec_name in spec_list:
                raw_values = analysis_df[(category, spec_name)].astype(float)
                if settings["calc_attenuation"]:
                    # negative ratios are noise of fully broadened peaks -> I/I0 = 0
                    raw_values = 1.0 - raw_values.clip(lower=0)
                if is_dyn and ("Fit", "fit_ok") in analysis_df.columns:
                    ok = analysis_df[("Fit", "fit_ok")].fillna(False).astype(bool)
                    raw_values = raw_values.where(ok)
                values[spec_name] = raw_values

            # One colour scale for all spectra of this metric (comparable sessions)
            common_hi = None
            if common_scale and max_val is None and not is_dyn and len(spec_list) > 1:
                all_vals = np.concatenate([v.to_numpy()[valid_rows] for v in values.values()])
                if np.isfinite(all_vals).any():
                    common_hi = float(np.nanmax(all_vals))
                    print(f"\n📏 Common colour scale for all {prefix} sessions: up to "
                          f"{common_hi:.3f} (common_scale=False: one scale per spectrum)")

            for spec_name in spec_list:
                label = (analysis_name or prefix) if is_dyn else spec_name
                print(f"\n--- Mapping {prefix}: {label} ---")
                try:
                    map_values = values[spec_name]
                    if settings["calc_attenuation"]:
                        print(f"   (Mapping attenuation: 1 - {prefix})")

                    vals = map_values.to_numpy(dtype=float)
                    valid = valid_rows & np.isfinite(vals)
                    if not valid.any():
                        print("   ⚠️ No values to map – skipped.")
                        continue

                    # Peaks of the reference that are missing in this spectrum
                    lost_rows = np.zeros(len(vals), dtype=bool)
                    if color_not_observed and ("Not_Observed", spec_name) in analysis_df.columns:
                        lost_rows = (analysis_df[("Not_Observed", spec_name)]
                                     .fillna(False).astype(bool).to_numpy(copy=True))
                        lost_rows &= valid_rows & ~valid

                    # Handle scaling
                    if min_val is not None:
                        lo = float(min_val)
                    elif is_dyn:
                        lo = float(np.min(vals[valid]))
                    else:
                        lo = 0.0
                    if max_val is not None:
                        max_scaling = float(max_val)
                    elif common_hi is not None:
                        max_scaling = common_hi
                    else:
                        max_scaling = float(np.max(vals[valid]))
                    mode = ("manual" if max_val is not None or min_val is not None
                            else "common" if common_hi is not None else "automatic")
                    print(f"📏 Using {mode} scale: {lo:.3f} to {max_scaling:.3f}")

                    ppdb = PandasPdb().read_pdb(working_pdb)
                    metric_dict = {k: v for k, v, ok in zip(row_keys, vals, valid) if ok}
                    lost_keys = {k for k, lost in zip(row_keys, lost_rows) if lost}
                    lost_keys -= set(metric_dict)
                    # Disappeared peaks: thickest putty tube, own colour (set below)
                    b_values = {**{k: max_scaling for k in lost_keys}, **metric_dict}

                    # Residues without data get the scale minimum (thin putty) and are
                    # coloured grey below. A far-off placeholder would distort PyMOL's
                    # putty scaling (mean/stdev of b).
                    atoms = ppdb.df["ATOM"]
                    if chain_map is None:
                        keys = atoms["residue_number"]
                    else:
                        keys = pd.Series(
                            list(zip(atoms["chain_id"].astype(str), atoms["residue_number"])),
                            index=atoms.index,
                        )
                    atoms["b_factor"] = keys.map(b_values).fillna(lo)

                    # File names: keep '-' and '.', e.g. 'ASF1A_MYC_2-33'
                    safe_name = re.sub(r"[^A-Za-z0-9_.\-]+", "_", str(label)).strip("_")
                    final_pdb = out_path / f"{prefix}_{safe_name}.pdb"
                    ppdb.to_pdb(str(final_pdb))

                    # Grey: residues without data (and chains that were not mapped)
                    shown_sel = _keys_sel(b_values, chain_map)
                    grey_sel = f"not ({shown_sel})" if shown_sel else "all"
                    extra = []
                    if lost_keys:
                        extra.append((_keys_sel(lost_keys, chain_map), color_not_observed))
                        print(f"   {len(lost_keys)} residue(s) not observed (peak only in the "
                              f"reference) -> {color_not_observed}")

                    # --- 5. PyMOL Logic ---
                    cmd.reinitialize()
                    cmd.feedback("disable", "all", "actions")

                    # PyMOL object names: only letters, digits and '_'. Characters like
                    # '(', ')' or '-' break the selection parser ('Invalid selection name').
                    obj_name = re.sub(r"\W+", "_", f"{prefix}_{safe_name}").strip("_")

                    cmd.load(str(final_pdb), obj_name)
                    cmd.copy("Cartoon_Obj", obj_name)
                    _style_pymol_object(cmd, obj_name, lo, max_scaling, grey_sel, extra=extra)
                    _style_pymol_object(
                        cmd, "Cartoon_Obj", lo, max_scaling, grey_sel, putty=False, extra=extra
                    )

                    cmd.ramp_new(
                        f"{prefix}_Scale", "none", range=[lo, max_scaling], color=RAMP_COLORS
                    )

                    cmd.set("ray_shadow", "off")
                    cmd.set("spec_reflect", 0)

                    pse_filename = out_path / f"{prefix}_{safe_name}.pse"
                    cmd.save(str(pse_filename))
                    print(f"   ✅ Saved session: {pse_filename.name}")
                    mapped.append((obj_name, final_pdb, lo, max_scaling, grey_sel, extra))
                except Exception as e:
                    # One failing spectrum should not stop the remaining ones
                    print(f"   ❌ Mapping failed for '{label}': {e}")

        # --- 5b. COMBINED SESSION ---
        if combined and len(mapped) > 1:
            combined_pse = out_path / f"{analysis_name or 'mapping'}_combined.pse"
            _save_combined_session(cmd, mapped, combined_pse)

    except Exception as e:
        print(f"🔥 Critical Failure during mapping: {e}")

    finally:
        # --- 6. THE FINAL CLEANUP ---
        working_path = Path(working_pdb)
        if is_cif and working_path.exists():
            working_path.unlink()
            print("🧹 Temporary conversion file removed.")

    print("-" * 30 + "\nMapping Complete.")


def _save_combined_session(cmd, mapped, pse_filename):
    """Puts all mapped structures into one PyMOL session.

    Every spectrum becomes a group <obj> with the putty structure <obj>_struct, a plain
    cartoon copy <obj>_cartoon and its colour scale <obj>_Scale, coloured with the same
    scale as in its single session.
    Only the first group with data is enabled.
    """
    print(f"\n--- Combined session: {len(mapped)} structures ---")
    cmd.reinitialize()
    cmd.feedback("disable", "all", "actions")

    shown = next((m[0] for m in mapped if m[3] > m[2]), mapped[0][0])

    for obj_name, pdb_file, lo, hi, grey_sel, extra in mapped:
        struct = f"{obj_name}_struct"
        cartoon = f"{obj_name}_cartoon"
        ramp = f"{obj_name}_Scale"
        cmd.load(str(pdb_file), struct)
        cmd.copy(cartoon, struct)
        _style_pymol_object(cmd, struct, lo, hi, grey_sel, extra=extra)
        _style_pymol_object(cmd, cartoon, lo, hi, grey_sel, putty=False, extra=extra)
        cmd.ramp_new(ramp, "none", range=[lo, hi], color=RAMP_COLORS)
        cmd.group(obj_name, f"{struct} {cartoon} {ramp}")
        if obj_name != shown:
            cmd.disable(obj_name)

    cmd.set("ray_shadow", "off")
    cmd.set("spec_reflect", 0)
    cmd.orient(f"{shown}_struct")
    cmd.save(str(pse_filename))
    print(f"   ✅ Saved combined session: {pse_filename.name}")
