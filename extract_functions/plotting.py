import difflib
import functools
import re

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

from .csp import csp_threshold
from .utils import get_one_letter, natural_sort_order

# =============================================================================
# PLOT STYLES
# =============================================================================
#
# Every value that defines the look of the plots is collected here.
#
#   ef.set_style("paper")                   switch the style for all following plots
#   ef.set_style("paper", tick_size=8)      the same with single changes
#   ef.set_style("default")                 back to the standard look
#
# Add your own style: copy an entry, give it a new name and change the values.
# A style only needs the values that differ from "default"; all others are taken
# from "default". You can also add a style from your script:
#   ef.PLOT_STYLES["poster"] = {"label_size": 20, "tick_size": 14}
#
# Arguments of the plot functions (e.g. color_csp="navy", show_plot=False,
# formats=["svg"]) always win over the style.

PLOT_STYLES = {
    "default": {
        # --- Figure size (inch) ---
        "width_per_residue": 0.2,      # width of the bar plots per residue
        "min_width": 6,                # minimum width (few residues)
        "height": 5,                   # height of the single bar plots
        "panel_height": 2.8,           # height per panel of the overviews (dynamics, CheSPI)
        "curve_panel_size": (2.6, 2.2),  # (width, height) of one relaxation decay panel

        # --- Fonts ---
        "font": None,                  # None = matplotlib default, e.g. ["Arial", "DejaVu Sans"]
        "mathtext": None,              # None = matplotlib default, e.g. "dejavusans" or "stix"
        "titles": True,                # titles above the plots (False e.g. for papers)
        "title_size": 15,              # plot titles
        "label_size": 14,              # axis labels
        "label_size_overview": 12,     # y-axis labels of the stacked overview panels
        "tick_size": 9,                # residue labels on the x-axis
        "residue_font": "monospace",   # font of the residue labels
        "legend_size": 9,              # legend text
        "legend_alpha": 0.9,           # legend background (0 = transparent, 1 = opaque)

        # --- Bars ---
        "bar_width": 0.8,              # bar width (1 = bars touch)
        "bar_edge_color": "black",     # bar outline
        "bar_edge_width": 0.35,        # bar outline width
        "error_color": "black",        # error bars
        "error_width": 0.6,            # error bar line width
        "cap_size": 1.5,               # error bar caps
        "combined_bar_width": 0.4,     # width of each of the two bars in plot_combined
        "combined_error_width": 0.5,   # error bars in plot_combined
        "combined_cap_size": 1,

        # --- Lines ---
        "zero_line_width": 0.6,        # line at y = 0
        "cutoff_color": "red",         # CSP cutoff line (plot_nmr_metrics, cutoff=...)
        "cutoff_style": ":",
        "cutoff_width": 1,
        "threshold_color": "0.4",      # CheZOD Z = 3 and 8 lines
        "threshold_width": 0.9,

        # --- Colours: CSP / intensity analyses ---
        "color_csp": "tab:blue",
        "color_int": "tab:orange",
        "color_vol": "tab:red",
        "color_below_lod": "0.7",      # grey bars: ratio below the detection limit (≈ 0)
        "color_not_observed": "tab:purple",  # marker: peak in the reference, missing here
        "marker_not_observed": "x",
        "marker_size_not_observed": 25,

        # --- Colours: dynamics ---
        "color_rate": "tab:blue",      # R1, R2 (s^-1)
        "color_time": "tab:green",     # T1, T2 (ms)
        "color_hetnoe": "tab:blue",
        "overview_colors": ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"],
        "curve_fit_color": "tab:blue",       # fitted decay
        "curve_point_color": "black",        # measured points
        "curve_uncertain_color": "tab:orange",  # fits with a large relative error
        "curve_failed_color": "red",         # 'fit failed'
        "curve_marker_size": 4,
        "curve_title_size": 12,        # residue name above every decay
        "curve_text_size": 10,         # 'R ± error' in the panel
        "curve_tick_size": 8,
        "curve_label_size": 9,         # 'Delay (ms)', 'I/I0'
        "curve_suptitle_size": 12,     # page title

        # --- Colours: CheSPI ---
        "color_positive": "tab:red",   # secondary shifts / PC1: helix-like direction
        "color_negative": "tab:blue",  # extended-like direction
        "color_regular": "tab:purple",  # PC2 > 0 (regular helix or strand); < 0 = color_turn
        "color_helix": "tab:red",
        "color_turn": "tab:green",
        "color_extended": "tab:blue",
        "color_coil": "0.88",          # non-folded (bend + coil)
        "ss8_colors": {                # DSSP 8-state plot (colours as in CheSPI)
            "H": "tab:red", "G": "magenta", "I": "pink", "T": "tab:green",
            "E": "tab:blue", "B": "tab:cyan", "S": "0.45", "-": "0.88",
        },
        "color_ordered": "tab:red",    # CheZOD Z >= 8: fully formed structure
        "color_partial": "tab:orange",  # 3 <= Z < 8: partially formed (Nielsen & Mulder 2016)
        "color_disordered": "tab:blue",  # Z < 3: disordered

        # --- Further matplotlib settings (rcParams), e.g. {"axes.linewidth": 1,
        #     "ytick.labelsize": 8} (numbers on the y-axis) ---
        "rc": {},

        # --- Show and save ---
        "show": True,                  # show the figures (e.g. in the Spyder plot pane)
        "formats": ["png"],            # e.g. ["png", "svg"]; SVG / PDF can be edited later
        "dpi": 300,                    # resolution of PNG / JPG / TIF
    },

    # Figures for a paper: no titles, Arial, smaller fonts, also as SVG
    "paper": {
        "font": ["Arial", "DejaVu Sans"],
        "mathtext": "dejavusans",
        "titles": False,
        "label_size": 10,
        "label_size_overview": 9,
        "tick_size": 7,
        "legend_size": 7,
        "formats": ["png", "svg"],
        "rc": {
            "ytick.labelsize": 7,         # numbers on the y-axis
            "svg.fonttype": "none",       # text in the SVG stays editable
        },
    },

    # Slides: larger fonts
    "presentation": {
        "title_size": 20,
        "label_size": 18,
        "label_size_overview": 15,
        "tick_size": 12,
        "legend_size": 12,
        "rc": {"ytick.labelsize": 13},    # numbers on the y-axis
    },
}

_FORMATS = ("png", "svg", "pdf", "jpg", "tif", "tiff", "eps")
_ACTIVE = {"name": "default", "overrides": {}}


def _check_keys(keys, where):
    """Clear error for misspelled style settings (e.g. 'lable_size')."""
    known = PLOT_STYLES["default"]
    unknown = [k for k in keys if k not in known]
    if unknown:
        hints = []
        for k in unknown:
            close = difflib.get_close_matches(k, known, n=1)
            hints.append(f"'{k}'" + (f" (did you mean '{close[0]}'?)" if close else ""))
        raise KeyError(
            f"Unknown style setting(s) in {where}: {', '.join(hints)}. "
            "All settings: ef.PLOT_STYLES['default']"
        )


def get_style(name=None):
    """
    The complete settings of a style (default values + the style + changes from
    ``set_style``) as a dict. Without a name: the active style.
    """
    if name is None:
        name, overrides = _ACTIVE["name"], _ACTIVE["overrides"]
    else:
        overrides = {}
    if name not in PLOT_STYLES:
        raise KeyError(f"Plot style '{name}' not found. Available: {', '.join(PLOT_STYLES)}")
    _check_keys(PLOT_STYLES[name], f"PLOT_STYLES['{name}']")
    return {**PLOT_STYLES["default"], **PLOT_STYLES[name], **overrides}


def set_style(name="default", **changes):
    """
    Selects the plot style for all following plots (see PLOT_STYLES at the top of
    plotting.py), optionally with single changes.

    Examples:
        ef.set_style("paper")
        ef.set_style("default", show=False, formats=["png", "svg"])
        ef.set_style("presentation", color_csp="navy")
    """
    get_style(name)  # checks that the style exists and has no misspelled settings
    _check_keys(changes, "set_style")
    if "formats" in changes:
        changes["formats"] = _check_formats(changes["formats"])
    _ACTIVE["name"], _ACTIVE["overrides"] = name, dict(changes)
    extra = ", ".join(f"{k}={v!r}" for k, v in changes.items())
    print(f"🎨 Plot style: {name}" + (f" ({extra})" if extra else ""))


def _style():
    return get_style()


def _check_formats(formats):
    fmts = [formats] if isinstance(formats, str) else list(formats)
    fmts = [str(f).lower().lstrip(".") for f in fmts]
    unknown = [f for f in fmts if f not in _FORMATS]
    if unknown or not fmts:
        raise ValueError(f"Unknown plot format(s) {unknown}. Use {', '.join(_FORMATS)}.")
    return fmts


def _rc_params(st):
    """matplotlib rcParams of a style (fonts and 'rc'); empty for the default style."""
    rc = {}
    if st["font"]:
        fonts = [st["font"]] if isinstance(st["font"], str) else list(st["font"])
        rc["font.family"] = "sans-serif"
        rc["font.sans-serif"] = fonts
    if st["mathtext"]:
        rc["mathtext.fontset"] = st["mathtext"]
    rc.update(st["rc"] or {})
    return rc


def _styled(func):
    """Runs a plot function with the fonts / rcParams of the active style. They are only
    used for these plots and do not change other plots of your Python session."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with plt.rc_context(_rc_params(_style())):
            return func(*args, **kwargs)

    return wrapper


def _safe_filename(name):
    """Removes characters that are not allowed in filenames or create sub-folders ('/')."""
    return re.sub(r'[\\/:*?"<>|]+', "_", str(name)).strip() or "plot"


def _savefig(fig, directory, name, formats=None):
    """Saves a figure as <directory>/<name>.<format> for every format (style or argument).
    ``name`` has no extension (spectrum names may contain dots, e.g. 'lower vs. upper')."""
    st = _style()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in _check_formats(formats if formats is not None else st["formats"]):
        path = directory / f"{_safe_filename(name)}.{fmt}"
        fig.savefig(path, bbox_inches="tight", dpi=st["dpi"])
        paths.append(path)
    return paths


def _finish(fig, show_plot=None):
    """Shows the figure (argument, else the style setting 'show') and closes it."""
    if _style()["show"] if show_plot is None else show_plot:
        plt.show()
    plt.close(fig)


def _bar_figsize(n, height=None):
    """Figure size of a per-residue bar plot with n residues."""
    st = _style()
    width = max(n * st["width_per_residue"], st["min_width"])
    return (width, st["height"] if height is None else height)


# =============================================================================
# HELPER Functions
# =============================================================================


def _get_x_axis_data(analysis_df):
    """Helper to generate consistent x-axis labels across all plots."""
    res_code = analysis_df.index.get_level_values("sequence_code")
    res_letter = analysis_df[("Metadata", "res_single")]

    res_code_str = res_code.fillna(0).astype(str).str.replace(r"\.0$", "", regex=True)
    is_unassigned = res_letter.astype(str).str.upper() == "UNASSIGNED"

    # Combine number and residue if assigned, otherwise just use the number
    plot_x = np.where(is_unassigned, res_code_str, res_code_str + " " + res_letter.astype(str))

    # Dynamically set the axis label
    axis_name = "Peak Number" if is_unassigned.all() else "Residue"

    return plot_x, axis_name


def _save_plot(fig, fig_name, analysis_df, output_dir=None, formats=None):
    """Saves to <output_dir>/plots/<analysis_name>/<fig_name>.<format> (name without extension)."""
    if output_dir is not None:
        save_path = Path(output_dir) / "plots"
    else:
        # Output directory stored in df.attrs by the analysis
        save_path = Path(analysis_df.attrs.get("output_dir", "results")) / "plots"

    analysis_name = analysis_df.attrs.get("analysis_name", "")
    if analysis_name:
        save_path = save_path / _safe_filename(analysis_name)

    return _savefig(fig, save_path, fig_name, formats)


def _bar_axes(ax, plot_x, x_axis_name, ylabel, title, overview=False):
    """Common look of all per-residue bar plots (CSP, intensities, R1/R2, hetNOE, CheSPI).
    overview=True: smaller y label for the stacked panels."""
    st = _style()
    n = len(plot_x)
    ax.set_xlim(-0.65, n - 0.35)
    ax.set_xticks(np.arange(n))
    ax.set_xticklabels(plot_x, rotation=90, fontfamily=st["residue_font"],
                       fontsize=st["tick_size"])
    if x_axis_name:
        ax.set_xlabel(x_axis_name, size=st["label_size"])
    ax.set_ylabel(ylabel, size=st["label_size_overview"] if overview else st["label_size"])
    if title and st["titles"]:
        ax.set_title(title, size=st["title_size"])


def _bar_kw():
    """Outline of all bars."""
    st = _style()
    return {"edgecolor": st["bar_edge_color"], "linewidth": st["bar_edge_width"]}


def _patch(color, label):
    """Legend entry that looks like a bar."""
    from matplotlib.patches import Patch

    return Patch(facecolor=color, label=label, **_bar_kw())


def _zero_line(ax):
    ax.axhline(0, color="black", linewidth=_style()["zero_line_width"])


def _ratio_noise(analysis_df, category, spec_name):
    """Errors and detection limit of a ratio column (only present if noise was given)."""
    err = analysis_df.get((f"{category}_Err", spec_name))
    lod = analysis_df.get((f"{category}_LOD", spec_name))
    err = None if err is None else err.to_numpy(dtype=float)
    lod = None if lod is None else lod.to_numpy(dtype=float)
    return err, lod


def _not_observed(analysis_df, spec_name):
    """True where the peak is in the reference but missing in this spectrum (or None)."""
    col = analysis_df.get(("Not_Observed", spec_name))
    if col is None:
        return None
    mask = col.fillna(False).astype(bool).to_numpy()
    return mask if mask.any() else None


def _mark_not_observed(ax, x, mask):
    """Marker just above the x-axis for peaks that disappeared; returns the legend entry."""
    from matplotlib.lines import Line2D

    if mask is None:
        return []
    st = _style()
    ax.scatter(
        np.asarray(x, dtype=float)[mask], np.full(int(mask.sum()), 0.03),
        transform=ax.get_xaxis_transform(), marker=st["marker_not_observed"],
        s=st["marker_size_not_observed"], color=st["color_not_observed"],
        linewidths=1.2, zorder=5, clip_on=False,
    )
    return [Line2D([], [], linestyle="none", marker=st["marker_not_observed"],
                   color=st["color_not_observed"], label="not observed (only in reference)")]


_MIN_RESIDUES_LOWEST = 20  # spectra with fewer CSPs give no stable σ₀ for cutoff="lowest"


def _lowest_csp_cutoff(analysis_df, cutoff_sigma):
    """
    cutoff="lowest": σ₀ (sigma clipping) of every CSP spectrum of the analysis, printed as
    a table; the smallest one is used for all spectra. Real shifts can only raise σ₀, so
    the least perturbed spectrum gives the best noise estimate. Returns (value, label).
    """
    rows = []
    for spec_name in analysis_df["CSPs"].columns:
        res = csp_threshold(analysis_df[("CSPs", spec_name)], sigma=cutoff_sigma, details=True)
        n = res["n_used"] + res["n_excluded"]
        rows.append((spec_name, res["threshold"], n))
    usable = [r for r in rows if r[2] >= _MIN_RESIDUES_LOWEST and np.isfinite(r[1]) and r[1] > 0]
    if not usable:
        print(f"⚠️ cutoff='lowest': no spectrum with at least {_MIN_RESIDUES_LOWEST} CSPs – no line.")
        return None, None
    best = min(usable, key=lambda r: r[1])

    width = max(len(str(r[0])) for r in rows)
    print(f"\n📏 CSP thresholds ({cutoff_sigma:g}σ₀, sigma clipping) – the lowest is used for all:")
    for spec_name, value, n in rows:
        if (spec_name, value, n) == best:
            mark = "  <- used for all"
        elif n < _MIN_RESIDUES_LOWEST:
            mark = f"  (only {n} CSPs, not used)"
        else:
            mark = ""
        print(f"   {str(spec_name).ljust(width)}  {value:.4f} ppm{mark}")
    return best[1], f"threshold {best[1]:.3f} ppm ({cutoff_sigma:g}σ₀ of {best[0]})"


def _csp_cutoff_line(ax, analysis_df, spec_name, values, cutoff, cutoff_sigma, label=None):
    """Draws the CSP threshold (sigma clipping or fixed), prints and stores it.
    ``label``: legend text for a fixed value (cutoff="lowest"). Returns the legend entry."""
    from matplotlib.lines import Line2D

    if cutoff is None:
        return []
    st = _style()
    if label is not None:
        value = float(cutoff)
    elif isinstance(cutoff, str):
        if cutoff.lower() != "sigma":
            raise ValueError('cutoff must be "sigma", "lowest", a number (ppm) or None.')
        res = csp_threshold(values, sigma=cutoff_sigma, details=True)
        value = res["threshold"]
        if not np.isfinite(value) or value <= 0:
            print(f"ℹ️ CSP threshold {spec_name}: σ₀ = 0 (CSPs are 0) – no line.")
            return []
        label = f"threshold {value:.3f} ppm ({cutoff_sigma:g}σ₀)"
        print(f"📏 CSP threshold {spec_name}: {value:.4f} ppm = {cutoff_sigma:g}σ₀ "
              f"(sigma clipping, {res['n_excluded']} residue(s) > 3σ left out)")
    else:
        value = float(cutoff)
        label = f"threshold {value:g} ppm"
    analysis_df.attrs.setdefault("csp_threshold", {})[spec_name] = value

    n_above = int(np.sum(np.asarray(values, dtype=float) > value))
    ax.axhline(y=value, color=st["cutoff_color"], linestyle=st["cutoff_style"],
               linewidth=st["cutoff_width"])
    return [Line2D([], [], color=st["cutoff_color"], linestyle=st["cutoff_style"],
                   linewidth=st["cutoff_width"], label=f"{label}: {n_above} above")]


def _below_lod(values, lod):
    """True where a ratio is negative or (if known) below its detection limit."""
    values = np.asarray(values, dtype=float)
    below = values < 0
    if lod is not None:
        below |= values < lod
    return below


def _info_entries(analysis_df, spec_name, below, has_err, raw=False):
    """
    Legend entries with the analysis settings: normalization, smoothing, source of the
    error bars and the grey 'below detection limit' bars.
    """
    from matplotlib.lines import Line2D

    settings = analysis_df.attrs.get("analysis_settings", {})

    def text(label):
        return Line2D([], [], linestyle="none", label=label)

    entries = []
    if not raw:
        q = settings.get("normalization_factor")
        if q is not None:
            entries.append(text(f"normalized: {q:g} quantile = 1"))
        w = settings.get("smoothing_window")
        if w:
            entries.append(text(f"smoothed over {w} residues"))
        if has_err:
            used = settings.get("noise", {}).get(spec_name, {})
            sources = sorted({src for _, src in used.values() if src})
            entries.append(text(f"error bars: noise SD ({' + '.join(sources) or 'given'})"))
    if below.any():
        k = settings.get("lod_sigma", 3)
        entries.append(_patch(_style()["color_below_lod"],
                              f"below detection limit ({k:g}σ) ≈ 0"))
    return entries


def _legend_kw():
    st = _style()
    return {"fontsize": st["legend_size"], "framealpha": st["legend_alpha"], "handlelength": 1.5}


def _show_legend(ax, handles, loc="best"):
    """Legend inside the plot; 'best' picks the position that covers the fewest bars."""
    if not handles:
        return
    ax.legend(handles=handles, loc=loc, **_legend_kw())


def _free_corner(tops, n_entries, fig, ax):
    """
    Upper corner (right / left / center) where a legend covers the least bar height.
    ``tops``: bar tops as fraction of the y-axis (0-1) per residue, e.g. the higher of
    two bar series. Used for twin-axis plots, where loc='best' only sees one axis.
    """
    tops = np.nan_to_num(np.asarray(tops, dtype=float), nan=0.0)
    if not len(tops):
        return "upper right"
    bbox = ax.get_position()
    ax_w = bbox.width * fig.get_figwidth()
    ax_h = bbox.height * fig.get_figheight()
    legend_w = min(3.4 / ax_w, 1.0)                     # about 3.4 inch wide
    legend_h = min((0.27 * n_entries + 0.2) / ax_h, 1.0)  # about 0.27 inch per entry
    x = (np.arange(len(tops)) + 0.5) / len(tops)
    spans = {
        "upper right": (1 - legend_w, 1.0),
        "upper left": (0.0, legend_w),
        "upper center": (0.5 - legend_w / 2, 0.5 + legend_w / 2),
    }
    covered = {
        loc: np.clip(tops[(x >= a) & (x <= b)] - (1 - legend_h), 0, None).sum()
        for loc, (a, b) in spans.items()
    }
    return min(covered, key=covered.get)


# =============================================================================
# PLOT Functions
# =============================================================================


def get_nmr_plot_config(
    ylim_csp=None,
    ylim_ratio=1.1,
    CSP=True,
    Int=True,
    Vol=True,
    color_csp=None,
    color_int=None,
    color_vol=None,
    int_prefix="Norm_",
):
    """
    Centralized configuration for NMR plot labels and toggles.
    Dynamically adapts to 'Norm_' or 'Ratio_' prefixes. Colours that are None are
    taken from the plot style (color_csp / color_int / color_vol).
    """
    st = _style()
    title_word = "Normalized" if int_prefix == "Norm_" else "Raw Ratio"

    return {
        "CSPs": {
            "active": CSP,
            "color": color_csp or st["color_csp"],
            "ylabel": r"Weighted $\Delta\delta$ (ppm)",
            "title": "CSPs",
            "prefix": "CSP",
            "label": "CSP",
            "ylim": ylim_csp,
        },
        f"{int_prefix}Height": {
            "active": Int,
            "color": color_int or st["color_int"],
            "ylabel": "Intensity Ratio ($I/I_0$)",
            "ylabel_attenuation": r"Attenuation ($1 - I/I_0$)",
            "title": f"{title_word} Intensities",
            "prefix": "Int",
            "label": "Intensity",
            "ylim": ylim_ratio,
        },
        f"{int_prefix}Volume": {
            "active": Vol,
            "color": color_vol or st["color_vol"],
            "ylabel": "Volume Ratio ($V/V_0$)",
            "ylabel_attenuation": r"Attenuation ($1 - V/V_0$)",
            "title": f"{title_word} Volumes",
            "prefix": "Vol",
            "label": "Volume",
            "ylim": ylim_ratio,
        },
    }


@_styled
def plot_nmr_metrics(
    analysis_df,
    cutoff="sigma",
    cutoff_sigma=1.0,
    ylim_csp=None,
    ylim_ratio=1.1,
    output_dir=None,
    CSP=True,
    Int=True,
    Vol=True,
    color_csp=None,
    color_int=None,
    color_vol=None,
    show_original=False,
    show_info=True,
    show_plot=None,
    formats=None,
):
    """
    Generates and saves individual bar plots for selected NMR metrics.

    Automatically resolves sequence assignments or unassigned peak numbers for the x-axis.
    It reads from a MultiIndex DataFrame and exports plots to a structured directory.

    Args:
        analysis_df (pd.DataFrame):
            The master analysis DataFrame containing calculated metrics and metadata.
        cutoff ("sigma", "lowest", float or None, optional):
            Significance threshold line in the CSP plots.
            "sigma" (default): iterative sigma clipping per spectrum (Schumann et al. 2007,
            see ``csp_threshold``): CSPs above 3σ are left out and σ is recalculated
            until nothing changes; the line is at ``cutoff_sigma`` · σ₀. With the robust
            start (median) strong shifts do not raise the threshold, also if up to about
            half of the residues shift.
            "lowest": σ₀ of every spectrum of the analysis is printed as a table and the
            smallest one is used for all spectra (spectra with fewer than 20 CSPs are not
            used). Real shifts can only raise σ₀ (many small shifts are not clipped), so
            the least perturbed spectrum is the best noise estimate, and all spectra are
            compared with the same line. Only for spectra measured under the same
            conditions (same protein, concentration, number of scans).
            A number: fixed threshold in ppm (e.g. 0.05, or the CSP between two reference
            spectra if most residues shift). None: no line.
            The value is printed, shown in the legend and stored in
            ``analysis_df.attrs["csp_threshold"]`` ({spectrum: ppm}).
        cutoff_sigma (float, optional):
            Multiple of σ₀ for cutoff="sigma" / "lowest". Defaults to 1 (2 is stricter).
        ylim_csp (float, optional):
            Maximum y-axis limit for CSP plots. Defaults to None.
        ylim_ratio (float, optional):
            Maximum y-axis limit for ratio plots. Defaults to 1.1.
        output_dir (str or Path, optional):
            Base directory where plots will be saved.
        CSP, Int, Vol (bool, optional):
            Toggles for which plots to generate. Default to True.
        color_csp, color_int, color_vol (str, optional):
            Matplotlib colors for the respective plots. Default: from the plot style.
        show_original (bool, optional):
            If True, bypasses the normalized/ratio values and plots the absolute, raw
            heights or volumes. The y-axis will auto-scale. Defaults to False.
        show_info (bool, optional):
            Legend (inside the plot) with the analysis settings: normalization quantile,
            smoothing window, source of the error bars and the grey bars below the
            detection limit. Defaults to True.
        show_plot (bool, optional):
            Show the figures (e.g. in the Spyder plot pane). Default: plot style ('show').
        formats (str or list, optional):
            File formats, e.g. ["png", "svg"]. Default: plot style ('formats').

    If the analysis was run with ``noise=...``, the intensity plots show error bars and
    bars below the detection limit (or negative) are grey: 0 within the noise.
    """
    st = _style()
    levels = analysis_df.columns.get_level_values(0).unique()
    int_prefix = "Norm_" if "Norm_Height" in levels or "Norm_Volume" in levels else "Ratio_"

    config = get_nmr_plot_config(
        ylim_csp, ylim_ratio, CSP, Int, Vol, color_csp, color_int, color_vol, int_prefix
    )

    plot_x, x_axis_name = _get_x_axis_data(analysis_df)

    # cutoff="lowest": one threshold for all spectra (smallest σ₀ of the analysis)
    lowest_requested = isinstance(cutoff, str) and cutoff.lower() == "lowest"
    lowest_value = lowest_label = None
    if lowest_requested and CSP and "CSPs" in levels:
        lowest_value, lowest_label = _lowest_csp_cutoff(analysis_df, cutoff_sigma)

    for category, settings in config.items():
        if not settings["active"] or category not in levels:
            continue

        spec_list = analysis_df[category].columns

        for spec_name in spec_list:

            y_vals = analysis_df[(category, spec_name)]
            current_ylabel = settings["ylabel"]
            current_title = f"{settings['title']}: {spec_name}"
            current_ylim = settings["ylim"]
            save_prefix = settings["prefix"]

            # --- show_original Logic ---
            if show_original and ("Height" in category or "Volume" in category):
                raw_metric = "height" if "Height" in category else "volume"

                if (spec_name, raw_metric) in analysis_df.columns:
                    y_vals = analysis_df[(spec_name, raw_metric)]
                    current_ylabel = f"Absolute {settings['label']}"
                    current_title = f"Original {settings['label']}s: {spec_name}"
                    current_ylim = None
                    save_prefix = f"Orig_{settings['prefix']}"
                else:
                    print(
                        f"⚠️ Raw '{raw_metric}' missing for {spec_name}. "
                        "Using calculated ratios."
                    )

            err = lod = None
            if category != "CSPs" and not save_prefix.startswith("Orig_"):
                err, lod = _ratio_noise(analysis_df, category, spec_name)

            y_arr = y_vals.to_numpy(dtype=float)
            colors = np.full(len(y_arr), settings["color"], dtype=object)
            below = np.zeros(len(y_arr), dtype=bool)
            if category != "CSPs" and not save_prefix.startswith("Orig_"):
                below = _below_lod(y_arr, lod)
                colors[below] = st["color_below_lod"]

            fig, ax = plt.subplots(figsize=_bar_figsize(len(y_vals)))
            ax.bar(
                np.arange(len(y_vals)),
                y_arr,
                width=st["bar_width"],
                color=list(colors),
                yerr=err,
                error_kw={"elinewidth": st["error_width"], "capsize": st["cap_size"],
                          "capthick": st["error_width"], "ecolor": st["error_color"]},
                **_bar_kw(),
            )
            lost = _mark_not_observed(ax, np.arange(len(y_vals)),
                                      _not_observed(analysis_df, spec_name))
            threshold = []
            if category == "CSPs":
                if lowest_label is not None:
                    threshold = _csp_cutoff_line(ax, analysis_df, spec_name, y_arr,
                                                 lowest_value, cutoff_sigma, lowest_label)
                elif not lowest_requested:
                    threshold = _csp_cutoff_line(ax, analysis_df, spec_name, y_arr, cutoff,
                                                 cutoff_sigma)
            if show_info:
                handles = threshold + lost
                if category != "CSPs":
                    handles = _info_entries(analysis_df, spec_name, below, err is not None,
                                            raw=save_prefix.startswith("Orig_")) + lost
                _show_legend(ax, handles)
            _bar_axes(ax, plot_x, x_axis_name, current_ylabel, current_title)

            if current_ylim is not None:
                # raw ratios can be slightly negative (noise of fully broadened peaks)
                bottom = 0
                if len(y_arr) and np.nanmin(y_arr) < 0:
                    bottom = np.nanmin(y_arr - (err if err is not None else 0)) * 1.1
                ax.set_ylim(bottom, current_ylim)
                if bottom < 0:
                    _zero_line(ax)

            _save_plot(fig, f"{save_prefix}_{spec_name}", analysis_df, output_dir, formats)
            _finish(fig, show_plot)


@_styled
def plot_combined(
    analysis_df,
    ylim_csp=None,
    ylim_ratio=1.05,
    output_dir=None,
    Int=True,
    Vol=False,
    color_csp=None,
    color_int=None,
    color_vol=None,
    show_info=True,
    show_plot=None,
    formats=None,
):
    """
    Creates a dual-axis bar plot visualizing CSPs alongside signal attenuation.

    The primary y-axis (right) displays CSPs, while the secondary y-axis (left)
    displays attenuation calculated as (1 - I/I0) or (1 - V/V0).

    Args:
        analysis_df (pd.DataFrame):
            The master analysis DataFrame. Must contain a 'CSPs' column level to proceed.
        ylim_csp (float, optional):
            Maximum y-axis limit for the CSPs. Defaults to None.
        ylim_ratio (float, optional):
            Maximum y-axis limit for the attenuation axis. Defaults to 1.05.
        output_dir (str or Path, optional):
            Base directory where plots will be saved.
        Int, Vol (bool, optional):
            Toggles for plotting Intensity or Volume attenuation alongside CSPs.
        color_csp, color_int, color_vol (str, optional):
            Matplotlib colors for the respective bars. Default: from the plot style.
        show_info (bool, optional):
            Adds the analysis settings (normalization, smoothing, error bars, below
            detection limit) to the legend. Defaults to True.
        show_plot (bool, optional):
            Show the figures. Default: plot style ('show').
        formats (str or list, optional):
            File formats, e.g. ["png", "svg"]. Default: plot style ('formats').
    """
    st = _style()
    levels = analysis_df.columns.get_level_values(0).unique()
    if "CSPs" not in levels:
        print("Required data (CSPs) missing for combined plot.")
        return

    int_prefix = "Norm_" if "Norm_Height" in levels or "Norm_Volume" in levels else "Ratio_"

    config = get_nmr_plot_config(
        ylim_csp,
        ylim_ratio,
        CSP=True,
        Int=Int,
        Vol=Vol,
        color_csp=color_csp,
        color_int=color_int,
        color_vol=color_vol,
        int_prefix=int_prefix,
    )
    csp_config = config["CSPs"]

    secondary_metrics = {
        k: v for k, v in config.items() if k != "CSPs" and v["active"] and k in levels
    }

    if not secondary_metrics:
        print("No secondary metrics (Height or Volume) found or selected.")
        return

    plot_x, x_axis_name = _get_x_axis_data(analysis_df)
    spec_list = analysis_df["CSPs"].columns

    for metric_col, metric_settings in secondary_metrics.items():
        for spec_name in spec_list:
            if (metric_col, spec_name) not in analysis_df.columns:
                continue
            df_plot = pd.DataFrame(
                {
                    "shifts": analysis_df[("CSPs", spec_name)],
                    "normalized": 1 - analysis_df[(metric_col, spec_name)],
                    "Plot_X": plot_x,
                }
            )

            ind = np.arange(len(df_plot))
            width = st["combined_bar_width"]
            r1 = ind - width / 2
            r2 = ind + width / 2

            fig, ax1 = plt.subplots(figsize=_bar_figsize(len(df_plot)))

            ax1.set_ylabel(csp_config["ylabel"], color="black", size=st["label_size"])
            ax1.bar(
                r2,
                df_plot["shifts"],
                width,
                color=csp_config["color"],
                label=csp_config["label"],
                **_bar_kw(),
            )
            ax1.tick_params(axis="y", labelcolor="black")
            if csp_config["ylim"]:
                ax1.set_ylim(0, csp_config["ylim"])

            err, lod = _ratio_noise(analysis_df, metric_col, spec_name)
            below = _below_lod(analysis_df[(metric_col, spec_name)].to_numpy(dtype=float), lod)
            int_colors = np.where(below, st["color_below_lod"], metric_settings["color"]).tolist()
            ax2 = ax1.twinx()
            ax2.set_ylabel(metric_settings["ylabel_attenuation"], color="black",
                           size=st["label_size"])
            ax2.bar(
                r1,
                df_plot["normalized"],
                width,
                color=int_colors,
                label=metric_settings["label"],
                yerr=err,
                error_kw={"elinewidth": st["combined_error_width"],
                          "capsize": st["combined_cap_size"],
                          "capthick": st["combined_error_width"], "ecolor": st["error_color"]},
                **_bar_kw(),
            )
            ax2.tick_params(axis="y", labelcolor="black")
            ax2.set_ylim(0, metric_settings["ylim"])

            ax1.set_xlabel(x_axis_name, size=st["label_size"])
            if st["titles"]:
                ax1.set_title(
                    f"NMR Perturbation Analysis ({metric_settings['label']}): {spec_name}",
                    size=st["title_size"],
                )

            ax1.set_xticks(ind)
            ax1.set_xticklabels(
                df_plot["Plot_X"], rotation=90, ha="center", fontfamily=st["residue_font"],
                fontsize=st["tick_size"],
            )
            ax1.set_xlim(r1[0] - width / 2, r2[-1] + width / 2)

            # explicit handles: the first intensity bar may be grey (below detection limit)
            handles = [
                _patch(c, lab)
                for c, lab in [
                    (csp_config["color"], csp_config["label"]),
                    (metric_settings["color"], metric_settings["label"]),
                ]
            ]
            lost = _mark_not_observed(ax1, ind, _not_observed(analysis_df, spec_name))
            if show_info:
                handles += _info_entries(analysis_df, spec_name, below, err is not None) + lost
            # Free corner considering both bar series (CSP on ax1, attenuation on ax2);
            # the legend sits on ax2, otherwise the attenuation bars would cover it
            csp_top = df_plot["shifts"].to_numpy(dtype=float) / ax1.get_ylim()[1]
            att = df_plot["normalized"].to_numpy(dtype=float)
            att_top = (att + (np.nan_to_num(err) if err is not None else 0)) / ax2.get_ylim()[1]
            corner = _free_corner(np.fmax(csp_top, att_top), len(handles), fig, ax1)
            _show_legend(ax2, handles, loc=corner)

            _save_plot(
                fig, f"Combined_{metric_settings['prefix']}_{spec_name}", analysis_df,
                output_dir, formats,
            )
            _finish(fig, show_plot)


# =============================================================================
# DYNAMICS Plot Functions (T1, T2, hetNOE)
# =============================================================================


def _dynamics_category(result_df, show="rate"):
    """Returns the column category to plot: rate (R2), time (T2) or hetNOE."""
    metric = result_df.attrs.get("dynamics_metric")
    levels = set(result_df.columns.get_level_values(0))
    if metric is None:
        candidates = [c for c in levels if c not in ("Metadata", "Intensity", "Fit")]
        if not candidates:
            raise ValueError("No dynamics data (R1/R2/hetNOE) found in this DataFrame.")
        metric = sorted(candidates)[0]
    if show == "time" and metric != "hetNOE":
        return result_df.attrs.get("dynamics_time", "T" + metric[1:])
    return metric


def _dynamics_label(category):
    """Axis label with units, e.g. 'R2' -> '$R_{2}$ (s$^{-1}$)'."""
    if category == "hetNOE":
        return r"{$^1$H}-$^{15}$N hetNOE"
    sub = category[1:].replace("rho", r"\rho")
    unit = r"(s$^{-1}$)" if category.startswith("R") else "(ms)"
    return rf"${category[0]}_{{{sub}}}$ {unit}"


def _dynamics_values(result_df, category, only_ok=True):
    """Values and errors of one category, failed fits set to NaN."""
    values = result_df[(category, "value")].astype(float)
    errors = result_df[(category, "error")].astype(float)
    if only_ok and ("Fit", "fit_ok") in result_df.columns:
        ok = result_df[("Fit", "fit_ok")].fillna(False).astype(bool)
        values, errors = values.where(ok), errors.where(ok)
    return values, errors


def _dynamics_bars(ax, values, errors, color):
    st = _style()
    ind = np.arange(len(values))
    ax.bar(
        ind,
        values,
        width=st["bar_width"],
        yerr=errors,
        color=color,
        error_kw={"elinewidth": st["error_width"], "capsize": st["cap_size"],
                  "ecolor": st["error_color"]},
        **_bar_kw(),
    )
    return ind


def _dynamics_color(category):
    """Default bar colour of a dynamics category from the style."""
    st = _style()
    if category == "hetNOE":
        return st["color_hetnoe"]
    return st["color_time"] if category.startswith("T") else st["color_rate"]


@_styled
def plot_relaxation_rates(
    result_df,
    show="both",
    ylim=None,
    color=None,
    output_dir=None,
    only_ok=True,
    show_plot=None,
    formats=None,
):
    """
    Bar plots of R1/R2 and/or T1/T2 (or hetNOE) per residue with error bars.
    Each value gets its own figure (e.g. R2.png and T2.png).

    Args:
        result_df (pd.DataFrame):
            Output of ``fit_relaxation`` or ``calc_hetnoe``.
        show (str, optional):
            'rate' (R in s^-1), 'time' (T in ms) or 'both' (default). Ignored for hetNOE.
        ylim (float, tuple or dict, optional):
            Upper y-limit or (lower, upper). With show='both' use a dict per value,
            e.g. ``{"R2": 12, "T2": (0, 400)}``.
        color (str or dict, optional):
            Bar color, or a dict per value, e.g. ``{"R2": "navy", "T2": "olive"}``.
            Default: from the plot style (color_rate, color_time, color_hetnoe).
        output_dir (str or Path, optional):
            Base directory for the plots. Defaults to the analysis folder.
        only_ok (bool, optional):
            Hide peaks whose fit failed. Defaults to True.
        show_plot (bool, optional):
            Show the figures. Default: plot style ('show').
        formats (str or list, optional):
            File formats, e.g. ["png", "svg"]. Default: plot style ('formats').
    """
    if show not in ("rate", "time", "both"):
        raise ValueError("show must be 'rate', 'time' or 'both' (show_plot=False hides the figures).")

    rate = _dynamics_category(result_df, "rate")
    if rate == "hetNOE":
        categories = [rate]
    elif show == "both":
        categories = [rate, _dynamics_category(result_df, "time")]
    else:
        categories = [_dynamics_category(result_df, show)]

    # One ylim does not fit R (s^-1) and T (ms) at the same time
    if ylim is not None and not isinstance(ylim, dict) and len(categories) > 1:
        print(f"ℹ️ ylim ignored for show='both' – use e.g. "
              f"ylim={{'{categories[0]}': 12, '{categories[1]}': 300}}.")
        ylim = None

    plot_x, x_axis_name = _get_x_axis_data(result_df)
    analysis_name = result_df.attrs.get("analysis_name", "")

    for category in categories:
        default = _dynamics_color(category)
        bar_color = color.get(category, default) if isinstance(color, dict) else color or default
        lim = ylim.get(category) if isinstance(ylim, dict) else ylim

        values, errors = _dynamics_values(result_df, category, only_ok)
        fig, ax = plt.subplots(figsize=_bar_figsize(len(values)))
        _dynamics_bars(ax, values, errors, bar_color)
        _bar_axes(ax, plot_x, x_axis_name, _dynamics_label(category),
                  f"{category}: {analysis_name}".rstrip(": "))
        if category == "hetNOE":
            _zero_line(ax)
        if lim is not None:
            ax.set_ylim(lim if isinstance(lim, (tuple, list)) else (0, lim))

        _save_plot(fig, category, result_df, output_dir, formats)
        _finish(fig, show_plot)


@_styled
def plot_relaxation_curves(
    result_df,
    per_page=16,
    ncols=4,
    color=None,
    point_color=None,
    marker="o",
    output_dir=None,
    max_rel_error=0.2,
    show_plot=None,
    formats=None,
):
    """
    Plots the measured decay of every peak together with its fitted curve.
    Intensities are normalized to the fitted I0. Several pages are saved if needed.
    Fits with a relative error (R_err / R) above ``max_rel_error`` are marked in orange.

    Args:
        result_df (pd.DataFrame):
            Output of ``fit_relaxation`` (directly, not re-loaded from Excel).
        per_page (int, optional):
            Number of peaks per figure. Defaults to 16 (4 x 4).
        ncols (int, optional):
            Number of subplot columns. Defaults to 4.
        color (str, optional):
            Color of the fitted curve. Default: plot style (curve_fit_color).
        point_color (str, optional):
            Color of the measured points. Default: plot style (curve_point_color).
        marker (str, optional):
            Marker of the measured points: 'o' (dots, default) or 'x' (crosses).
        output_dir (str or Path, optional):
            Base directory for the plots. Defaults to the analysis folder.
        max_rel_error (float, optional):
            Threshold for marking uncertain fits. Defaults to 0.2 (20 %).
        show_plot (bool, optional):
            Show the figures. Default: plot style ('show').
        formats (str or list, optional):
            File formats, e.g. ["png", "svg"]. Default: plot style ('formats').
    """
    st = _style()
    color = color or st["curve_fit_color"]
    point_color = point_color or st["curve_point_color"]
    warn_color = st["curve_uncertain_color"]

    delays = result_df.attrs.get("delays_s")
    if not delays:
        print("❌ No delay information found – use the DataFrame returned by fit_relaxation.")
        return

    rate = result_df.attrs.get("dynamics_metric", "R")
    model = result_df.attrs.get("model", "exp2")
    intensities = result_df["Intensity"]
    t_ms = np.array([delays[c] for c in intensities.columns]) * 1000
    t_fine = np.linspace(0, t_ms.max() * 1.05, 200)

    plot_x, _ = _get_x_axis_data(result_df)
    rows = np.where(intensities.notna().any(axis=1).to_numpy())[0]
    if len(rows) == 0:
        print("❌ No intensities to plot.")
        return

    panel_w, panel_h = st["curve_panel_size"]
    pages = [rows[i : i + per_page] for i in range(0, len(rows), per_page)]
    for page_no, page in enumerate(pages, start=1):
        nrows = int(np.ceil(len(page) / ncols))
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(ncols * panel_w, nrows * panel_h), sharex=True, sharey=True,
            squeeze=False,
        )
        for ax in axes.flat[len(page):]:
            ax.set_visible(False)

        for ax, row in zip(axes.flat, page):
            y = intensities.iloc[row].to_numpy(dtype=float)
            i0 = result_df[("Fit", "I0")].iloc[row]
            r = result_df[(rate, "value")].iloc[row]
            r_err = result_df[(rate, "error")].iloc[row]
            offset = result_df[("Fit", "offset")].iloc[row]
            ok = bool(result_df[("Fit", "fit_ok")].fillna(False).iloc[row])

            norm = i0 if ok and np.isfinite(i0) and i0 > 0 else np.nanmax(np.abs(y))
            ax.plot(t_ms, y / norm, linestyle="none", marker=marker, color=point_color,
                    markersize=st["curve_marker_size"],
                    markeredgewidth=1.2 if marker == "x" else 0.5, zorder=3)

            if ok:
                off = offset if model == "exp3" and np.isfinite(offset) else 0.0
                fit = (i0 * np.exp(-r * t_fine / 1000) + off) / norm
                uncertain = np.isfinite(r_err / r) and r_err / r > max_rel_error
                fit_color = warn_color if uncertain else color
                ax.plot(t_fine, fit, "-", color=fit_color, linewidth=1)
                ax.text(
                    0.95, 0.9, f"{r:.2f} ± {r_err:.2f}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=st["curve_text_size"],
                    color=warn_color if uncertain else "black",
                )
                if uncertain:
                    for spine in ax.spines.values():
                        spine.set_edgecolor(warn_color)
                        spine.set_linewidth(1.5)
            else:
                ax.text(0.95, 0.9, "fit failed", transform=ax.transAxes,
                        ha="right", va="top", fontsize=st["curve_text_size"],
                        color=st["curve_failed_color"])

            ax.set_title(plot_x[row], fontsize=st["curve_title_size"],
                         fontfamily=st["residue_font"])
            ax.tick_params(labelsize=st["curve_tick_size"])
            ax.set_ylim(-0.05, 1.15)

        # x labels on the lowest used panel of each column (last page may be incomplete)
        for col in range(ncols):
            used = [r for r in range(nrows) if r * ncols + col < len(page)]
            if used:
                ax = axes[used[-1], col]
                ax.xaxis.set_tick_params(labelbottom=True)
                ax.set_xlabel("Delay (ms)", fontsize=st["curve_label_size"])
        for ax in axes[:, 0]:
            ax.set_ylabel(r"$I/I_0$", fontsize=st["curve_label_size"])

        if st["titles"]:
            fig.suptitle(
                f"{rate} decays (s$^{{-1}}$) – page {page_no}/{len(pages)}",
                size=st["curve_suptitle_size"],
            )
        fig.tight_layout()
        _save_plot(fig, f"{rate}_curves_{page_no}", result_df, output_dir, formats)
        _finish(fig, show_plot)


@_styled
def plot_dynamics_overview(
    results,
    show="rate",
    colors=None,
    output_dir=None,
    filename="dynamics_overview",
    only_ok=True,
    show_plot=None,
    formats=None,
):
    """
    Stacks several dynamics results (e.g. R1, R2 and hetNOE) in one figure with a
    common residue axis. Several results of the same kind (e.g. R2 at 600 and 800 MHz)
    get their own panel, labelled with their analysis name (the ``filename`` of the fit).

    Args:
        results (list):
            DataFrames from ``fit_relaxation`` / ``calc_hetnoe``.
        show (str, optional):
            'rate' (default) or 'time' for the relaxation results.
        colors (list, optional):
            One color per result. Default: plot style (overview_colors).
        output_dir (str or Path, optional):
            Base directory. Defaults to the folder of the first result.
        filename (str, optional):
            Name of the file (saved in <output_dir>/plots/).
        only_ok (bool, optional):
            Hide peaks whose fit failed. Defaults to True.
        show_plot (bool, optional):
            Show the figure. Default: plot style ('show').
        formats (str or list, optional):
            File formats, e.g. ["png", "svg"]. Default: plot style ('formats').
    """
    st = _style()
    if colors is None:
        colors = st["overview_colors"]

    categories = [_dynamics_category(res, show) for res in results]
    panels = {}  # unique key -> (category, values/errors, y label)
    for i, (res, category) in enumerate(zip(results, categories)):
        values, errors = _dynamics_values(res, category, only_ok)
        key, ylabel = category, _dynamics_label(category)
        if categories.count(category) > 1:
            name = res.attrs.get("analysis_name") or f"#{i + 1}"
            key = f"{category} {name}"
            ylabel = f"{ylabel}\n{name}"
        while key in panels:  # same analysis name twice
            key += "'"
        panels[key] = (category, pd.DataFrame({"value": values, "error": errors}), ylabel)

    combined = pd.concat({key: p[1] for key, p in panels.items()}, axis=1)
    order = natural_sort_order(combined.index.to_frame(index=False))
    combined = combined.iloc[order]

    meta = pd.DataFrame(index=combined.index)
    meta[("Metadata", "res_single")] = [
        get_one_letter(r) for r in combined.index.get_level_values("residue_name")
    ]
    meta.columns = pd.MultiIndex.from_tuples(meta.columns)
    plot_x, x_axis_name = _get_x_axis_data(meta)

    n = len(panels)
    fig, axes = plt.subplots(
        n, 1, figsize=_bar_figsize(len(combined), st["panel_height"] * n), sharex=True,
        squeeze=False,
    )
    for i, ((key, (category, _, ylabel)), ax) in enumerate(zip(panels.items(), axes[:, 0])):
        _dynamics_bars(
            ax, combined[(key, "value")], combined[(key, "error")], colors[i % len(colors)],
        )
        is_last = i == n - 1
        _bar_axes(ax, plot_x, x_axis_name if is_last else None, ylabel, None, overview=True)
        if category == "hetNOE":
            _zero_line(ax)
    fig.tight_layout()

    base = Path(output_dir) if output_dir else Path(results[0].attrs.get("output_dir", "results"))
    paths = _savefig(fig, base / "plots", filename, formats)
    print(f"✅ Saved overview to {paths[0]}")
    _finish(fig, show_plot)


# =============================================================================
# CheSPI (run_chespi)
# =============================================================================

# Sign of a helix-like secondary shift per nucleus (sign of the first CheSPI weight,
# Nielsen & Mulder 2021, Fig. 1): Cα, C' and Hβ are > 0 in helices, Cβ, Hα, N and HN < 0
SCS_HELIX_SIGN = {"CA": 1, "CO": 1, "HB": 1, "CA-CB": 1, "CB": -1, "HA": -1, "N": -1, "HN": -1}

# Order of the DSSP classes in the stacked SS8 plot (helices, turn, strands, bend, coil)
SS8_ORDER = [
    ("H", "H α-helix"), ("G", "G 3$_{10}$-helix"), ("I", "I π-helix"), ("T", "T turn"),
    ("E", "E strand"), ("B", "B bridge"), ("S", "S bend"), ("-", "– coil"),
]


def _chespi_rgb(pc1, pc2):
    """CheSPI colour of a residue (Nielsen & Mulder 2021, Eq. 4-5; as in CheSPI)."""
    i = (np.clip(pc1, -12, 12) + 12) / 24
    j = (np.clip(pc2, -8, 8) + 8) / 16
    return (float(i), float(1 - j), float(1 - i))


def _draw_signed(ax, values, sign=1):
    """
    Bars coloured by direction: helix-like red, extended-like blue. ``sign`` is the
    sign of a helix-like value (+1 for Cα, C', PC1; -1 for Cβ, Hα, N, HN).
    """
    st = _style()
    v = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0)
    colors = [st["color_positive"] if x * sign >= 0 else st["color_negative"] for x in v]
    ax.bar(np.arange(len(v)), v, color=colors, width=st["bar_width"], **_bar_kw())
    _zero_line(ax)


def _direction_legend(ax, sign, loc="best", ncol=1):
    """Legend for _draw_signed: which sign is helix-like for this nucleus."""
    st = _style()
    helix, ext = ("> 0", "< 0") if sign > 0 else ("< 0", "> 0")
    ax.legend(handles=[_patch(st["color_positive"], f"helix-like ({helix})"),
                       _patch(st["color_negative"], f"extended-like ({ext})")],
              loc=loc, ncol=ncol, **_legend_kw())


def _draw_pc2(ax, pc2, legend=True):
    """PC2: < 0 turn-like (green), > 0 regular helix or strand (purple, as in CheSPI colours)."""
    st = _style()
    v = np.nan_to_num(np.asarray(pc2, dtype=float), nan=0.0)
    colors = [st["color_regular"] if x >= 0 else st["color_turn"] for x in v]
    ax.bar(np.arange(len(v)), v, color=colors, width=st["bar_width"], **_bar_kw())
    _zero_line(ax)
    if legend:
        ax.legend(handles=[_patch(st["color_regular"], "regular helix / strand (> 0)"),
                           _patch(st["color_turn"], "turn-like (< 0)")],
                  loc="best", **_legend_kw())


def _draw_stacked(ax, layers, ymax=1.18):
    """Populations stacked from 0 to 1; layers = [(values, color, label), ...]."""
    st = _style()
    n = len(layers[0][0])
    bottom = np.zeros(n)
    for vals, color, _ in layers:
        v = np.clip(np.nan_to_num(np.asarray(vals, dtype=float), nan=0.0), 0, None)
        ax.bar(np.arange(n), v, bottom=bottom, color=color, width=st["bar_width"], **_bar_kw())
        bottom += v
    ax.set_ylim(0, ymax)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    handles = [_patch(c, lab) for _, c, lab in layers]
    ax.legend(handles=handles, loc="upper center", ncol=len(handles), **_legend_kw())


def _z_limits(ax, zz):
    """Free space above the bars for a one-line legend (as for the populations)."""
    zmax = max(float(np.max(zz)) if len(zz) else 0.0, 8.0)
    zmin = min(float(np.min(zz)) if len(zz) else 0.0, 0.0)
    ax.set_ylim(zmin - 0.05 * (zmax - zmin), zmax + 0.35 * (zmax - zmin))


# CheZOD Z limits: Z = 8 order / disorder in CheSPI (Nielsen & Mulder 2021) and fully
# formed structure above 8; Z = 3 disorder limit of CheZOD, 3-8 partially formed /
# fractionally populated structure (Nielsen & Mulder 2016)
Z_LINES = ((8.0, "--"), (3.0, ":"))


def _z_lines(ax):
    st = _style()
    _zero_line(ax)
    for z, style in Z_LINES:
        ax.axhline(z, color=st["threshold_color"], linestyle=style, linewidth=st["threshold_width"])


def _z_line_handles():
    """Legend entries for the Z = 8 and Z = 3 lines."""
    from matplotlib.lines import Line2D

    st = _style()
    return [Line2D([], [], color=st["threshold_color"], linestyle=style,
                   linewidth=st["threshold_width"], label=f"Z = {z:g}") for z, style in Z_LINES]


def _draw_zscore(ax, z):
    """CheZOD Z-scores coloured by order (limits 3 and 8, see Z_LINES)."""
    st = _style()
    c_ord, c_part, c_dis = st["color_ordered"], st["color_partial"], st["color_disordered"]
    zz = np.nan_to_num(np.asarray(z, dtype=float), nan=0.0)
    colors = [c_ord if v >= 8 else c_part if v >= 3 else c_dis for v in zz]
    ax.bar(np.arange(len(zz)), zz, color=colors, width=st["bar_width"], **_bar_kw())
    _z_lines(ax)
    _z_limits(ax, zz)
    handles = [_patch(c_ord, "ordered (Z ≥ 8)"), _patch(c_part, "partially formed (3 ≤ Z < 8)"),
               _patch(c_dis, "disordered (Z < 3)")] + _z_line_handles()
    ax.legend(handles=handles, loc="upper center", ncol=len(handles), **_legend_kw())


def _draw_chespi_colors(ax, z, pc1, pc2):
    """CheSPI colour plot (as in CheSPI and Fig. 4a of the paper): bar height = CheZOD Z,
    colour from PC1 / PC2 (red helix, blue extended, green turn, grey disordered)."""
    st = _style()
    zz = np.nan_to_num(np.asarray(z, dtype=float), nan=0.0)
    colors = [_chespi_rgb(a, b) if np.isfinite(a) and np.isfinite(b) else (1, 1, 1)
              for a, b in zip(pc1, pc2)]
    ax.bar(np.arange(len(zz)), zz, color=colors, width=st["bar_width"], **_bar_kw())
    _z_lines(ax)
    _z_limits(ax, zz)
    # points of the CheSPI colour map (paper, Fig. 2b) as colour key
    examples = [((10.0, 3.0), "helix"), ((10.0, -4.0), "helix end"), ((2.0, -7.0), "turn"),
                ((-10.0, 4.0), "extended"), ((0.0, 0.0), "disordered")]
    handles = [_patch(_chespi_rgb(*pc), lab) for pc, lab in examples]
    handles += _z_line_handles()
    ax.legend(handles=handles, loc="upper center", ncol=len(handles), **_legend_kw())


def _draw_ss8(ax, df, ymax=1.18):
    """DSSP 8-state probabilities of CheSPI, stacked (sum = 1)."""
    st = _style()
    layers = []
    for key, label in SS8_ORDER:
        col = f"P8_{key}"
        vals = df[col].to_numpy(dtype=float) if col in df.columns else np.zeros(len(df))
        layers.append((vals, st["ss8_colors"][key], label))
    _draw_stacked(ax, layers, ymax=ymax)


@_styled
def plot_chespi(chespi_df, output_dir=None, show_plot=None, formats=None):
    """
    Plots of a run_chespi result (same style as the CSP plots), saved in
    ``output_dir`` (default: the shift list folder of the result):

      * ``00_summary/``: ΔδCα−ΔδCβ, CheSPI colours (height = CheZOD Z) and populations
      * ``01_secondary_shifts/``: secondary shifts vs. POTENCI random coil per nucleus
        (re-referenced as in CheSPI; only nuclei with data) and an overview
      * ``02_CheSPI/``: CheSPI colours, populations, CheZOD Z-score, PC1, PC2,
        DSSP 8-state prediction, an overview and an overview with the DSSP 8-state panel

    Residues without CheSPI result (no shifts in the 3-residue window) stay empty.
    Residues next to a gap still get values from their neighbours.

    Colours of the secondary shifts and PC1: red = helix-like, blue = extended-like. For
    Cβ, Hα, N and HN negative values are helix-like (Nielsen & Mulder 2021, Fig. 1).
    PC2: green = turn-like (< 0), purple = regular helix or strand (> 0).
    CheZOD Z: Z >= 8 fully formed structure (CheSPI: Z < 8 disordered), 3 <= Z < 8
    partially formed / fractionally populated, Z < 3 disordered (CheZOD, Nielsen & Mulder
    2016). Fully formed helices and strands reach about 13-15.

    ``show_plot``: show every figure (e.g. in the Spyder plot pane). Default: plot style
    ('show'). ``formats``: e.g. ["png", "svg"], default: plot style.
    """
    st = _style()
    df = chespi_df
    name = df.attrs.get("name", "CheSPI")
    out = Path(output_dir) if output_dir else Path(df.attrs.get("output_dir", "results"))

    codes = df["sequence_code"].astype(int).astype(str)
    px = (codes + " " + df["res_single"].astype(str)).tolist()
    n = len(px)
    X = "Residue"

    def single():
        return plt.subplots(figsize=_bar_figsize(n))

    def overview(panels):
        fig, axes = plt.subplots(panels, 1, figsize=_bar_figsize(n, st["panel_height"] * panels),
                                 sharex=True, squeeze=False)
        return fig, axes[:, 0]

    def save(fig, path):
        # the names below have no dots, so path.stem is the full name
        _savefig(fig, path.parent, path.stem, formats)
        _finish(fig, show_plot)

    def col(key):
        return df[key].to_numpy(dtype=float) if key in df.columns else np.full(n, np.nan)

    # ---------------------------------------------------------------- secondary shifts
    offsets = df.attrs.get("offsets", {})

    def ref_note(atoms):
        """Reference of the secondary shifts with the re-referencing offsets of ``atoms``."""
        names = {"C": "C'", "H": "HN"}
        off = ", ".join(f"{names.get(a, a)} {offsets[a]:+.3f}" for a in atoms
                        if abs(offsets.get(a, 0.0)) > 0)
        return "vs. POTENCI random coil" + (f", re-referenced {off} ppm" if off else "")

    ca, cb = col("SCS_CA"), col("SCS_CB")
    scs_all = {
        "CA": (ca, r"$\Delta\delta\,\mathrm{C}\alpha$ (ppm)", r"C$\alpha$ secondary shifts"),
        "CB": (cb, r"$\Delta\delta\,\mathrm{C}\beta$ (ppm)", r"C$\beta$ secondary shifts"),
        "CO": (col("SCS_C"), r"$\Delta\delta\,\mathrm{C}'$ (ppm)", r"C$'$ secondary shifts"),
        "N": (col("SCS_N"), r"$\Delta\delta\,\mathrm{N}$ (ppm)", "N secondary shifts"),
        "HN": (col("SCS_H"), r"$\Delta\delta\,\mathrm{H}^N$ (ppm)", r"H$^N$ secondary shifts"),
        "HA": (col("SCS_HA"), r"$\Delta\delta\,\mathrm{H}\alpha$ (ppm)",
               r"H$\alpha$ secondary shifts"),
        "HB": (col("SCS_HB"), r"$\Delta\delta\,\mathrm{H}\beta$ (ppm)",
               r"H$\beta$ secondary shifts"),
        "CA-CB": (ca - cb, r"$\Delta\delta\mathrm{C}\alpha - \Delta\delta\mathrm{C}\beta$ (ppm)",
                  r"$\Delta\delta$C$\alpha$ $-$ $\Delta\delta$C$\beta$"),
    }
    scs = {k: v for k, v in scs_all.items() if np.isfinite(v[0]).any()}
    # CheSPI atom names behind every plot (for the re-referencing offsets in the title)
    scs_atoms = {"CA": ["CA"], "CB": ["CB"], "CO": ["C"], "N": ["N"], "HN": ["H"],
                 "HA": ["HA"], "HB": ["HB"], "CA-CB": ["CA", "CB"]}

    d = out / "01_secondary_shifts"
    for key, (vals, ylabel, title) in scs.items():
        fig, ax = single()
        _draw_signed(ax, vals, SCS_HELIX_SIGN[key])
        _direction_legend(ax, SCS_HELIX_SIGN[key])
        _bar_axes(ax, px, X, ylabel, f"{title} {ref_note(scs_atoms[key])}")
        save(fig, d / f"SCS_{key}.png")

    if scs:
        fig, axes = overview(len(scs))
        for i, (ax, (key, (vals, ylabel, _))) in enumerate(zip(axes, scs.items())):
            _draw_signed(ax, vals, SCS_HELIX_SIGN[key])
            _direction_legend(ax, SCS_HELIX_SIGN[key])
            title = (f"Secondary shifts {ref_note(['CA', 'CB', 'C', 'N', 'H', 'HA', 'HB'])}"
                     if i == 0 else None)
            _bar_axes(ax, px, X if i == len(scs) - 1 else None, ylabel, title, overview=True)
        save(fig, d / "SCS_overview.png")

    # ---------------------------------------------------------------- CheSPI
    # stacked from the bottom: helix, turn, non-folded, extended (on top)
    layers = [(col("P_helix"), st["color_helix"], "Helix ($P_H$)"),
              (col("P_turn"), st["color_turn"], "Turn ($P_T$)"),
              (col("P_coil"), st["color_coil"], "Non-folded ($P_N$)"),
              (col("P_extended"), st["color_extended"], "Extended ($P_E$)")]
    z, pc1, pc2 = col("CheZOD_Z"), col("PC1"), col("PC2")
    has_ss8 = any(f"P8_{k}" in df.columns for k, _ in SS8_ORDER)

    # residues without CheSPI result (no shifts in the 3-residue window) stay empty
    def chespi_axes(ax, xlabel, ylabel, title, overview_panel=False):
        _bar_axes(ax, px, xlabel, ylabel, title, overview=overview_panel)

    d = out / "02_CheSPI"
    fig, ax = single()
    _draw_chespi_colors(ax, z, pc1, pc2)
    chespi_axes(ax, X, "CheZOD Z-score", "CheSPI colours (bar height = CheZOD Z-score)")
    save(fig, d / "CheSPI_colors.png")

    fig, ax = single()
    _draw_stacked(ax, layers)
    chespi_axes(ax, X, "CheSPI population", "CheSPI secondary structure populations (sum = 1)")
    save(fig, d / "CheSPI_populations.png")

    fig, ax = single()
    _draw_zscore(ax, z)
    chespi_axes(ax, X, "CheZOD Z-score", "CheZOD Z-score (deviation from random coil)")
    save(fig, d / "CheZOD_Zscore.png")

    fig, ax = single()
    _draw_signed(ax, pc1)
    _direction_legend(ax, 1)
    chespi_axes(ax, X, "CheSPI PC1", "CheSPI PC1 (> 0 helical / < 0 extended / ~0 disordered)")
    save(fig, d / "CheSPI_PC1.png")

    fig, ax = single()
    _draw_pc2(ax, pc2)
    chespi_axes(ax, X, "CheSPI PC2", "CheSPI PC2 (< 0 turn-like / > 0 regular helix or strand)")
    save(fig, d / "CheSPI_PC2.png")

    if has_ss8:
        fig, ax = single()
        _draw_ss8(ax, df)
        chespi_axes(ax, X, "Probability", "CheSPI DSSP 8-state prediction (probabilities)")
        save(fig, d / "CheSPI_SS8.png")

    # overview: colours, populations, PC1, PC2 (+ DSSP 8-state in a second file)
    for with_ss8 in ([False, True] if has_ss8 else [False]):
        panels = 5 if with_ss8 else 4
        fig, axes = overview(panels)
        _draw_chespi_colors(axes[0], z, pc1, pc2)
        chespi_axes(axes[0], None, "CheZOD Z", None, True)
        _draw_stacked(axes[1], layers, ymax=1.3)
        chespi_axes(axes[1], None, "Population", None, True)
        _draw_signed(axes[2], pc1)
        _direction_legend(axes[2], 1)
        chespi_axes(axes[2], None, "PC1 (+ helix)", None, True)
        _draw_pc2(axes[3], pc2)
        chespi_axes(axes[3], None if with_ss8 else X, "PC2 (− turn)", None, True)
        if with_ss8:
            _draw_ss8(axes[4], df, ymax=1.3)
            chespi_axes(axes[4], X, "DSSP 8-state", None, True)
        save(fig, d / ("CheSPI_overview_SS8.png" if with_ss8 else "CheSPI_overview.png"))

    # ---------------------------------------------------------------- summary
    # secondary shifts (ΔδCα−ΔδCβ, if available), CheSPI colours, populations
    d = out / "00_summary"
    has_cacb = np.isfinite(ca - cb).any()
    fig, axes = overview(3 if has_cacb else 2)
    k = 0
    if has_cacb:
        _draw_signed(axes[0], ca - cb)
        _direction_legend(axes[0], 1)
        chespi_axes(axes[0], None, r"$\Delta\delta$C$\alpha$$-$$\Delta\delta$C$\beta$ (ppm)",
                    None, True)
        k = 1
    _draw_chespi_colors(axes[k], z, pc1, pc2)
    chespi_axes(axes[k], None, "CheZOD Z", None, True)
    _draw_stacked(axes[k + 1], layers, ymax=1.3)
    chespi_axes(axes[k + 1], X, "CheSPI population", None, True)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(name))
    save(fig, d / f"summary_{safe}_secondary_structure.png")

    print(f"   plots -> {out}/00_summary, 01_secondary_shifts, 02_CheSPI")
