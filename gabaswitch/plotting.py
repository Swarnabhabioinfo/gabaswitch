"""Publication-style matplotlib helpers shared by the experiment scripts.

Colour choices are from the Wong (2011) colour-blind-safe palette.  Every
function takes an Axes so experiments can compose multi-panel figures.
"""

from __future__ import annotations

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import metrics as M  # noqa: E402

__all__ = ["PHENO_COLORS", "PHENO_LABELS", "setup_style", "plot_trajectory",
           "plot_preferred_map", "plot_tuning_curves", "birth_line"]

# Wong colour-blind-safe palette
PHENO_COLORS = {
    "typical": "#0072B2",            # blue
    "asd_kcc2_delay": "#D55E00",     # vermillion
    "asd_pruning_deficit": "#009E73",  # green
    "asd_combined": "#CC79A7",       # purple
}
PHENO_LABELS = {
    "typical": "Typical",
    "asd_kcc2_delay": "ASD: KCC2 delay",
    "asd_pruning_deficit": "ASD: pruning deficit",
    "asd_combined": "ASD: combined",
}

# Approximate term birth on the post-conception-week axis.
BIRTH_PCW = 40.0


def setup_style():
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,             # publication resolution
        "figure.facecolor": "white",    # opaque background (flattened to RGB on save)
        "savefig.facecolor": "white",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "lines.linewidth": 2.0,
    })


def color_for(label: str) -> str:
    return PHENO_COLORS.get(label, "#444444")


def nice_label(label: str) -> str:
    return PHENO_LABELS.get(label, label)


def birth_line(ax, pcw_axis=True, label="term birth"):
    """Mark term birth on a pcw x-axis."""
    if pcw_axis:
        ax.axvline(BIRTH_PCW, color="0.5", ls=":", lw=1.2, zorder=0)
        ymax = ax.get_ylim()[1]
        ax.text(BIRTH_PCW, ymax, "  " + label, color="0.4", va="top",
                ha="left", fontsize=8, rotation=90)


def loglabels(ax, ticks, axis="x"):
    """Plainly-numbered ticks on a log axis (matplotlib shows only one decade tick
    by default, unreadable when the data span less than a decade)."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(list(ticks)))
    a.set_minor_locator(NullLocator())
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def plot_trajectory(ax, hist, key, **kw):
    """Plot ``hist[key]`` vs pcw for one phenotype history dict."""
    label = hist.get("label", "")
    kw.setdefault("color", color_for(label))
    kw.setdefault("label", nice_label(label))
    ax.plot(hist["pcw"], hist[key], **kw)
    ax.set_xscale("log")
    return ax


def plot_preferred_map(ax, resp, positions, feature_deg, title=""):
    """Scatter the cortical sheet coloured by each cell's preferred feature."""
    pref = M.preferred_feature(resp, feature_deg)
    sel = M.selectivity_index(resp, feature_deg)
    valid = ~np.isnan(pref)
    sc = ax.scatter(positions[valid, 0], positions[valid, 1],
                    c=pref[valid], cmap="twilight", vmin=0, vmax=180,
                    s=18 + 60 * sel[valid], edgecolors="none")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title(title)
    return sc


def plot_tuning_curves(ax, resp, feature_deg, n=6, seed=0, title=""):
    """Overlay a few example cells' tuning curves (normalised)."""
    resp = np.asarray(resp, dtype=float)
    total = resp.sum(1)
    order = np.argsort(total)[::-1]
    order = order[total[order] > 3][:n]
    for i in order:
        y = resp[i] / (resp[i].max() + 1e-9)
        ax.plot(feature_deg, y, lw=1.4, alpha=0.8)
    ax.set_xlabel("stimulus feature (deg)")
    ax.set_ylabel("norm. response")
    ax.set_title(title)
