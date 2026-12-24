# Supporting-figure drawing copy, made by update_2026-12-02/plos/si_polish_2026-12-19/figures/
# make_polish_copies.py from update_2026-12-02/plos/rewrite_2026-12-13/figures/figs_exp76_rewrite.py
# (SHA-256 10769afb7ed04e215f9627794e24c5fadcf87397ce514c4f8e89f95aa725f1cf, unchanged).
# Only the set labels of figS10 (S7 Fig) differ. The unified diff is kept beside this file. The docstring below is the source's.
"""Pruning-check supporting figure (experiment 76).


Every plotted value is read from results/exp76_reading.json and from nothing else (plan section 9 of
update_2026-12-02/plos/rewrite_2026-12-13/runs/PLAN_exp76.md; ARCHITECTURE.md section E2). The style (typeface, sizes,
colours of the conditions, line patterns, axes placed in millimetres) is that of the figure set of 10 December 2026:
the module figs_exp70_inspection.py of the inspection round is imported read-only for its settings and helpers and is
not changed. This file writes nothing by itself; make_figures_rewrite.py calls figS10 and saves the file.

Panels:
  a  D_clock, D_M and R by pruning mode (index order, random order, no pruning) for three groups: the 20 new networks
     on the standard grid, the 20 new networks on the uniform grid, the 40 original networks on the standard grid;
     point and BCa 95% interval (key bca95); the margin of +-0.08 (rules.margin) shaded.
  b  F on the same three groups and F_DM on the standard grid (20 new, 40 original); point and BCa 95% interval;
     band boundaries at 1/3 and 2/3 with the band letters.
  c  The weight-space gap, typical minus condition (stored.wsel.<condition>.by_age[i].gap), against age, for the
     age-locked, onset-locked and matched-plasticity conditions on the 40 original networks; point and BCa 95% band;
     sensory onset (rules.sensory_onset_pcw) marked.
The mode names follow STYLE.md: "index order" is the tag mode "coded".
"""
from __future__ import annotations

import importlib.util
import os
import sys

sys.dont_write_bytecode = True
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
N_DIR = os.path.join(ROOT, "update_2026-12-02", "plos", "inspection_2026-12-10")
READING = os.path.join(ROOT, "results", "exp76_reading.json")


def _load_x():
    if "figs_exp70_inspection" in sys.modules:
        return sys.modules["figs_exp70_inspection"]
    if N_DIR not in sys.path:
        sys.path.insert(0, N_DIR)
    spec = importlib.util.spec_from_file_location("figs_exp70_inspection",
                                                  os.path.join(N_DIR, "figs_exp70_inspection.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["figs_exp70_inspection"] = mod
    spec.loader.exec_module(mod)
    return mod


X = _load_x()
import numpy as np                       # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402

# the three pruning modes: tag name, printed name, marker, face, edge
MODES = (("coded", "index order", "o", X.INK, X.INK),
         ("random", "random order", "s", "white", X.INK),
         ("none", "no pruning", "^", X.MUTED, X.MUTED))
MODE_DX = (-0.24, 0.0, 0.24)             # layout: the three modes beside each other within a group
# set, grid, tick label (the grid), set label printed in the row below the ticks
GROUPS = (("F20", "G25", "standard\ngrid", "20 new\nnetworks"),
          ("F20", "U60", "uniform\ngrid", "20 new\nnetworks"),
          ("D40", "G25", "standard\ngrid", "40 original\nnetworks"))
READOUTS = (("D_clock", "Age-locked deficit, D$_{clock}$"),
            ("D_M", "Matched-plasticity loss, D$_{M}$"),
            ("R", "Deficit under onset-locked\nclosure, R"))
CONDS = (("clock45", "age-locked", 0.0855), ("dose45", "matched plasticity", 0.0645),
         ("lag45", "onset-locked", 0.0125))   # label heights (layout only): just above each adult curve
COND_COLOUR = {"clock45": X.COL["clock"], "lag45": X.COL["lag"], "dose45": X.COL["dose"]}
COND_LS = {"clock45": "-", "lag45": X.ARM_LS["lag"], "dose45": X.ARM_LS["dose"]}
MS = 3.2
ROW_A, ROW_B, AX_H = 14, 86, 42          # mm from the top edge; axes height (mm)


def point_interval(ax, x, q, mode):
    """One point with its BCa 95% interval (q['point'], q['bca95']); returns the cell drawn."""
    _, _, mk, face, edge = mode
    lo, hi = q["bca95"]
    ax.plot([x, x], [lo, hi], color=edge, lw=0.9, solid_capstyle="butt", zorder=3)
    ax.plot(x, q["point"], mk, ms=MS, mfc=face, mec=edge, mew=0.8, ls="none", zorder=4)
    return {"x": x, "point": q["point"], "lo": lo, "hi": hi}


def group_axis(ax, groups):
    """Grid names as tick labels; the network sets in a row below them (one label over neighbouring equal sets)."""
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_xticks(range(len(groups)), [g[2] for g in groups])
    runs = []
    for i, g in enumerate(groups):
        if runs and runs[-1][0] == g[3]:
            runs[-1][2] = i
        else:
            runs.append([g[3], i, i])
    for name, i0, i1 in runs:
        ax.annotate(name, ((i0 + i1) / 2, 0.0), xycoords=ax.get_xaxis_transform(), xytext=(0, -24),
                    textcoords="offset points", ha="center", va="top", color=X.INK)


def figS10(J):
    """Draw S10 Fig from the parsed exp76_reading.json; returns (figure, record of every plotted cell)."""
    margin = float(J["rules"]["margin"])
    onset = float(J["rules"]["sensory_onset_pcw"])
    cells = []
    fig = X.new_fig(146)
    # ---------------------------------------------------------------- key of the modes (top of the figure)
    handles = [Line2D([], [], marker=mk, ms=MS, mfc=face, mec=edge, mew=0.8, color=edge, lw=0.9)
               for _, _, mk, face, edge in MODES]
    fig.legend(handles, [m[1] for m in MODES], loc="upper left", bbox_to_anchor=(14 * X.MM / X.WIDTH, 1.0),
               ncol=3, handlelength=1.2, columnspacing=1.6, borderaxespad=0.3)
    # ---------------------------------------------------------------- a: the three deficits
    ylim_a = (-0.10, 0.28)
    axa = []
    for k, (q, title) in enumerate(READOUTS):
        ax = X.axmm(fig, 16 + k * 57, ROW_A, 50, AX_H)
        axa.append(ax)
        ax.axhspan(-margin, margin, color=X.STRIP, lw=0, zorder=0)
        ax.axhline(0.0, color=X.LINE, lw=0.5, zorder=1)
        for gi, (s, g, _, _) in enumerate(GROUPS):
            for mi, mode in enumerate(MODES):
                c = point_interval(ax, gi + MODE_DX[mi], J[s][g][mode[0]][q], mode)
                c.update(panel="a", quantity=q, set=s, grid=g, mode=mode[0],
                         key=f"exp76r:{s}.{g}.{mode[0]}.{q}.point,.bca95[0],.bca95[1]")
                cells.append(c)
        group_axis(ax, GROUPS)
        ax.set_ylim(*ylim_a)
        ax.yaxis.set_major_locator(X.MultipleLocator(0.1))
        ax.set_title(title, loc="left", pad=3)
        if k == 0:
            ax.set_ylabel("Loss of adult sharpness\n(fraction of typical)")
            # the margin, named once inside its strip, where no point of this axis falls
            ax.text(0.03, -margin, f"margin ±{margin:.2f}", transform=ax.get_yaxis_transform(),
                    ha="left", va="bottom", color=X.INK2)
        else:
            ax.set_yticklabels([])
    X.letter(axa[0], "a", left=24.0)
    # ---------------------------------------------------------------- b: F and F_DM
    ylim_b = (-0.45, 0.80)
    specs_b = (("F", "F, share left under\nonset-locked closure", GROUPS, 16, 48),
               ("F_DM", "F$_{DM}$, share left at\nequal total plasticity", (GROUPS[0], GROUPS[2]), 75, 32))
    axb = []
    for k, (q, title, groups, x0, w) in enumerate(specs_b):
        ax = X.axmm(fig, x0, ROW_B, w, AX_H)
        axb.append(ax)
        for lo, hi, b in ((-50, 1 / 3, "C"), (1 / 3, 2 / 3, "B"), (2 / 3, 50, "A")):
            ax.axhspan(lo, hi, color=X.FILL[b], lw=0, zorder=0)
        for t in (1 / 3, 2 / 3):
            ax.axhline(t, color=X.LINE, lw=0.6, zorder=1)
        ax.axhline(0.0, color=X.LINE, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
        for gi, (s, g, _, _) in enumerate(groups):
            for mi, mode in enumerate(MODES):
                c = point_interval(ax, gi + MODE_DX[mi], J[s][g][mode[0]][q], mode)
                c.update(panel="b", quantity=q, set=s, grid=g, mode=mode[0],
                         key=f"exp76r:{s}.{g}.{mode[0]}.{q}.point,.bca95[0],.bca95[1]")
                cells.append(c)
        group_axis(ax, groups)
        ax.set_ylim(*ylim_b)
        ax.yaxis.set_major_locator(X.MultipleLocator(0.25))
        ax.set_title(title, loc="left", pad=3)
        if k == 0:
            ax.set_ylabel("Share of the age-locked deficit")
        else:
            ax.set_yticklabels([])
        for y, b in ((0.0, "C"), (0.5, "B"), (0.735, "A")):   # band letters (layout), right of the axis
            ax.text(1.0, y, f" {b}", transform=ax.get_yaxis_transform(), ha="left", va="center", color=X.INK2)
    X.letter(axb[0], "b", left=24.0)
    # ---------------------------------------------------------------- c: weight-space gap by age
    W = J["stored"]["wsel"]
    ax = X.axmm(fig, 128, ROW_B, 55, AX_H)
    ax.axhline(0.0, color=X.LINE, lw=0.5, zorder=1)
    ax.axvline(onset, color=X.INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(onset, 1.0, " sensory onset", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            color=X.INK2)
    ages = np.array(W["ages_pcw"], dtype=float)
    for cond, name, y_lab in CONDS:
        by = W[cond]["by_age"]
        if [float(r["pcw"]) for r in by] != ages.tolist():
            raise SystemExit(f"S10 Fig: the ages of {cond} differ from stored.wsel.ages_pcw")
        pt = np.array([r["gap"]["point"] for r in by], dtype=float)
        lo = np.array([r["gap"]["bca95"][0] for r in by], dtype=float)
        hi = np.array([r["gap"]["bca95"][1] for r in by], dtype=float)
        colour = COND_COLOUR[cond]
        ax.fill_between(ages, lo, hi, color=X.tint(colour, 0.35), lw=0, zorder=2)
        ax.plot(ages, pt, color=colour, lw=1.1, ls=COND_LS[cond], zorder=3)
        ax.text(480, y_lab, name, transform=ax.transData, ha="right", va="bottom", color=X.INK)
        cells.append({"panel": "c", "condition": cond, "ages": ages.tolist(), "point": pt.tolist(),
                      "lo": lo.tolist(), "hi": hi.tolist(),
                      "key": f"exp76r:stored.wsel.{cond}.by_age[i].gap.point,.bca95[0],.bca95[1]"})
    X.logx(ax, ticks=(20, 50, 100, 200, 500), lim=(18.5, 540))
    ax.set_ylim(-0.005, 0.095)
    ax.yaxis.set_major_locator(X.MultipleLocator(0.02))
    ax.set_xlabel("Age (pcw)")
    ax.set_ylabel("Weight-space selectivity gap\n(typical − condition)")
    X.letter(ax, "c", left=24.0)
    info = {"cells": cells, "margin": margin, "sensory_onset_pcw": onset,
            "interval": "BCa 95% (key bca95) for every point, on both sets",
            "modes": {m[0]: m[1] for m in MODES}}
    return fig, info
