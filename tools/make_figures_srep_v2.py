#!/usr/bin/env python3
"""Figures of the updated 16 November paper (extended analysis figures).


Draws two figures from stored results only; no network is simulated.

  Fig8   Conditions tested after the declared run (the post hoc section), from the tables file written by
         experiments/exp75_tables.py.
           Phase 1 (default): --tables results/exp75_tables.json. Only the first 20 of the 40 declared networks
           (D20) exist; the figure says that the 20 new networks (F20) are not yet run.
           Phase 2: --tables results/exp75_tables_D20_F20.json --replace. F20 is drawn beside D20; F20 governs.
  FigS5  The BrainSpan transcript data behind the chloride schedule, with their fits. Per-sample values from
         data/brainspan_chloride/brainspan_chloride_genes.csv; donors from columns_metadata.csv inside
         data/brainspan_chloride/brainspan_genes_matrix.zip, matched by column order (the age labels must agree in
         every row, as in experiments/exp75_new_runs.py load_tables). The fit input and the declared fit are rebuilt
         with gabaswitch.brainspan, unchanged, and must equal results/exp75_transcript_fits.json exactly. The
         donor-bootstrap band uses the 2,000 stored resamples of that file. Single-nucleus midpoints come from
         data/chloride_switch_pooled_timing.json (the declared A4 input) and results/exp75_inputs/ (the corrected one).

Outputs
  figures/srep_v2/Fig8.pdf, Fig8.png, FigS5.pdf, FigS5.png (PDF vector, PNG 300 dpi; no EPS) and FIGURES_MANIFEST.json.
  results/exp75_figures_srep_v2.json (Phase 1) or results/exp75_figures_srep_v2_D20_F20.json (Phase 2): every count
  and value that the legends cite, with its source key. A results file is never overwritten (a clash gets a
  time-stamped name); a figure is overwritten only with --replace.

Colours follow tools/make_figures_exp70.py: the age-locked (clock) arm blue #2a78d6, the matched-plasticity (dose)
arm amber #eda100. The pair was checked with the dataviz validator (light mode: lightness band, chroma floor, CVD and
normal-vision separation pass; amber is below 3:1 on white, so every series is also named in text). Set identity
uses marker shape and fill, never colour alone.

Environment: Python 3 with single-threaded BLAS/OpenMP thread caps.

Labels updated on 2 and 3 December 2026 by update_2026-12-02/settle/patch_figure_labels.py:
true minus signs, E→E, "matched-plasticity arm", the rule for a degraded reference as the plan fixes it, and in Phase 2 a
dagger when either set's reference is degraded. No drawn value changed. Phase 2 layout, by
update_2026-12-02/settle/patch_figure_phase2_layout.py: the call column shows the F20 call, with an asterisk where
the D20 call differs; a shorter first key line; a closer bottom legend. Phase 1 output is unchanged.
"""
import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from gabaswitch.brainspan import BrainSpanGrounding, _logistic_fall, _logistic_rise  # noqa: E402
from gabaswitch.utils import minmax  # noqa: E402

RES = os.path.join(ROOT, "results")
OUT_DEFAULT = os.path.join(ROOT, "figures", "srep_v2")
TABLES_DEFAULT = os.path.join(RES, "exp75_tables.json")
GENES_CSV = os.path.join(ROOT, "data", "brainspan_chloride", "brainspan_chloride_genes.csv")
GENES_ZIP = os.path.join(ROOT, "data", "brainspan_chloride", "brainspan_genes_matrix.zip")
FITS = os.path.join(RES, "exp75_transcript_fits.json")
CHL = os.path.join(ROOT, "data", "chloride_switch_pooled_timing.json")
CHL2 = os.path.join(RES, "exp75_inputs", "pooled_timing_de2d6d1a.json")

MM = 1 / 25.4
WIDTH = 180 * MM
FS = 7
INK, INK2, MUTED, LINE = "#0b0b0b", "#52514e", "#8a8984", "#b8b7b2"
STRIP = "#ebeae6"
NOT_USED = "#c4c3be"
C_CLOCK, C_DOSE = "#2a78d6", "#eda100"
MARGIN = 0.08

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
    "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "legend.fontsize": FS, "figure.titlesize": FS, "axes.titlepad": 3, "axes.labelpad": 2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "xtick.minor.width": 0.4, "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK, "lines.linewidth": 1.0,
    "legend.frameon": False, "legend.handlelength": 1.6, "legend.borderaxespad": 0.2, "legend.labelspacing": 0.25,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.facecolor": "white", "axes.facecolor": "white",
    "mathtext.default": "regular"})


class Stop(SystemExit):
    pass


def stop(msg):
    raise Stop("make_figures_srep_v2: " + msg)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_head():
    try:
        return subprocess.run(["git", "--no-optional-locks", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=20).stdout.strip() or None
    except Exception:
        return None


def letter(ax, s, x=-0.02, y=1.0):
    ax.text(x, y, s, transform=ax.transAxes, fontweight="bold", ha="right", va="bottom")


def write_new(path, data: bytes) -> str:
    """Write a new file; never overwrite one (a clash gets a time-stamped name)."""
    target = path
    if os.path.exists(target):
        stem, ext = os.path.splitext(path)
        target = f"{stem}.{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}{ext}"
    tmp = f"{target}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.link(tmp, target)
    os.unlink(tmp)
    return target


# ----------------------------------------------------------------------------------------------------------------- #
# Figure 8: the conditions tested after the declared run
# ----------------------------------------------------------------------------------------------------------------- #
FOREST = [
    ("The declared specification, rerun", [("decl_test1_d45", "KCC2 delayed 45 weeks (declared primary)")]),
    ("Prenatal input", [("iso_g25", "Stimulus-free prenatal input"),
                        ("iso_u60", "The same, uniform 4-week grid")]),
    ("Age grid", [("unif", "Uniform 4-week grid, pruning scaled"),
                  ("unif_unscaled", "Uniform grid, pruning as coded")]),
    ("Caps on immature GABA (E_GABA)", [("caps_pre60", "Cap at −60 mV before 46 pcw"),
                                        ("caps_all60", "Cap at −60 mV, all ages"),
                                        ("caps_m585", "Cap at −58.5 mV, all ages"),
                                        ("caps_m650", "Cap at −65 mV, all ages")]),
    ("Homeostats", [("homeo_theta2x", "Threshold homeostat twice as fast"),
                    ("homeo_homeo2x", "Synaptic scaling twice as fast"),
                    ("homeo_sub1x", "20 bouts per age, homeostats at 1/4 step"),
                    ("homeo_fast2x", "20 bouts per age, homeostats at 1/2 step")]),
    ("Short-term depression", [("stp_ee", "On E→E synapses"),
                               ("stp_eeie", "On E→E and inhibitory synapses"),
                               ("stp_eeff", "On E→E and afferent synapses"),
                               ("stp_eeffie", "On E→E, afferent and inhibitory")]),
    ("Critical period and sensory onset", [("pcp_g25", "Postnatal critical period"),
                                           ("pcp_p60", "The same, dense grid"),
                                           ("pcp_p60_stdp05", "The same, STDP at half step"),
                                           ("early24", "Sensory onset at 24 pcw")]),
    ("From transcript to function", [("tl_term", "Transporter lag: typical switch at term"),
                                     ("ts_45", "Pure 45-week time shift")]),
    ("Damped clamps (check failed)", [("clamp_cap60", "Clamp with a −60 mV cap"),
                                                     ("clamp_nocap_r02", "Clamp, no cap, damping 0.02"),
                                                     ("clamp_nocap_r03", "Clamp, no cap, damping 0.03")]),
]
ETA = [("adult_eta0", "0"), ("adult_eta0_0025", "0.0025"), ("adult_eta0_005", "0.005"), ("adult_eta0_01", "0.01"),
       ("adult_eta0_02", "0.02"), ("adult_eta0_05", "0.05"), ("adult_eta0_1", "0.1")]
NK = [("nkcc1_flat0_05", 0.05), ("nkcc1_flat0_10", 0.10), ("nkcc1_flat0_1517", 0.1517), ("nkcc1_flat0_20", 0.20),
      ("nkcc1_flat0_25", 0.25), ("nkcc1_flat0_30", 0.30), ("nkcc1_flat0_3704", 0.3704), ("nkcc1_flat0_45", 0.45)]
NK_RISING = ("nkcc1_rising", 0.54)
FITS8 = ["fit_boot_lo", "fit_boot_hi", "fit_all_ages", "fit_cut60", "fit_cut100", "fit_cut150", "fit_cut1000",
         "fit_smooth1", "fit_smooth3", "fit_smooth7", "fit_neocortex", "fit_no12979", "fit_birth38"]
FIT_LABEL = {"fit_boot_lo": "bootstrap low", "fit_boot_hi": "bootstrap high", "fit_all_ages": "all ages"}
SPLICE = [("iso_g25", "iso_g25_settled", "stimulus-free, standard grid", "o"),
          ("iso_u60", "iso_u60_settled", "stimulus-free, uniform grid", "^"),
          ("split_g25", "split_g25_settled", "structured, standard grid", "D"),
          ("unif", "unif_settled", "structured, uniform grid", "v")]
CALL_SHORT = {"remains": "remains", "removed": "removed", "partly": "partly"}


class Cells:
    """Read cells of the one table of experiments/exp75_tables.py and record what was drawn."""

    def __init__(self, T):
        self.T = T
        self.rows = T["one_table"]["rows"]
        self.used = []

    def get(self, rid, s, q):
        c = (self.rows.get(rid) or {}).get("sets", {}).get(s, {}).get(q)
        if not isinstance(c, dict):
            return None
        if "value" in c and "point" not in c:
            if c.get("value") is None:
                return None
            self.used.append({"row": rid, "set": s, "quantity": q, "value": c["value"], "source": c.get("source")})
            return c
        if c.get("status") != "ok" or c.get("point") is None:
            return None
        self.used.append({"row": rid, "set": s, "quantity": q, "n": c.get("n"), "source": c.get("source"),
                          "point": c["point"], "lo": c.get("lo"), "hi": c.get("hi"), "call": c.get("call")})
        return c


def short_call(c):
    call = str(c.get("call") or "")
    if call.startswith("clamp invalid"):
        return "not interpreted"
    return CALL_SHORT.get(call.split(" ")[0], call)


def draw_point(ax, x, y, c, col, f20=False, horizontal=True, marker="o"):
    """One estimate with its governing 95% interval. D20: open marker; F20: filled marker of the same shape."""
    lo, hi, p = c.get("lo"), c.get("hi"), c["point"]
    if horizontal:
        ax.plot([lo, hi], [y, y], color=col, lw=1.0, solid_capstyle="butt", zorder=3)
        px, py = p, y
    else:
        ax.plot([x, x], [lo, hi], color=col, lw=1.0, solid_capstyle="butt", zorder=3)
        px, py = x, p
    if f20:
        ax.plot(px, py, marker=marker, ms=3.8, mfc=col, mec="white", mew=0.6, zorder=4, ls="none")
    else:
        ax.plot(px, py, marker=marker, ms=3.8, mfc="white", mec=col, mew=1.0, zorder=4, ls="none")


def margin_band(ax, vertical=True):
    if vertical:
        ax.axvspan(-MARGIN, MARGIN, color=STRIP, lw=0, zorder=0)
        ax.axvline(0, color=LINE, lw=0.6, zorder=1)
    else:
        ax.axhspan(-MARGIN, MARGIN, color=STRIP, lw=0, zorder=0)
        ax.axhline(0, color=LINE, lw=0.6, zorder=1)


def fig8(T, sets):
    C = Cells(T)
    f20 = "F20" in sets
    fig = plt.figure(figsize=(WIDTH, 226 * MM))
    gtop = GridSpec(1, 2, figure=fig, left=0.305, right=0.895, top=0.925, bottom=0.425, wspace=0.42)
    gbot = GridSpec(1, 4, figure=fig, left=0.07, right=0.985, top=0.335, bottom=0.115, wspace=0.48)
    axA, axB = fig.add_subplot(gtop[0]), fig.add_subplot(gtop[1])
    # rows, top to bottom
    entries, y = [], 0.0
    for head, rows in FOREST:
        entries.append(("head", head, y))
        y += 1.0
        for rid, lab in rows:
            entries.append(("row", (rid, lab), y))
            y += 1.0
        y += 0.35
    ymax = y - 0.35
    decl = {q: C.get("decl_test1_d45", "D40", q) for q in ("D_clock", "D_M")}
    drawn = {"D20": 0, "F20": 0}
    differ = []
    for ax, q, col, title in ((axA, "D_clock", C_CLOCK, "Age-locked arm (clock45): $D_{clock}$"),
                              (axB, "D_M", C_DOSE, "Matched-plasticity arm (dose45): $D_{M}$")):
        margin_band(ax)
        if decl[q]:
            ax.axvline(decl[q]["point"], color=col, lw=0.6, alpha=0.55, zorder=1)
            ax.text(decl[q]["point"] - 0.008, -1.15, "declared result,\n40 networks", ha="right", va="center",
                    color=INK2, fontsize=FS - 1, linespacing=1.0)
        tr = blended_transform_factory(ax.transAxes, ax.transData)
        for kind, what, yy in entries:
            if kind == "head":
                if ax is axA:
                    ax.text(-0.035, yy, what, transform=tr, ha="right", va="center", fontweight="bold")
                continue
            rid, lab = what
            c20 = C.get(rid, "D20", q)
            tr20 = C.get(rid, "D20", "typ_ratio")
            if ax is axA:
                degr = [(tr20 or {}).get("degraded_reference")]
                if f20:
                    degr.append((C.get(rid, "F20", "typ_ratio") or {}).get("degraded_reference"))
                dag = " †" if any(degr) else ""
                ax.text(-0.035, yy, lab + dag, transform=tr, ha="right", va="center", color=INK)
            calls = []
            if c20:
                grey = str(c20.get("call") or "").startswith("clamp invalid")
                draw_point(ax, None, yy, c20, NOT_USED if grey else col)
                drawn["D20"] += 1
                calls.append(short_call(c20))
            if f20:
                cf = C.get(rid, "F20", q)
                if cf:
                    grey = str(cf.get("call") or "").startswith("clamp invalid")
                    draw_point(ax, None, yy + 0.32, cf, NOT_USED if grey else col, f20=True)
                    drawn["F20"] += 1
                    calls.append(short_call(cf))
                else:
                    calls.append("-")
            txt = " / ".join(calls)
            if f20:  # F20 governs: print its call, with an asterisk where the call on D20 differs
                star = len(calls) == 2 and calls[-1] != "-" and calls[0] != calls[-1]
                txt = calls[-1] + ("*" if star else "")
                if star:
                    differ.append({"row": rid, "quantity": q, "D20": calls[0], "F20": calls[-1]})
            ax.text(1.02, yy, txt, transform=tr, ha="left", va="center", color=INK2,
                    fontsize=FS - 1)
        ax.text(1.02, -1.15, "call, F20\n* D20 differs" if f20 else "call, D20", transform=tr, ha="left",
                va="center", color=INK2, fontsize=FS - 1, linespacing=1.0)
        ax.set_ylim(ymax + 0.2, -1.9)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlim(-0.12, 0.42)
        ax.set_xticks([-0.08, 0, 0.08, 0.2, 0.3, 0.4])
        ax.set_xticklabels(["−0.08", "0", "0.08", "0.2", "0.3", "0.4"])
        ax.set_xlabel("Loss of adult sharpness against the typical network")
        ax.set_title(title, loc="left")
    letter(axA, "a", x=-1.02, y=1.0)
    letter(axB, "b", x=-0.06, y=1.0)
    # bottom row
    ax_c, ax_d, ax_e, ax_f = (fig.add_subplot(gbot[i]) for i in range(4))
    series = (("D_clock", C_CLOCK, "-"), ("D_M", C_DOSE, (0, (3, 1.5))))

    def line_series(ax, xs, rids, q, col, ls, set_name, dx=0.0):
        pts = []
        for x, rid in zip(xs, rids):
            c = C.get(rid, set_name, q)
            if c:
                draw_point(ax, x + dx, None, c, col, f20=(set_name == "F20"), horizontal=False)
                pts.append((x + dx, c["point"]))
        if len(pts) > 1:
            ax.plot(*zip(*pts), color=col, lw=0.8, ls=ls, alpha=0.8 if set_name == "F20" else 0.55, zorder=2)
        return pts

    # (c) adult plasticity
    margin_band(ax_c, vertical=False)
    xs = np.arange(len(ETA), dtype=float)
    for q, col, ls in series:
        line_series(ax_c, xs, [r for r, _ in ETA], q, col, ls, "D20")
        if f20:
            line_series(ax_c, xs, [r for r, _ in ETA], q, col, ls, "F20", dx=0.18)
    ax_c.set_xticks(xs)
    ax_c.set_xticklabels([e for _, e in ETA], rotation=45, ha="right")
    ax_c.set_xlabel("Adult plasticity gain (120 epochs)")
    ax_c.set_ylabel("Loss against typical")
    ax_c.set_title("Adult plasticity", loc="left")
    letter(ax_c, "c", x=-0.30)
    # (d) NKCC1 level
    margin_band(ax_d, vertical=False)
    xs_nk = [v for _, v in NK]
    for q, col, ls in series:
        line_series(ax_d, xs_nk, [r for r, _ in NK], q, col, ls, "D20")
        c = C.get(NK_RISING[0], "D20", q)
        if c:
            draw_point(ax_d, NK_RISING[1], None, c, col, horizontal=False)
        if f20:
            line_series(ax_d, xs_nk, [r for r, _ in NK], q, col, ls, "F20", dx=0.008)
            cf = C.get(NK_RISING[0], "F20", q)
            if cf:
                draw_point(ax_d, NK_RISING[1] + 0.008, None, cf, col, f20=True, horizontal=False)
    ax_d.axvline(0.5, color=LINE, lw=0.6)
    ax_d.set_xticks([0.1, 0.2, 0.3, 0.4, NK_RISING[1]])
    ax_d.set_xticklabels(["0.1", "0.2", "0.3", "0.4", "rising"])
    ax_d.set_xlim(0.0, 0.58)
    ax_d.set_xlabel("NKCC1 level, held flat")
    ax_d.set_title("NKCC1 level", loc="left")
    letter(ax_d, "d", x=-0.22)
    # (e) transcript fits
    margin_band(ax_e, vertical=False)
    for q, col, ls in series:
        for rid in FITS8:
            mid = C.get(rid, "D20", "key_kcc2_midpoint_pcw")
            c = C.get(rid, "D20", q)
            if mid and c:
                draw_point(ax_e, mid["value"], None, c, col, horizontal=False)
                if q == "D_clock" and rid in FIT_LABEL:
                    above = rid == "fit_all_ages"
                    ax_e.annotate(FIT_LABEL[rid], (mid["value"], c["hi"] if above else c["point"]),
                                  xytext=(0, 3) if above else (5, 0), textcoords="offset points",
                                  ha="center" if above else "left", va="bottom" if above else "center",
                                  fontsize=FS - 1, color=INK2)
                if f20:
                    cf = C.get(rid, "F20", q)
                    if cf:
                        draw_point(ax_e, mid["value"] * 1.03, None, cf, col, f20=True, horizontal=False)
        cd = C.get("decl_test1_d45", "D20", q)
        base_mid = (T.get("figure_inputs") or {}).get("baseline_kcc2_midpoint_pcw")
        if cd and base_mid:
            draw_point(ax_e, base_mid, None, cd, col, horizontal=False)
            if q == "D_clock":
                ax_e.axvline(base_mid, color=LINE, lw=0.6, zorder=1)
                ax_e.text(base_mid * 1.03, 0.41, "declared fit", ha="left", va="top", fontsize=FS - 1, color=INK2)
    ax_e.set_xscale("log")
    ax_e.set_xlim(14, 100)
    ax_e.set_xticks([15, 20, 30, 50, 100])
    ax_e.set_xticklabels(["15", "20", "30", "50", "100"])
    ax_e.minorticks_off()
    ax_e.set_xlabel("Typical KCC2 half-rise (pcw), per fit")
    ax_e.set_title("Transcript fit", loc="left")
    letter(ax_e, "e", x=-0.22)
    # (f) the splice at 46 pcw, as coded and settled
    margin_band(ax_f, vertical=False)
    keys = []
    for i, (r0, r1, lab, mk) in enumerate(SPLICE):
        pts = []
        dx = 0.09 * (i - 1.5)
        for x, (rid, q) in enumerate(((r0, "D_split_post_only_dose"), (r1, "D_split_post_only_dose_at_typ_settled"))):
            c = C.get(rid, "D20", q)
            if c:
                draw_point(ax_f, x + dx, None, c, C_DOSE, horizontal=False, marker=mk)
                pts.append((x + dx, c["point"]))
            if f20:
                cf = C.get(rid, "F20", q)
                if cf:
                    draw_point(ax_f, x + dx + 0.04, None, cf, C_DOSE, f20=True, horizontal=False, marker=mk)
        if len(pts) == 2:
            ax_f.plot(*zip(*pts), color=C_DOSE, lw=0.7, alpha=0.6, zorder=2)
        keys.append(Line2D([], [], color=C_DOSE, lw=0.7, marker=mk, ms=3.8, mfc="white", mec=C_DOSE, label=lab))
    ax_f.legend(handles=keys, loc="upper right", fontsize=FS - 1, handlelength=1.4, borderaxespad=0.1)
    ax_f.set_xticks([0, 1])
    ax_f.set_xticklabels(["as coded", "settled"])
    ax_f.set_xlim(-0.4, 1.4)
    ax_f.set_xlabel("Splice at 46 pcw")
    ax_f.set_title("Postnatal-only delay", loc="left")
    letter(ax_f, "f", x=-0.22)
    for ax in (ax_c, ax_d, ax_e, ax_f):
        ax.set_ylim(-0.12, 0.42)
        ax.set_yticks([-0.08, 0, 0.08, 0.2, 0.3, 0.4])
        ax.set_yticklabels(["−0.08", "0", "0.08", "0.2", "0.3", "0.4"])
    for ax in (ax_d, ax_e, ax_f):
        ax.set_yticklabels([])
    # legend for the bottom row and the set key
    hs = [Line2D([], [], color=C_CLOCK, lw=1.0, marker="o", ms=3.8, mfc="white", mec=C_CLOCK,
                 label="$D_{clock}$, age-locked arm"),
          Line2D([], [], color=C_DOSE, lw=1.0, ls=(0, (3, 1.5)), marker="o", ms=3.8, mfc="white", mec=C_DOSE,
                 label="$D_{M}$, matched-plasticity arm")]
    hs.append(Line2D([], [], color=INK2, lw=0, marker="o", ms=3.8, mfc="white", mec=INK2,
                     label="open: first 20 declared networks (D20)"))
    if f20:
        hs.append(Line2D([], [], color=INK2, lw=0, marker="o", ms=3.8, mfc=INK2, mec="white",
                         label="filled: 20 new networks (F20), which govern"))
    fig.legend(handles=hs, loc="lower center", ncol=len(hs), bbox_to_anchor=(0.5, 0.012), handletextpad=0.5,
               columnspacing=0.9 if f20 else 1.6)
    note = ("Open: first 20 declared networks (D20), read after their results were known. Filled: 20 new "
            "networks drawn after the plan was fixed (F20)." if f20 else
            "Open symbols: the first 20 of the 40 declared networks (D20), read after their declared results were "
            "known. The 20 new networks (F20) are not yet run.")
    fig.text(0.5, 0.985, note, ha="center", va="top", color=INK2)
    fig.text(0.5, 0.962, "Shaded: the declared ±0.08 margin. † Degraded reference" + (" (D20 or F20)" if f20 else "")
             + ": upper 95% bound of the ratio of typical to declared typical sharpness below 0.92.", ha="center",
             va="top", color=INK2)
    info = {"sets": list(sets), "f20_drawn": f20, "n_points_drawn": drawn, "cells": C.used, "calls_differ": differ,
            "forest_rows": [rid for _, rows in FOREST for rid, _ in rows],
            "n_forest_rows": sum(len(rows) for _, rows in FOREST)}
    ns = sorted({u["n"] for u in C.used if u.get("set") == "D20" and isinstance(u.get("n"), int)})
    info["n_per_point_D20"] = {"min": ns[0] if ns else None, "max": ns[-1] if ns else None}
    if f20:
        nf = sorted({u["n"] for u in C.used if u.get("set") == "F20" and isinstance(u.get("n"), int)})
        info["n_per_point_F20"] = {"min": nf[0] if nf else None, "max": nf[-1] if nf else None}
    return fig, info


# ----------------------------------------------------------------------------------------------------------------- #
# Supplementary Fig. S5: the transcript data with their fits
# ----------------------------------------------------------------------------------------------------------------- #
class Grounding(BrainSpanGrounding):
    """gabaswitch.brainspan.BrainSpanGrounding unchanged, except that it never reads the archetype proxy outside the
    project and records whether its canonical fallback ran."""
    flag_canonical = False

    def _try_load(self):
        return None

    def _set_canonical(self):
        self.flag_canonical = True
        BrainSpanGrounding._set_canonical(self)


def transcripts():
    import pandas as pd
    df = pd.read_csv(GENES_CSV)
    with zipfile.ZipFile(GENES_ZIP) as z:
        meta = pd.read_csv(io.BytesIO(z.read("columns_metadata.csv")))
    labels_ok = len(df) == len(meta) and bool((df["age_label"].astype(str).str.strip().values ==
                                               meta["age"].astype(str).str.strip().values).all())
    if not labels_ok:
        stop("the gene table and columns_metadata.csv do not agree row by row")
    fits = json.load(open(FITS))
    window = float(BrainSpanGrounding.genes_dev_max_pcw)
    g = Grounding(genes_path=GENES_CSV)
    base = fits["fits"]["baseline"]["params"]
    got = {"kcc2_midpoint_pcw": g.kcc2_midpoint_pcw, "kcc2_slope": g.kcc2_slope,
           "nkcc1_midpoint_pcw": g.nkcc1_midpoint_pcw, "nkcc1_slope": g.nkcc1_slope}
    if g.flag_canonical or any(got[k] != base[k] for k in got):
        stop(f"the rebuilt fit {got} differs from results/exp75_transcript_fits.json fits.baseline.params {base}")
    pcw = df["pcw"].to_numpy(float)
    win = pcw <= window
    donors = meta["donor_id"].to_numpy()
    boot = fits["donor_bootstrap"]
    ok = [r["params"] for r in boot["per_resample"] if not r.get("failed")]
    if len(ok) != boot["n_ok"]:
        stop("the count of usable bootstrap resamples differs from donor_bootstrap.n_ok")
    grid = np.geomspace(8.0, window, 400)
    curves = np.array([_logistic_rise(np.log2(grid), np.log2(p["kcc2_midpoint_pcw"]), p["kcc2_slope"]) for p in ok])
    band = np.percentile(curves, [2.5, 97.5], axis=0)
    d = {"df": df, "pcw": pcw, "win": win, "g": g, "fits": fits, "grid": grid, "band": band, "window": window,
         "kcc2_log": np.log2(df["SLC12A5_KCC2_rpkm"].to_numpy(float) + 1.0),
         "nkcc1_log": np.log2(df["SLC12A2_NKCC1_rpkm"].to_numpy(float) + 1.0)}
    info = {"n_samples_total": int(len(df)), "n_samples_window": int(win.sum()),
            "n_samples_after_window": int((~win).sum()), "n_donors_total": int(len(set(donors))),
            "n_donors_window": int(len(set(donors[win]))), "window_pcw": window,
            "n_ages_window": int(len(g.ages)), "smooth_window": int(g.smooth_window),
            "age_labels_agree_all_rows": labels_ok,
            "fit_reproduces_exp75fits_baseline": True,
            "baseline_params": got,
            "n_boot_resamples_used": len(ok), "n_boot_resamples_total": int(boot["B"]),
            "n_donors_bootstrap": int(boot["n_donors"]),
            "band_rule": "pointwise 2.5th and 97.5th percentiles of the fitted KCC2 curve over the bootstrap resamples "
                         "that did not fail (results/exp75_transcript_fits.json donor_bootstrap.per_resample), on 400 "
                         "log-spaced ages from 8 to 300 pcw",
            "fit_input_rule": "z-scored log2(RPKM + 1) per gene over samples at or below the window, mean per age, "
                              "moving average over 5 ages, rescaled to 0-1 (gabaswitch/brainspan.py, unchanged)"}
    if info["n_donors_window"] != info["n_donors_bootstrap"]:
        stop("the donors in the window differ from the bootstrap's donor count")
    return d, info


def figS5(d):
    fits = d["fits"]
    g = d["g"]
    fig = plt.figure(figsize=(WIDTH, 178 * MM))
    gs = GridSpec(3, 2, figure=fig, left=0.075, right=0.985, top=0.965, bottom=0.07, hspace=0.55, wspace=0.22,
                  height_ratios=[1, 1, 1.05])
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_c, ax_d = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    ge = GridSpec(1, 1, figure=fig, left=0.38, right=0.80, top=0.30, bottom=0.07)
    ax_e = fig.add_subplot(ge[0])
    pcw, win = d["pcw"], d["win"]
    for ax, y, gene, lt in ((ax_a, d["kcc2_log"], "KCC2 (SLC12A5)", "a"), (ax_b, d["nkcc1_log"], "NKCC1 (SLC12A2)", "b")):
        ax.scatter(pcw[~win], y[~win], s=4, color=LINE, lw=0, zorder=2)
        ax.scatter(pcw[win], y[win], s=4, color=INK2, lw=0, zorder=3)
        ages = np.unique(pcw)
        means = np.array([y[pcw == a].mean() for a in ages])
        ax.plot(ages, means, color=INK, lw=0.8, zorder=4)
        ax.axvline(d["window"], color=INK2, lw=0.6, zorder=1)
        ax.axvline(40.0, color=LINE, lw=0.6, zorder=1)
        top = ax.get_ylim()[1]
        ax.text(d["window"] * 1.06, top, "fit window ends", ha="left", va="top", color=INK2, fontsize=FS - 1)
        ax.text(40.0 * 1.06, top, "birth", ha="left", va="top", color=INK2, fontsize=FS - 1)
        ax.set_xscale("log")
        ax.set_xticks([10, 20, 40, 100, 300, 1000, 2000])
        ax.set_xticklabels(["10", "20", "40", "100", "300", "1000", "2000"])
        ax.minorticks_off()
        ax.set_xlabel("Age (pcw)")
        ax.set_ylabel("log$_2$(RPKM + 1)")
        ax.set_title(f"{gene}, every BrainSpan sample", loc="left")
        letter(ax, lt, x=-0.09)
    # (c) KCC2 fit input, declared fit and donor-bootstrap band
    ages = g.ages
    late_n = minmax(g.late_archetype, 0.0, 1.0)
    early_n = minmax(g.early_archetype, 0.0, 1.0)
    grid = d["grid"]
    ax_c.fill_between(grid, d["band"][0], d["band"][1], color=C_CLOCK, alpha=0.16, lw=0, zorder=1)
    ax_c.plot(grid, _logistic_rise(np.log2(grid), np.log2(g.kcc2_midpoint_pcw), g.kcc2_slope), color=C_CLOCK, lw=1.2,
              zorder=3)
    ax_c.plot(ages, late_n, ls="none", marker="o", ms=3.4, mfc="white", mec=INK, mew=0.8, zorder=4)
    ax_c.axvline(g.kcc2_midpoint_pcw, color=C_CLOCK, lw=0.6, zorder=2)
    # (d) NKCC1 fit input and declared fit
    ax_d.plot(grid, _logistic_fall(np.log2(grid), np.log2(g.nkcc1_midpoint_pcw), g.nkcc1_slope), color=C_CLOCK,
              lw=1.2, zorder=3)
    ax_d.plot(ages, early_n, ls="none", marker="o", ms=3.4, mfc="white", mec=INK, mew=0.8, zorder=4)
    for ax, lt, title in ((ax_c, "c", "KCC2: fit input and declared fit"), (ax_d, "d", "NKCC1: fit input and fit")):
        ax.set_xscale("log")
        ax.set_xlim(7.5, 320)
        ax.set_xticks([10, 20, 40, 100, 300])
        ax.set_xticklabels(["10", "20", "40", "100", "300"])
        ax.minorticks_off()
        ax.set_ylim(-0.05, 1.08)
        ax.set_xlabel("Age (pcw)")
        ax.set_ylabel("Rescaled expression (0 to 1)")
        ax.set_title(title, loc="left")
        letter(ax, lt, x=-0.09)
    # (e) the KCC2 half-rise of every fit, with the donor-bootstrap interval and the single-nucleus values
    iv = fits["donor_bootstrap"]["interval_ok"]["kcc2_midpoint_pcw"]
    rows = [("Declared fit (to 300 pcw, 5-age smoothing)", fits["fits"]["baseline"]["params"]["kcc2_midpoint_pcw"], "o"),
            ("Smoothing over 1 age", fits["fits"]["smooth1"]["params"]["kcc2_midpoint_pcw"], "o"),
            ("Smoothing over 3 ages", fits["fits"]["smooth3"]["params"]["kcc2_midpoint_pcw"], "o"),
            ("Smoothing over 7 ages", fits["fits"]["smooth7"]["params"]["kcc2_midpoint_pcw"], "o"),
            ("Window to 60 pcw", fits["fits"]["cut60"]["params"]["kcc2_midpoint_pcw"], "o"),
            ("Window to 100 pcw", fits["fits"]["cut100"]["params"]["kcc2_midpoint_pcw"], "o"),
            ("Window to 150 pcw", fits["fits"]["cut150"]["params"]["kcc2_midpoint_pcw"], "o"),
            ("Window to 1000 pcw", fits["fits"]["cut1000"]["params"]["kcc2_midpoint_pcw"], "o"),
            ("All ages (no window)", fits["fits"]["all_ages"]["params"]["kcc2_midpoint_pcw"], "o"),
            ("Neocortex only", fits["fits"]["neocortex"]["params"]["kcc2_midpoint_pcw"], "o"),
            ("Without donor 12979", fits["fits"]["no12979"]["params"]["kcc2_midpoint_pcw"], "o"),
            ("Birth at 38 pcw", fits["fits"]["birth38"]["params"]["kcc2_midpoint_pcw"], "o"),
            ("Linear age (not simulated)", fits["fits"]["linear"]["fit"]["kcc2"]["midpoint_pcw"], "x")]
    chl, chl2 = json.load(open(CHL)), json.load(open(CHL2))
    rows += [("Single-nucleus, declared A4 input", chl["SLC12A5"]["midpoint_pcw"], "D"),
             ("Single-nucleus, corrected", chl2["SLC12A5"]["midpoint_pcw"], "D")]
    ax_e.axvspan(iv["lo"], iv["hi"], color=C_CLOCK, alpha=0.16, lw=0, zorder=0)
    for i, (lab, v, mk) in enumerate(rows):
        if mk == "x":
            ax_e.plot(v, i, marker="x", ms=3.6, color=INK2, mew=0.9, ls="none", zorder=3)
        elif mk == "D":
            ax_e.plot(v, i, marker="D", ms=3.0, mfc="white", mec=INK, mew=0.8, ls="none", zorder=3)
        else:
            ax_e.plot(v, i, marker="o", ms=3.4, mfc=C_CLOCK if i == 0 else "white", mec=C_CLOCK, mew=0.9,
                      ls="none", zorder=3)
    ci = chl2["SLC12A5"].get("ci95_pcw")
    if ci:
        ax_e.plot(ci, [len(rows) - 1] * 2, color=INK, lw=0.8, zorder=2)
    ax_e.set_yticks(range(len(rows)))
    ax_e.set_yticklabels([r[0] for r in rows])
    ax_e.set_ylim(len(rows) - 0.4, -0.6)
    ax_e.set_xscale("log")
    ax_e.set_xlim(12, 110)
    ax_e.set_xticks([15, 20, 30, 50, 100])
    ax_e.set_xticklabels(["15", "20", "30", "50", "100"])
    ax_e.minorticks_off()
    ax_e.tick_params(axis="y", length=0)
    ax_e.spines["left"].set_visible(False)
    ax_e.set_xlabel("KCC2 half-rise (pcw)")
    ax_e.set_title("KCC2 half-rise by fit", loc="left")
    letter(ax_e, "e", x=-0.85)
    info = {"midpoints_shown": {r[0]: r[1] for r in rows}, "bootstrap_interval": [iv["lo"], iv["hi"]],
            "single_nucleus_corrected_ci95_pcw": ci}
    return fig, info


# ----------------------------------------------------------------------------------------------------------------- #
# output
# ----------------------------------------------------------------------------------------------------------------- #
def save(fig, name, out, title, replace):
    paths = []
    for ext in ("pdf", "png"):
        p = os.path.join(out, f"{name}.{ext}")
        if os.path.exists(p) and not replace:
            stop(f"{p} exists; pass --replace to overwrite a figure")
        kw = {"metadata": {"Title": title, "Creator": None, "Producer": None, "CreationDate": None}} if ext == "pdf" \
            else {"dpi": 300, "metadata": {"Title": title, "Software": None}}
        fig.savefig(p, **kw)
        paths.append(p)
    plt.close(fig)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", default=TABLES_DEFAULT, help="tables file of experiments/exp75_tables.py")
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--only", default=None, help="comma-separated: 8, S5")
    ap.add_argument("--replace", action="store_true", help="overwrite existing figure files")
    ap.add_argument("--role", default="make_figures", help="the step that runs the script, for its results record")
    a = ap.parse_args(argv)
    wanted = [w.strip().upper() for w in a.only.split(",")] if a.only else ["8", "S5"]
    T = json.load(open(a.tables))
    sets = T.get("sets") or ["D20"]
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    inputs = {os.path.relpath(p, ROOT): sha256_file(p) for p in (a.tables, GENES_CSV, GENES_ZIP, FITS, CHL, CHL2)}
    made, record = {}, {"experiment": "exp75_figures_srep_v2", "role": a.role,
                        "script": "tools/make_figures_srep_v2.py", "script_sha256": sha256_file(os.path.abspath(__file__)),
                        "git_head": git_head(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "inputs_sha256": inputs, "sets": list(sets)}
    d, tinfo = transcripts()
    T["figure_inputs"] = {"baseline_kcc2_midpoint_pcw": tinfo["baseline_params"]["kcc2_midpoint_pcw"]}
    if "8" in wanted:
        fig, info = fig8(T, sets)
        for p in save(fig, "Fig8", out, "Figure 8", a.replace):
            made[os.path.basename(p)] = sha256_file(p)
        record["fig8"] = info
        print("drew Fig8")
    if "S5" in wanted:
        fig, info = figS5(d)
        for p in save(fig, "FigS5", out, "Supplementary Figure S5", a.replace):
            made[os.path.basename(p)] = sha256_file(p)
        record["figS5"] = dict(tinfo, **info)
        print("drew FigS5")
    record["outputs_sha256"] = made
    name = "exp75_figures_srep_v2.json" if "F20" not in sets else "exp75_figures_srep_v2_D20_F20.json"
    target = write_new(os.path.join(RES, name), json.dumps(record, indent=1, sort_keys=True, default=float).encode())
    man_path = os.path.join(out, "FIGURES_MANIFEST.json")
    man = json.load(open(man_path)) if os.path.exists(man_path) else {}
    man.update({"what": "figures of the updated paper (tools/make_figures_srep_v2.py)", "git_head": record["git_head"],
                "code_sha256": {"tools/make_figures_srep_v2.py": record["script_sha256"]},
                "figure_record": os.path.relpath(target, ROOT)})
    man.setdefault("inputs_sha256", {}).update(inputs)
    man.setdefault("outputs_sha256", {}).update(made)
    with open(man_path, "w") as fh:
        json.dump(man, fh, indent=1, sort_keys=True)
    print(f"wrote {len(made)} figure files to {os.path.relpath(out, ROOT)} and {os.path.relpath(target, ROOT)}")


if __name__ == "__main__":
    main()
