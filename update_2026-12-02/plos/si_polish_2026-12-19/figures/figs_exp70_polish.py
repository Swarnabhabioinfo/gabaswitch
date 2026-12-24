# Supporting-figure drawing copy, made by update_2026-12-02/plos/si_polish_2026-12-19/figures/
# make_polish_copies.py from update_2026-12-02/plos/inspection_2026-12-10/figs_exp70_inspection.py
# (SHA-256 c65d73f3fc5206510b9cd0feaa404e309b29ff2ac429194254dc2a0b84cc9967, unchanged).
# Only printed labels and the new function figS5_polish differ (S1, S2, S3, S5 and S6 Fig). The unified diff is kept beside this file. The docstring below is the source's.
"""Figures of experiment 70 for the PLOS Computational Biology package, redrawn in the inspection round of
10 December 2026: Fig 1 to Fig 6, S1 to S4 Fig, S6 Fig and S7 Fig.


This file is an edited copy of tools/make_figures_exp70.py (which is not changed and not run). Only layout, text and
style lines differ; the unified diff is kept beside this file (diff_figs_exp70_inspection.diff). Every plotted value
is read from the same results keys by the same lines of code as before; compare_figure_values.py in this folder draws
each figure with the old and with the new code and compares the data of every drawn object.

What changed (update_2026-12-02/plos/inspection_2026-12-10/FIX_PLAN.md, section 5):
  - one typeface, Liberation Sans (metric-compatible with Arial, which this machine does not have), at 8 pt everywhere,
    subscripts and superscripts included (mathtext shrink factor set to 1);
  - true subscripts in place of underscores; one spelling for each arm;
  - no caption sentence, title or verdict line inside a figure;
  - axes placed in millimetres, with row gaps of about 4 mm and no blank quarter;
  - the lag rule has a dash pattern of its own in every line plot;
  - Fig 4 has panels a to e only; its old panel f (the Bono and Clopath ceiling) is drawn by figS7 as its own figure.
Function names keep the numbers of the earlier script, so that the diff stays readable: fig5 draws S6 Fig, fig6 draws
Fig 5 and fig7 draws Fig 6 of the PLOS numbering (make_figures_inspection.py holds the mapping and writes the files).

Checks before drawing are those of the earlier script, unchanged (beacon value, seed list, hashes of the reading
files, recomputed per-seed values against the reading). This file writes nothing by itself: it has no main().
"""
from __future__ import annotations
import argparse, hashlib, json, multiprocessing as mp, os, subprocess, sys, textwrap, warnings
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis"), os.path.join(ROOT, "experiments")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")          # fixed dates inside the PDF files
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib._mathtext as _MT
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.ticker import MultipleLocator, NullLocator
from matplotlib.transforms import ScaledTranslation

RESULTS = os.path.join(ROOT, "results")
BANK = os.path.join(ROOT, "results", "exp45_multiseed_bank.json")        # archived; always read from the repository
PRE_RUN = ("1", "S4")
ORDER = ("1", "2", "3", "4", "5", "6", "7", "S1", "S2", "S3", "S4", "S7")
MM = 1 / 25.4
WIDTH = 187 * MM                                    # PLOS: at most 19.05 cm with the 2-pt border
FS = 8                                              # PLOS: 8 to 12 pt
FONT = "Liberation Sans"
INK, INK2, MUTED, LINE = "#0b0b0b", "#52514e", "#8a8984", "#b8b7b2"
FILL = {"C": "#f5f4f1", "B": "#ebeae6", "A": "#dfded9"}                 # the F bands, neutral steps
STRIP = "#ebeae6"
NOT_USED = "#c4c3be"
COL = {"typ": "#52514e", "clock": "#2a78d6", "lag": "#eb6834", "mix": "#1baf7a", "dose": "#eda100", "other": "#0b0b0b"}
SPLIT = "#8e44ad"                                   # the split arm of S1 Fig f (was black, close to "typical")
RULE_WORD = {"clock": "clock (age-locked)", "lag": "lag (onset-locked)", "mix": "mix (half and half)",
             "dose": "dose (typical gain, delayed chloride)"}
ARM_LS = {"lag": (0, (7, 1.6)), "mix": (0, (4, 1.2, 1, 1.2)), "dose": (0, (3, 1.5))}   # line style of each rule, so
ARM_MK = {"clock": "o", "lag": "s", "mix": "^", "dose": "D", "typ": "o", "other": "o"}   # no rule is told by colour
STAMP = "SYNTHETIC TEST DATA - NOT A RESULT"                                              # alone; markers too
TOL = 1e-9


class _SameSizeScripts(_MT.FontConstantsBase):
    """Subscripts and superscripts are set at the size of the body (8 pt), so they move further than the default."""
    sub1 = 0.70
    sub2 = 0.70
    sup1 = 0.85


_MT.SHRINK_FACTOR = 1.0                              # subscripts at the body size: nothing below 8 pt
for _n in ("Liberation Sans",):
    _MT._font_constant_mapping[_n] = _SameSizeScripts

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [FONT],
    "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "legend.fontsize": FS, "legend.title_fontsize": FS, "figure.titlesize": FS, "axes.titlepad": 3, "axes.labelpad": 2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "xtick.minor.width": 0.4, "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK, "lines.linewidth": 1.0, "legend.frameon": False,
    "legend.handlelength": 1.4, "legend.borderaxespad": 0.2, "legend.labelspacing": 0.25,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.facecolor": "white", "axes.facecolor": "white",
    "mathtext.default": "regular", "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.sf": FONT,
    "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold", "mathtext.cal": FONT, "mathtext.tt": FONT,
    "mathtext.fallback": None})


def new_fig(height_mm):
    return plt.figure(figsize=(WIDTH, height_mm * MM))


def axmm(fig, x, y, w, h, **kw):
    """Axes placed in millimetres: x from the left edge and y from the top edge of the figure, w wide and h high."""
    W, H = fig.get_size_inches() / MM
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H], **kw)


# ----------------------------------------------------------------------------------------------------------------- #
# small helpers
# ----------------------------------------------------------------------------------------------------------------- #
class Stop(SystemExit):
    pass


def stop(msg):
    raise Stop("make_figures_exp70: " + msg)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def get(d, path, default=None):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def ivl(q, ninety=False):
    if not isinstance(q, dict):
        return None, None, None
    return q.get("point"), q.get("lo90" if ninety else "lo"), q.get("hi90" if ninety else "hi")


def close(a, b):
    return a is not None and b is not None and abs(a - b) <= TOL * max(1.0, abs(b))


def tint(c, f):
    r = np.array(to_rgb(c))
    return tuple(1 - f * (1 - r))


def rule_of(arm):
    for p, r in (("clockDM", "clock"), ("lagLR", "lag"), ("lagKM", "lag"), ("mixw", "mix"), ("clock", "clock"),
                 ("lag", "lag"), ("mix", "mix"), ("dose", "dose")):
        if arm.split("_")[-1].startswith(p) or arm.startswith(p):
            return r
    return "typ" if "typ" in arm else "other"


def color_of(arm):
    return COL[rule_of(arm)]


def arm_ls(arm):
    return ARM_LS.get(rule_of(arm), "-")


def letter(ax, s, dx=0.0, left=0.0, up=0.0):
    """Panel letter at the top left; left and up move it by that many points, clear of a title or tick label."""
    tr = ax.transAxes
    if left or up:
        tr = ax.transAxes + ScaledTranslation(-left / 72, up / 72, ax.figure.dpi_scale_trans)
    ax.text(-0.02 + dx, 1.0, s, transform=tr, fontweight="bold", ha="right", va="bottom")


def note(ax, s, y=0.5, color=MUTED):
    ax.text(0.5, y, s, transform=ax.transAxes, ha="center", va="center", color=color, wrap=True)


def rot(ax, deg=35):
    plt.setp(ax.get_xticklabels(), rotation=deg, ha="right", rotation_mode="anchor")


def logx(ax, ticks=(10, 20, 40, 100, 200, 500), lim=None):
    ax.set_xscale("log")
    ax.set_xticks(list(ticks), [str(t) for t in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    if lim:
        ax.set_xlim(*lim)


def draw_pi(ax, pos, q, color=INK, vertical=True, ninety=False, hollow=False, ms=3.6, missing=True):
    """Point with its 95% interval (thin) and, if ninety, its 90% interval (thick); 'not estimable' if no point."""
    p, lo, hi = ivl(q)
    if p is None:
        if missing:
            if vertical:
                ax.text(pos, 0.5, "not\nestimable", transform=ax.get_xaxis_transform(), ha="center", va="center",
                        color=MUTED)
            else:
                ax.text(0.5, pos, "not estimable", transform=ax.get_yaxis_transform(), ha="center", va="center",
                        color=MUTED)
        return False
    def seg(a, b, lw):
        if vertical:
            ax.plot([pos, pos], [a, b], color=color, lw=lw, solid_capstyle="butt", zorder=3)
        else:
            ax.plot([a, b], [pos, pos], color=color, lw=lw, solid_capstyle="butt", zorder=3)
    if lo is not None and hi is not None:
        seg(lo, hi, 0.9)
    if ninety:
        _, l9, h9 = ivl(q, True)
        if l9 is not None and h9 is not None:
            seg(l9, h9, 2.6)
    xy = (pos, p) if vertical else (p, pos)
    ax.plot(*xy, "o", ms=ms, color=color, mfc="white" if hollow else color, mec=color, mew=0.9, zorder=4)
    return True


def pi_column(ax, labels, qs, colors=None, greyed=(), hollow=(), ninety=(), sublabels=None):
    for i, q in enumerate(qs):
        c = NOT_USED if i in greyed else (colors[i] if colors else INK)
        draw_pi(ax, i, q, color=c, ninety=i in ninety, hollow=i in hollow)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    if sublabels:
        for i, s in enumerate(sublabels):
            if s:
                ax.text(i, 1.0, s, transform=ax.get_xaxis_transform(), ha="center", va="bottom", color=INK2)


def f_bands(ax, horizontal=False, labels=True):
    """Band C below 1/3, Band B from 1/3 to 2/3, Band A above 2/3 (shaded on the F axis)."""
    for lo, hi, b in ((-50, 1 / 3, "C"), (1 / 3, 2 / 3, "B"), (2 / 3, 50, "A")):
        (ax.axvspan if horizontal else ax.axhspan)(lo, hi, color=FILL[b], lw=0, zorder=0)
    for t in (1 / 3, 2 / 3):
        (ax.axvline if horizontal else ax.axhline)(t, color=LINE, lw=0.6, zorder=1)
    if labels:
        for y, b in ((1 / 6, "C"), (0.5, "B"), (5 / 6, "A")):
            if horizontal:                     # the letter only, as on the vertical axis: "Band B" is wider than band B
                ax.text(y, 1.0, b, transform=ax.get_xaxis_transform(), ha="center", va="bottom", color=INK2)
            else:
                ax.text(1.0, y, f" {b}", transform=ax.get_yaxis_transform(), ha="left", va="center", color=INK2)


def f_limits(ax, vals, horizontal=False):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    lo, hi = min([-0.1] + [x - 0.05 for x in v]), max([1.1] + [x + 0.05 for x in v])
    (ax.set_xlim if horizontal else ax.set_ylim)(lo, hi)


def margin_strip(ax, m=0.08, horizontal=False, label=True):
    (ax.axvspan if horizontal else ax.axhspan)(-m, m, color=STRIP, lw=0, zorder=0)
    (ax.axvline if horizontal else ax.axhline)(m, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    (ax.axvline if horizontal else ax.axhline)(0, color=LINE, lw=0.5, zorder=1)
    if label and not horizontal:
        ax.text(1.0, m, " 0.08", transform=ax.get_yaxis_transform(), ha="left", va="center", color=INK2)


def hline(ax, y, label=None, ls=(0, (3, 2)), color=INK2, where="out"):
    """Reference line; its label goes outside on the right ('out') or inside above the line ('left' or 'right')."""
    ax.axhline(y, color=color, lw=0.6, ls=ls, zorder=1)
    if label and where == "out":
        ax.text(1.0, y, " " + label, transform=ax.get_yaxis_transform(), ha="left", va="center", color=color)
    elif label:
        ax.annotate(label, (0.01 if where == "left" else 0.99, y), xycoords=ax.get_yaxis_transform(),
                    xytext=(0, 1.5), textcoords="offset points", ha="left" if where == "left" else "right",
                    va="bottom", color=color)


DEC = {"typ": "typical", "clock45": "age-locked", "lag45": "onset-locked", "mix45": "half-and-half",
       "dose45": "matched plasticity", "typ_rd1": "replicate 1", "typ_rd2": "replicate 2"}


_PLAIN_RULE = {"clock": "age-locked", "lag": "onset-locked", "mix": "half-and-half", "dose": "matched plasticity"}
POLISH_NAMES = {"typ": "typical", "typ_cl": "typical, clamped", "splitDT45": "delayed gain, typical chloride",
                "splitDT45_cl": "delayed gain, typical chloride, clamped", "clockDM45": "age-locked, dose-matched",
                "kcc2low": "lifelong KCC2 reduction", "H_typ": "typical"}
for _r, _w in _PLAIN_RULE.items():
    POLISH_NAMES[_r + "45"] = _w
    POLISH_NAMES[_r + "45_cl"] = _w + ", clamped"
    POLISH_NAMES[_r + "45_cap"] = _w + ", capped"
    POLISH_NAMES["H_" + _r] = _w
    for _d in (15, 20, 30, 60):
        POLISH_NAMES[f"{_r}{_d}"] = f"{_w}, {_d}-week delay"
    for _v in ("V1a", "V1b", "V2", "V3", "V4"):
        POLISH_NAMES[f"{_v}_{_r}45"] = _w
for _v in ("V1a", "V1b", "V2", "V3", "V4"):
    POLISH_NAMES[f"{_v}_typ"] = "typical"
for _w, _d in (("25", "20"), ("75", "20"), ("25", "45"), ("75", "45")):
    POLISH_NAMES[f"mixw{_w}d{_d}"] = f"w = 0.{_w}, {_d}-week delay"
for _a, _k in (("typ", "typical"), ("clock45", "age-locked")):
    POLISH_NAMES[_a + "_clK05"] = _k + ", half the settling bouts"
    POLISH_NAMES[_a + "_clK2"] = _k + ", twice the settling bouts"


def nice(a):
    """Plain name of a condition in keys and labels (plain labels): the main text's terms; the codes are listed in
    S3 Table. A condition without a plain name stops the drawing."""
    if a not in POLISH_NAMES:
        stop(f"no plain name for the condition {a}")
    return POLISH_NAMES[a]


def _nice_inspection(a):
    """Readable arm name for legends (the arm code stays in the SI tables)."""
    fixed = {"typ": "typical", "typ_cl": "typical, clamped", "typ_rd1": "typical re-dev. 1",
             "typ_rd2": "typical re-dev. 2", "clock45_rd1": "clock 45 re-dev. 1", "clock45_rd2": "clock 45 re-dev. 2",
             "kcc2low": "lifelong KCC2 reduction", "clockDM45": "clock 45, dose-matched", "splitDT45": "split 45",
             "splitDT45_cl": "split 45, clamped"}
    if a in fixed:
        return fixed[a]
    s, tag = a, ""
    for v in ("V1a_", "V1b_", "V2_", "V3_", "V4_", "H_"):
        if s.startswith(v):
            s, tag = s[len(v):], (f" ({v[:-1]})" if v != "H_" else " (A4 timing)")
    s = s.replace("_clK05", ", half clamp").replace("_clK2", ", double clamp").replace("_cl", ", clamped")
    s = s.replace("_cap", ", capped")
    if s.startswith("mixw"):
        s = f"mix w = 0.{s[4:6]}, {s[7:9]} weeks"
    for r in ("clock", "lagLR", "lagKM", "lag", "mix", "dose", "egaba", "gcond"):
        if s.startswith(r) and s[len(r):len(r) + 2].isdigit():
            s = f"{r} {s[len(r):]}"
            break
    if s.startswith("typ"):
        s = "typical" + s[3:]
    return s + tag


def strip(ax, x, vals, color, width=0.5, seed=0, ms=2.2, hollow=False, mean=True):
    v = np.array([np.nan if a is None else a for a in vals], float)
    ok = np.isfinite(v)
    j = np.random.default_rng([seed, 70]).uniform(-width / 2, width / 2, v.size)
    ax.plot(x + j[ok], v[ok], "o", ms=ms, color=color, mfc="white" if hollow else color, mec=color, mew=0.5,
            ls="none", zorder=3)
    if mean and ok.any():
        ax.plot([x - width * 0.6, x + width * 0.6], [v[ok].mean()] * 2, color=INK, lw=1.2, solid_capstyle="butt",
                zorder=4)
    return int((~ok).sum())


def band_traj(ax, x, m, sd, color, label=None, ls="-", lw=1.0, shade=True, floor=None, band=0.22):
    if shade:
        lo = m - sd if floor is None else np.maximum(m - sd, floor)
        ax.fill_between(x, lo, m + sd, color=tint(color, band), lw=0, zorder=1)
    ax.plot(x, m, color=color, lw=lw, ls=ls, label=label, zorder=2)


def adult_marks(ax, pcw, n=3):
    ax.plot(pcw[-n:], [1.0] * n, transform=ax.get_xaxis_transform(), marker="|", ms=3, color=INK2, ls="-", lw=0.6,
            clip_on=False)


# ----------------------------------------------------------------------------------------------------------------- #
# inputs and checks
# ----------------------------------------------------------------------------------------------------------------- #
def load(p):
    if not os.path.exists(p):
        stop(f"missing input {os.path.relpath(p, ROOT) if p.startswith(ROOT) else p}")
    with open(p) as fh:
        return json.load(fh)


def index(J):
    T = {}
    for r in J["records"]:
        T.setdefault(r["arm"], {})[r["seed"]] = r
    return T


def per_seed(T, arm, seeds, key="mean_selectivity"):
    out = []
    for s in seeds:
        r = T.get(arm, {}).get(s)
        out.append(None if r is None or "failed" in r or not isinstance(r.get("adult"), dict) else r["adult"].get(key))
    return out


def traj(T, arm, seeds, key):
    rows, pcw = [], None
    for s in seeds:
        r = T.get(arm, {}).get(s)
        if r is None or "failed" in r or key not in r.get("traj", {}):
            continue
        pcw = r["traj"]["pcw"]
        rows.append([np.nan if v is None else v for v in r["traj"][key]])
    if not rows:
        return None
    A = np.array(rows, float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(A, 0)
        sd = np.nanstd(A, 0, ddof=1) if len(rows) > 1 else np.zeros(A.shape[1])
    return np.array(pcw, float), m, np.nan_to_num(sd), len(rows)


class Ctx:
    pass


def load_inputs(a, wanted):
    c = Ctx()
    c.synthetic, c.res = a.synthetic, a.results
    c.inputs = {}
    def take(name, path):
        c.inputs[name] = sha256_file(path) if os.path.exists(path) else None
        return load(path)
    c.bank = take("exp45_multiseed_bank.json", BANK)
    if "S4" in wanted:
        c.pilot = take("exp70_clamp_pilot.json", os.path.join(a.results, "exp70_clamp_pilot.json"))
    if not set(wanted) - set(PRE_RUN):
        return c
    j = lambda n: os.path.join(a.results, n)
    c.R = take("exp70_reading.json", j("exp70_reading.json"))
    c.S = take("exp70s_secondary_reading.json", j("exp70s_secondary_reading.json"))
    c.R1 = take("exp70_declared_tests.json", j("exp70_declared_tests.json"))
    c.R4 = take("exp70x_additions.json", j("exp70x_additions.json"))
    c.Ff = take("exp70f_foreign_ceilings.json", j("exp70f_foreign_ceilings.json"))
    c.IC = take("exp70_input_ceiling.json", j("exp70_input_ceiling.json"))
    c.L = take("exp70_ledger_forecast.json", j("exp70_ledger_forecast.json"))
    run_files = {"exp70_declared_tests.json": c.R1, "exp70x_additions.json": c.R4, "exp70f_foreign_ceilings.json": c.Ff,
                 "exp70_input_ceiling.json": c.IC}
    marked = {n for n, J in run_files.items() if "SYNTHETIC" in J}
    if a.synthetic and marked != set(run_files):
        stop("--synthetic needs every run file marked SYNTHETIC; unmarked: " + ", ".join(sorted(set(run_files) - marked)))
    if not a.synthetic and marked:
        stop("input marked SYNTHETIC without --synthetic: " + ", ".join(sorted(marked)))
    b = c.R1["beacon_value"]
    if not (c.R4["beacon_value"] == c.Ff["beacon_value"] == get(c.R, "inputs.beacon_value")
            == get(c.S, "inputs.beacon_value") == b):
        stop("the run files and the reading files do not share one beacon value")
    if not (c.R1["seeds"] == c.R4["seeds"] == c.R["seeds"] == c.S["seeds"]):
        stop("the run files and the reading files do not share one seed list")
    for key, name in (("exp70_reading_sha256", "exp70_reading.json"), ("exp70_declared_tests_sha256",
                                                                         "exp70_declared_tests.json"),
                      ("exp70x_sha256", "exp70x_additions.json")):
        if get(c.S, "inputs." + key) != c.inputs[name]:
            stop(f"the secondary reading was not computed from this {name} (SHA-256 differs)")
    sc = get(c.R, "verdicts.combined.scenario")
    if sc in (None, "no verdict") or "test1" not in c.R:
        stop("the reading has no verdict, so the post-run figures cannot be drawn")
    c.D, c.seeds = c.R1["declared"], c.R1["seeds"]
    c.T1, c.T4 = index(c.R1), index(c.R4)
    c.clamp_valid = get(c.R, "verdicts.test2.clamp_valid") is True
    c.k2_fired = get(c.R, "verdicts.test3.K2_fires") is True
    c.raw = lambda s: os.path.join(a.results, "exp70_raw", f"seed{s}.npz")
    return c


# ----------------------------------------------------------------------------------------------------------------- #
# Figure 1: the model, its archived deficit and the three registered tests (drawn before the run)
# ----------------------------------------------------------------------------------------------------------------- #
def box(ax, x, y, w, h, text, fc="white", ec=INK2, lw=0.7, bold=False, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.02", fc=fc, ec=ec, lw=lw,
                                transform=ax.transAxes, clip_on=False))       # whole box, also at the axes edge
    ax.text(x + w / 2, y + h / 2, text, transform=ax.transAxes, ha="center", va="center", color=color,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(ax, xy0, xy1, text=None, both=False, rad=0.0, color=INK2, tx=None):
    ax.annotate("", xy=xy1, xytext=xy0, xycoords="axes fraction",
                arrowprops=dict(arrowstyle="<|-|>" if both else "-|>", color=color, lw=0.7, mutation_scale=6,
                                shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))
    if text:
        x, y = tx or ((xy0[0] + xy1[0]) / 2, (xy0[1] + xy1[1]) / 2)
        ax.text(x, y, text, transform=ax.transAxes, ha="center", va="center", color=INK2, linespacing=1.15)


def fig1(c):
    import exp70_declared_tests as E
    B = c.bank
    fig = new_fig(114)
    # a: the network (no data)
    ax = axmm(fig, 4, 8, 52, 46); ax.set_axis_off(); letter(ax, "a", 0.03, up=3)
    box(ax, -0.04, 0.42, 0.42, 0.34, "32 input\nchannels\n(16 stimulus\nfeatures)")
    box(ax, 0.54, 0.66, 0.48, 0.20, "400 excitatory\nneurons")
    box(ax, 0.54, 0.30, 0.48, 0.20, "100 inhibitory\nneurons (GABA)")
    arrow(ax, (0.38, 0.64), (0.54, 0.76), "feedforward synapses:\nSTDP × plasticity gain", tx=(0.30, 0.96))
    arrow(ax, (0.38, 0.54), (0.54, 0.40))
    arrow(ax, (0.78, 0.66), (0.78, 0.50), both=True)
    ax.text(0.80, 0.58, "recurrent", transform=ax.transAxes, ha="left", va="center", color=INK2)
    ax.text(0.5, 0.0, "Two homeostats hold firing rates near\ntarget: one moves spike thresholds,\none scales "
            "feedforward weights", transform=ax.transAxes, ha="center", va="bottom", color=INK2, linespacing=1.2)
    # b: schedules
    ages = np.geomspace(8.0, 500.0, 500)
    def states(arm):
        d, fn, _, _ = E.arm_spec(arm)
        f = fn if fn is not None else E.schedule(d).state_at
        return [f(float(t)) for t in ages]
    axE, axG = axmm(fig, 76, 12, 68, 18.5), axmm(fig, 76, 33.5, 68, 18.5)
    legE, legG = axmm(fig, 146, 12, 40, 18.5), axmm(fig, 146, 33.5, 40, 18.5)
    legE.set_axis_off(); legG.set_axis_off()
    st = {a: states(a) for a in ("typ", "clock45", "lag45", "mix45", "dose45")}
    on_t, on_d = E.onset(E.schedule(0.0)), E.onset(E.schedule(45.0))
    clamp_below = float(E.DECLARED["clamp_below_pcw"])
    for axx in (axE, axG):
        axx.axvspan(8.0, clamp_below, color=STRIP, lw=0, zorder=0)
        for o in (on_t, on_d):
            axx.axvline(o, color=LINE, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
        logx(axx, (10, 20, 40, 100, 200, 500), (8.0, 500.0))
    for a in ("clock45", "lag45", "mix45", "dose45"):           # every delayed arm has the delayed chloride substrate
        if not np.allclose([s.E_gaba for s in st[a]], [s.E_gaba for s in st["clock45"]]):
            stop(f"Fig. 1b: {a} does not share the delayed reversal potential")
    axE.plot(ages, [s.E_gaba for s in st["typ"]], color=COL["typ"], lw=1.4, label="typical")
    axE.plot(ages, [s.E_gaba for s in st["clock45"]], color=INK, ls=(0, (4, 1.5)),
             label="45-week delay\n(severe), all rules")
    axE.set_ylabel("GABA reversal\npotential (mV)")
    axE.tick_params(labelbottom=False)
    for o, s in ((on_t, "typical\nonset"), (on_d, "delayed\nonset")):
        axE.text(o, 1.0, s, transform=axE.get_xaxis_transform(), ha="center", va="bottom", color=INK2,
                 linespacing=1.0)
    axG.plot(ages, [s.plasticity_gain for s in st["typ"]], color=COL["typ"], lw=1.8, label="typical")
    for a in ("clock45", "lag45", "mix45", "dose45"):
        axG.plot(ages, [s.plasticity_gain for s in st[a]], color=color_of(a),
                 label=RULE_WORD[rule_of(a)].replace(" (typical gain, ", "\n(typical gain,\n"),
                 ls=arm_ls(a))
    axG.set_ylabel("Plasticity gain")
    axG.set_xlabel("Age (post-conception weeks, log scale)")
    hE, lE = axE.get_legend_handles_labels()       # the shading is named in the key, clear of the dotted lines
    legE.legend(hE + [Patch(fc=STRIP, ec="none")], lE + ["clamp window\n(below 46 pcw)"], loc="center left")
    legG.legend(*axG.get_legend_handles_labels(), loc="center left", handlelength=2.2)
    letter(axE, "b", up=3)
    # c: archived adult ratios
    ax = axmm(fig, 17, 68, 54, 36); letter(ax, "c")
    keys = (("mean_selectivity", "sharpness"), ("rateE", "excitatory\nrate"), ("ei_ratio", "E/I\nconductance"))
    for i, (k, lab) in enumerate(keys):
        h = B["headline"][k]
        dots = B["named_phenotype_ratio_to_typical"][k]["per_seed"]
        if not close(float(np.mean(dots)), h["bank_ratio_mean"]):
            stop(f"Fig. 1c: the seed dots of {k} do not average to bank_ratio_mean")
        ax.bar(i, h["bank_ratio_mean"], width=0.62, color=STRIP, ec=INK2, lw=0.6, zorder=2)
        ax.errorbar(i, h["bank_ratio_mean"], yerr=h["bank_ratio_sd"], color=INK, lw=0.8, capsize=2, capthick=0.8,
                    zorder=4)
        strip(ax, i, dots, INK2, width=0.36, seed=i, ms=2.0, mean=False)
        ax.text(i, 1.06, f"{h['bank_ratio_mean']:.3f}\n± {h['bank_ratio_sd']:.3f}", ha="center", va="bottom",
                color=INK, linespacing=1.0)
    hline(ax, 1.0)
    ax.set_xticks(range(3), [k[1] for k in keys])
    ax.set_ylim(0.0, 1.32)
    ax.set_ylabel(f"Adult value, delayed\nover typical ({len(B['headline']['bank_seeds'])} seeds)")
    # d: archived excitatory rate by age
    ax = axmm(fig, 92, 68, 40, 36); letter(ax, "d")
    tr = B["trajectories"]; pcw = np.array(tr["pcw"], float)
    ax.axvspan(min(pcw.min(), 8.0), clamp_below, color=STRIP, lw=0, zorder=0)
    for k, colr, lab, ls, bt in (("delay0", COL["typ"], "typical", "-", 0.16),
                                 ("delay45", INK, "45-week delay\n(severe)", (0, (4, 1.5)), 0.32)):
        m, sd = np.array(tr[k]["rateE"]["mean"], float), np.array(tr[k]["rateE"]["sd"], float)
        band_traj(ax, pcw, m, sd, colr, lab, ls=ls, floor=0.0, band=bt)
    hline(ax, 8.0, "8 Hz")
    logx(ax, (20, 40, 100, 200, 500), (pcw.min(), pcw.max()))
    ax.set_xlabel("Age (pcw, log scale)")
    ax.set_ylabel("Excitatory rate (Hz),\nmean ± s.d. over seeds")
    ax.legend(loc="upper right")
    # e: design and order of reading
    ax = axmm(fig, 143, 63, 43, 48); ax.set_axis_off(); letter(ax, "e", 0.03)
    steps = (("K7: reproduction checks", 0.885, 0.105), ("Test 2: prenatal clamp\nkill criterion K4", 0.665, 0.17),
             ("Test 1: closure rule\nK1; Bands A, B, C", 0.445, 0.17),
             ("Test 3: identity and decoding\nK2, K3", 0.225, 0.17))
    for i, (t, y, h) in enumerate(steps):
        box(ax, 0.03, y, 0.94, h, t)
        if i:
            arrow(ax, (0.5, y + h + 0.05), (0.5, y + h))
    xs = [0.02 + i * 0.196 + 0.085 for i in range(5)]
    ax.plot([0.5, 0.5], [0.225, 0.175], color=INK2, lw=0.7, transform=ax.transAxes)
    ax.plot([xs[0], xs[-1]], [0.175, 0.175], color=INK2, lw=0.7, transform=ax.transAxes)
    for i, s in enumerate(("S1", "S2a", "S2b", "S3", "S4")):
        arrow(ax, (xs[i], 0.175), (xs[i], 0.125))
        box(ax, 0.02 + i * 0.196, 0.0, 0.17, 0.125, s, fc=STRIP, bold=True)
    ax.text(0.5, 1.02, "verdicts read in this order", transform=ax.transAxes, ha="center", va="bottom", color=INK2)
    return fig


# ----------------------------------------------------------------------------------------------------------------- #
# Figure 2: Test 1, closure rule, with additions A1 and A2
# ----------------------------------------------------------------------------------------------------------------- #
def fig2(c):
    R, S, t1 = c.R, c.S, c.R["test1"]
    fig = new_fig(120)
    # a: adult sharpness per seed
    ax = axmm(fig, 17, 9, 95, 38); letter(ax, "a", up=3)
    rules = ("clock", "lag", "mix", "dose")
    ticks, labs = [0], ["typical"]
    strip(ax, 0, per_seed(c.T1, "typ", c.seeds), COL["typ"], seed=0)
    for di, d in enumerate(c.D["delays"]):
        base = 1.6 + di * 4.7
        for k, r in enumerate(rules):
            x = base + k
            strip(ax, x, per_seed(c.T1, f"{r}{d}", c.seeds), COL[r], seed=10 * di + k + 1)
            ticks.append(x); labs.append(r)
        ax.text(base + 1.5, -0.145, f"{d}-week delay" + (" (severe)" if d == c.D["primary_delay"] else ""),
                transform=ax.get_xaxis_transform(), ha="center", va="top", color=INK)
    ax.set_xticks(ticks, labs)
    ax.set_xlim(-0.7, ticks[-1] + 0.7)
    ax.set_ylabel(f"Adult sharpness\n({len(c.seeds)} seeds; bar = mean)")
    # b: F with bands
    ax = axmm(fig, 135, 9, 46, 38); letter(ax, "b", up=3)
    names = ["F_lag20", "F_lag45", "F_lag60", "F_mix20", "F_mix45", "F_mix60", "F_cl", "F_mix_cl"]
    labels = ["lag 20", "lag 45", "lag 60", "mix 20", "mix 45", "mix 60", "lag 45, clamped", "mix 45, clamped"]
    qs = [t1.get(n) for n in names]
    f_bands(ax)
    greyed = (6, 7) if not c.clamp_valid else ()
    pi_column(ax, labels, qs, colors=[COL["lag"]] * 3 + [COL["mix"]] * 3 + [COL["lag"], COL["mix"]], greyed=greyed,
              hollow=(6, 7))
    if greyed:                                   # above the two clamped columns, clear of their points
        ax.annotate("not used", (6.5, 1.0), xycoords=ax.get_xaxis_transform(), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", color=INK2)
    f_limits(ax, [v for q in qs for v in ivl(q)])
    ax.set_ylabel("F, share of the clock\ndeficit that survives")
    rot(ax, 40)
    # c: deficits on their own axis
    ax = axmm(fig, 17, 70, 32, 36); letter(ax, "c", up=3)
    names = ["D_M20", "D_M45", "D_M60"] + (["D_M_cl"] if c.clamp_valid else []) + ["R"]
    labels = ["dose 20", "dose 45", "dose 60"] + (["dose 45, clamped"] if c.clamp_valid else []) + ["R"]
    margin_strip(ax)
    pi_column(ax, labels, [t1.get(n) for n in names], colors=[COL["dose"]] * (len(names) - 1) + [INK],
              ninety=(len(names) - 1,), hollow=(3,) if c.clamp_valid else ())
    ax.set_ylabel("Deficit (share of\ntypical sharpness)")
    rot(ax)
    # d: A1
    ax = axmm(fig, 71, 70, 42, 36); letter(ax, "d", up=3)
    if get(S, "A1.available") is True:
        ws = (0.0, 0.25, 0.5, 0.75)
        for d, colr, dx in ((45, INK, -0.012), (20, MUTED, 0.012)):
            qs = [t1.get(f"F_lag{d}"), t1.get(f"F_mixw25d{d}"), t1.get(f"F_mix{d}"), t1.get(f"F_mixw75d{d}")]
            pts = []
            for w, q in zip(ws, qs):
                draw_pi(ax, w + dx, q, color=colr, missing=False)
                pts.append(ivl(q)[0])
            ok = [(w + dx, p) for w, p in zip(ws, pts) if p is not None]
            ax.plot([w for w, _ in ok] + [1.0], [p for _, p in ok] + [1.0], color=colr, lw=0.7,
                    label=f"{d}-week delay", zorder=2)        # both lines end at w = 1, where F is 1 by definition
        ax.plot(1.0, 1.0, "o", ms=3.6, mfc="white", mec=INK, mew=0.9, zorder=4)      # one marker for both delays
        p, lo, hi = ivl(get(S, "A1.w_star45"))
        if p is not None:
            if lo is not None and hi is not None:
                ax.axvspan(lo, hi, color=STRIP, lw=0, zorder=0)
            ax.axvline(p, color=INK2, lw=0.6, zorder=1)
            ax.annotate("w*(45)", (p, 0.98), xycoords=ax.get_xaxis_transform(), xytext=(2, 0),
                        textcoords="offset points", ha="left", va="top", color=INK2)     # top: clear of the legend
        hline(ax, 1 / 3, "1/3")
        ax.set_xlim(-0.06, 1.06)
        ax.set_xticks((0, 0.25, 0.5, 0.75, 1.0), ("0\nlag", "0.25", "0.5\nmix", "0.75", "1\nclock"))
        ax.legend(loc="lower right", bbox_to_anchor=(1.03, -0.02))      # below both lines
        ax.set_xlabel("Age-locked weight w")
        ax.set_ylabel("F(delay, w)")
    else:
        ax.set_axis_off(); note(ax, "Addition A1 not available")
    # e: A2, two small axes; the share of weights at the upper bound is 0.000 in each arm and is printed as a label
    # (the earlier third axis showed three flat marks at zero)
    axa, axb = axmm(fig, 134, 79, 19, 27), axmm(fig, 167, 79, 19, 27)
    fig.text(120.5 / 187, 1 - 69.5 / 120, "e", fontweight="bold", ha="right", va="bottom")
    if get(S, "A2.available") is True:
        margin_strip(axa, label=False)
        pi_column(axa, ["D15", "R15", "$T_{DM}$"], [get(S, "A2.D15"), get(S, "A2.R15"), get(S, "A2.T_DM")],
                  colors=[COL["clock"], INK, COL["clock"]], ninety=(1, 2))
        axa.set_ylabel("Deficit")
        f_bands(axb, labels=False)
        qs = [get(S, "A2.F15_lag"), get(S, "A2.F15_mix"), get(S, "A2.F_DM")]
        pi_column(axb, ["F15 lag", "F15 mix", "$F_{DM}$"], qs, colors=[COL["lag"], COL["mix"], COL["clock"]])
        f_limits(axb, [v for q in qs for v in ivl(q)])
        axb.set_ylabel("Share")
        sat = []
        for a, word in (("typ", "typical"), ("clock45", "clock"), ("clockDM45", "dose-matched")):
            p, lo, hi = ivl(get(S, f"A2.saturation.{a}"))
            if p is not None:
                sat.append(f"{word} {p:.3f}")
        fig.text(122 / 187, 1 - 66.5 / 120, "Share of weights at the upper bound:\n" + ", ".join(sat), ha="left",
                 va="top", color=INK2, linespacing=1.15)
        for axx in (axa, axb):
            axx.set_xlim(-0.4, 2.4)
            rot(axx, 45)
    else:
        for axx in (axa, axb):
            axx.set_axis_off()
        note(axb, "Addition A2 not available")
    return fig


# ----------------------------------------------------------------------------------------------------------------- #
# Figure 3: Test 2, the prenatal clamp, with additions N3 and N4
# ----------------------------------------------------------------------------------------------------------------- #
ARM_DX = 0.45                                   # pcw between neighbouring arms in Fig 3a (layout only)


def fig3(c):
    import exp70_reading as RD
    R, S, t2 = c.R, c.S, c.R["test2"]
    fig = new_fig(115)
    # a: rates in the clamped arms below the clamp boundary
    axE, axI = axmm(fig, 16, 14, 76, 17), axmm(fig, 16, 34, 76, 17)
    letter(axE, "a", left=2.5)
    below = float(c.D["clamp_below_pcw"]); tE, tI = c.D["clamp_targets_hz"]
    arms = list(c.D["clamp_check_arms"])
    for axx, key, t in ((axE, "rateE", tE), (axI, "rateI", tI)):
        axx.axhspan(t * (1 - RD.CLAMP_TOL), t * (1 + RD.CLAMP_TOL), color=STRIP, lw=0, zorder=0)
        axx.axhline(t, color=LINE, lw=0.6, zorder=1)
        for k, a in enumerate(arms):
            g = traj(c.T1, a, c.seeds, key)
            if g is None:
                continue
            x, m, sd, n = g
            sel = x < below
            xx = x[sel] + ARM_DX * (k - 1.5)        # the four arms side by side at each age
            axx.errorbar(xx, m[sel], yerr=sd[sel], color=color_of(a), lw=0.8, marker=ARM_MK[rule_of(a)], ms=2.8,
                         ls=arm_ls(a), capsize=0, label=nice(a))
        axx.set_ylabel(("Excitatory" if key == "rateE" else "Inhibitory") + "\nrate (Hz)")
    axE.tick_params(labelbottom=False)
    axE.set_xlim(axI.get_xlim())
    axI.set_xlabel("Age (pcw), plastic bouts below 46 pcw")
    axE.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2, handlelength=2.6, columnspacing=1.2)
    grey = not c.clamp_valid
    # b: F_clamp
    ax = axmm(fig, 114, 14, 14, 37); letter(ax, "b", left=1.5)
    pi_column(ax, ["$F_{clamp}$"], [t2.get("F_clamp")], colors=[INK], greyed=(0,) if grey else ())
    hline(ax, RD.K4_F_MAX, "K4: 0.5")
    hline(ax, 0.0, ls="-", color=LINE)
    if grey:                                     # centred over its column, clear of the panel letter
        ax.annotate("not used", (0, 1.0), xycoords=ax.get_xaxis_transform(), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", color=INK2)
    ax.set_ylabel("Share of the clock deficit\nleft with the clamp")
    # c: N3 next to the declared strength; its values are drawn (greyed when a clamp is invalid) as the legend says
    ax = axmm(fig, 152, 14, 33, 37); letter(ax, "c")
    n3 = get(S, "N3") or {}
    if n3.get("available"):
        ks = get(c.R4, "K_star")
        qs = [get(n3, "K05.F_clamp"), t2.get("F_clamp"), get(n3, "K2.F_clamp")]
        val = [get(n3, "K05.clamp_valid"), c.clamp_valid, get(n3, "K2.clamp_valid")]
        labs = [f"{get(n3, 'K05.settle_bouts')}", f"{ks}\n(declared)", f"{get(n3, 'K2.settle_bouts')}"]
        pi_column(ax, labs, qs, colors=[INK] * 3, greyed=tuple(i for i, v in enumerate(val) if v is not True),
                  sublabels=["valid" if v is True else "invalid" for v in val])
        hline(ax, RD.K4_F_MAX, "0.5", where="right")
        ax.set_xlabel("Settling bouts")
        ax.set_ylabel("$F_{clamp}$")
    else:
        ax.set_axis_off()
        note(ax, "Addition N3 not applicable\n(the declared clamp\nwas invalid)" if n3.get("applicable") is False
             else "Addition N3 not available")
    # d: gate and chloride shares
    ax = axmm(fig, 16, 68, 118, 34); letter(ax, "d")
    names = ["gate_share_off", "chloride_share_off", "interaction_off", "gate_share_on", "chloride_share_on",
             "interaction_on", "share_egaba45", "share_gcond45"]
    labels = ["gate,\nclamp off", "chloride,\nclamp off", "interaction,\nclamp off", "gate,\nclamp on",
              "chloride,\nclamp on", "interaction,\nclamp on", "reversal\npotential\nonly", "conductance\nonly"]
    hline(ax, 0.0, ls="-", color=LINE)
    pi_column(ax, labels, [t2.get(n) for n in names], colors=[INK] * 8, greyed=(3, 4, 5) if grey else (),
              hollow=(3, 4, 5))
    if grey:                                     # the greyed clamp-on columns say why, as in panels b and Fig. 2b
        ax.annotate("not used", (4, 1.0), xycoords=ax.get_xaxis_transform(), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", color=INK2)
    ax.set_ylabel("Share of the clock deficit")
    # e: N4
    ax = axmm(fig, 156, 68, 30, 34); letter(ax, "e")
    if get(S, "N4.available") is True:
        pi_column(ax, ["$C_{cap}$", "$F_{cap}$", "$D_{M,cap}$"],
                  [get(S, "N4.C_cap"), get(S, "N4.F_cap"), get(S, "N4.D_M_cap")],
                  colors=[COL["clock"], COL["lag"], COL["dose"]])
        hline(ax, 0.5, "0.5 (rule for $C_{cap}$)", where="right")
        ax.set_ylabel("Value with immature\nGABA capped")
    else:
        ax.set_axis_off(); note(ax, "Addition N4\nnot available")
    return fig


def figS5_polish(c):
    """S5 Fig: panels a and d of fig3 drawn again as a figure of their own.
    Panel a is fig3's panel a (the same lines of code; wider axes and the key in one row). Panel b is the clamp-off part
    of fig3's panel d: the gate share, the chloride share and their interaction with the clamp off, and the shares of
    the two single-factor delays; the three clamp-on shares are not drawn, because the clamp failed its manipulation
    check and they are not interpreted (their values are in the results files of the project deposit)."""
    import exp70_reading as RD
    t2 = c.R["test2"]
    fig = new_fig(94)
    # a: rates in the clamped arms below the clamp boundary
    axE, axI = axmm(fig, 16, 7, 169, 17), axmm(fig, 16, 27, 169, 17)
    letter(axE, "a", left=2.5, up=5)
    below = float(c.D["clamp_below_pcw"]); tE, tI = c.D["clamp_targets_hz"]
    arms = list(c.D["clamp_check_arms"])
    for axx, key, t in ((axE, "rateE", tE), (axI, "rateI", tI)):
        axx.axhspan(t * (1 - RD.CLAMP_TOL), t * (1 + RD.CLAMP_TOL), color=STRIP, lw=0, zorder=0)
        axx.axhline(t, color=LINE, lw=0.6, zorder=1)
        for k, a in enumerate(arms):
            g = traj(c.T1, a, c.seeds, key)
            if g is None:
                continue
            x, m, sd, n = g
            sel = x < below
            xx = x[sel] + ARM_DX * (k - 1.5)        # the four arms side by side at each age
            axx.errorbar(xx, m[sel], yerr=sd[sel], color=color_of(a), lw=0.8, marker=ARM_MK[rule_of(a)], ms=2.8,
                         ls=arm_ls(a), capsize=0, label=nice(a))
        axx.set_ylabel(("Excitatory" if key == "rateE" else "Inhibitory") + "\nrate (Hz)")
    axE.tick_params(labelbottom=False)
    axE.set_xlim(axI.get_xlim())
    axI.set_xlabel("Age (pcw), plastic bouts below 46 pcw")
    axE.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=4, handlelength=2.6, columnspacing=1.2)
    # b: gate and chloride shares with the clamp off, and the two single-factor delays
    ax = axmm(fig, 16, 56, 169, 28); letter(ax, "b")
    names = ["gate_share_off", "chloride_share_off", "interaction_off", "share_egaba45", "share_gcond45"]
    labels = ["gate share", "chloride share", "interaction", "GABA reversal\ndelayed only",
              "GABA conductance\ndelayed only"]
    hline(ax, 0.0, ls="-", color=LINE)
    pi_column(ax, labels, [t2.get(n) for n in names], colors=[INK] * 5)
    ax.set_ylabel("Share of the\nage-locked deficit")
    return fig


# ----------------------------------------------------------------------------------------------------------------- #
# Figure 4: Test 3, noise ceilings, identity and decoding
# ----------------------------------------------------------------------------------------------------------------- #
def identity_seeds(c):
    import exp70_reading as RD
    ids = []
    for s in c.seeds:
        with np.load(c.raw(s)) as raw:
            ids.append(RD.identity_per_seed(raw, c.D))
    out = {k: np.array([d[k] for d in ids]) for k in ids[0]}
    for k, v in out.items():
        if not close(float(RD.mean_(v[None])[0]), get(c.R, f"test3.identity.{k}.point")):
            stop(f"Fig. 4a: per-seed {k} recomputed from the raw arrays does not average to the reading's value")
    return out


def fig4(c):
    import exp70_reading as RD
    R, t3, v3 = c.R, c.R["test3"], c.R["verdicts"]["test3"]
    fig = new_fig(104)
    # a: identity per seed
    ax = axmm(fig, 16, 6, 84, 36); letter(ax, "a")
    I = identity_seeds(c)
    keys = ("r_probe", "r_dev", "r_del", "r_x", "r_crn")
    for i, k in enumerate(keys):
        strip(ax, i, list(I[k]), INK2, width=0.4, seed=40 + i, mean=False)
        draw_pi(ax, i + 0.33, t3["identity"][k], color=INK)
    ax.set_xticks(range(5), ["$r_{probe}$", "$r_{dev}$", "$r_{del}$", "$r_{x}$", "$r_{crn}$\n(descriptive)"])
    ax.set_ylabel("Map identity (r)")
    # b: 1 - r* with the percentile and BCa intervals
    ax = axmm(fig, 124, 6, 44, 36); letter(ax, "b")
    q = t3["identity"]["one_minus_rstar"]
    draw_pi(ax, 0, q, color=INK)
    bc = t3["identity"].get("bca_check_one_minus_rstar")
    if isinstance(bc, list) and len(bc) == 2 and None not in bc and q.get("point") is not None:
        draw_pi(ax, 1, {"point": q["point"], "lo": bc[0], "hi": bc[1]}, color=INK, hollow=True)
    else:
        ax.text(1, 0.5, "BCa not\ncomputed", transform=ax.get_xaxis_transform(), ha="center", va="center",
                color=MUTED)
    hline(ax, RD.K2_MIN, "K2: 0.05"); hline(ax, 0.0, ls="-", color=LINE)
    ax.set_xticks((0, 1), ("percentile\ninterval", "BCa\ninterval"))
    ax.set_ylabel("1 − r* (disattenuated\nidentity gap)")
    ax.set_xlim(-0.6, 1.6)

    # c: decoding accuracy or d'
    ax = axmm(fig, 18, 56, 58, 35); letter(ax, "c")
    mode = v3["decoding"].get("mode")
    arms = list(c.D["decode_arms"])
    labs = [DEC.get(a, a) for a in arms]
    if mode == "dprime":
        ic = t3["input_ceiling_posted"]["dprime_mean"]
        ax.axhspan(RD.DPRIME_RANGE[0] * ic, RD.DPRIME_RANGE[1] * ic, color=STRIP, lw=0, zorder=0)
        hline(ax, ic, "input d′", where="right")
        pi_column(ax, labs, [t3["dprime"].get(a) for a in arms], colors=[color_of(a) for a in arms])
        ax.set_ylabel("Adjacent-stimulus d′")
    else:
        rg = v3["decoding"].get("accuracy_range") or [None, None]
        if None not in rg:
            ax.axhspan(rg[0], rg[1], color=STRIP, lw=0, zorder=0)
        hline(ax, RD.CHANCE, "chance", where="right")
        hline(ax, t3["input_ceiling_posted"]["accuracy_mean"], "input ceiling", where="right")
        pi_column(ax, labs, [t3["accuracy"].get(a) for a in arms], colors=[color_of(a) for a in arms])
        ax.set_ylabel("Single-trial accuracy\n(50-ms trials)")
        ax.set_ylim(top=t3["input_ceiling_posted"]["accuracy_mean"] + 0.09)      # room for the label above its line
        if mode == "not testable":
            ax.set_title("decoding not testable", loc="left", color=MUTED)
    rot(ax)
    # d: decoding loss
    ax = axmm(fig, 98, 56, 46, 35); letter(ax, "d")
    dl = v3["decoding"].get("delta")
    if mode == "not testable" or not isinstance(dl, dict):
        ax.set_axis_off(); note(ax, "Decoding was not testable,\nso no loss was read")
    else:
        da = [a for a in arms if a != "typ"]
        pi_column(ax, [DEC.get(a, a) for a in da], [dl.get(a) for a in da], colors=[color_of(a) for a in da])
        hline(ax, RD.K3_DELTA_MIN, "K3: 0.10"); hline(ax, 0.0, ls="-", color=LINE)
        ax.set_ylabel("Decoding loss δ")
        rot(ax)
    # e: placement
    if c.k2_fired:
        axa = axmm(fig, 162, 56, 24, 35); axa.set_axis_off(); letter(axa, "e", 0.12)
        note(axa, "K2 fired, so\nplacement was\nnot read")
    else:
        axa, axb = axmm(fig, 163, 56, 13, 35), axmm(fig, 181, 56, 5, 35); letter(axa, "e")
        tr = t3["transfer"]
        pi_column(axa, ["typical\nto typical", "typical\nto delayed"],
                  [tr["ceiling_typ_rd1_to_typ_rd2"], tr["typ_rd1_to_clock45"]], colors=[COL["typ"], COL["clock"]])
        hline(axa, RD.CHANCE, "chance", where="left")
        axa.set_ylabel("Transfer accuracy")
        pi_column(axb, ["transfer\ncost"], [tr["transfer_cost"]], colors=[INK])
        hline(axb, RD.K3_DELTA_MIN, "0.10", where="right"); hline(axb, 0.0, ls="-", color=LINE)
    return fig


def figS7(c):
    """The Bono and Clopath ceiling (run 3): panel f of the earlier Fig 4, as its own figure, without a letter."""
    import exp70_reading as RD
    t3 = c.R["test3"]
    fig = plt.figure(figsize=(96 * MM, 58 * MM))
    axa, axb = axmm(fig, 18, 5, 42, 40), axmm(fig, 78, 5, 14, 40)
    recs, nrd = c.Ff["records"], c.Ff.get("n_redevelop", 2)
    ceil = [float(np.mean([r[f"rd{k}_identity_to_typ"] for k in range(1, nrd + 1)])) for r in recs]
    frz = [r["frz_identity"] for r in recs]
    bc = t3["bono_clopath"]
    if not close(float(RD.mean_(np.array(ceil)[None])[0]), get(bc, "ceiling_identity.point")):
        stop("Fig. 4f: the per-seed re-development ceilings do not average to the reading's value")
    strip(axa, 0, ceil, INK2, width=0.4, seed=60, mean=False); draw_pi(axa, 0.33, bc["ceiling_identity"])
    strip(axa, 1, frz, INK2, width=0.4, seed=61, mean=False); draw_pi(axa, 1.33, bc["frozen_identity"])
    axa.set_xticks((0.15, 1.15), ("ceiling", "frozen"))
    axa.set_ylabel(f"Identity, Bono and Clopath\nmodel ({len(recs)} seeds)")
    pi_column(axb, ["ceiling\nminus\nfrozen"], [bc["ceiling_minus_frozen"]], colors=[INK])
    hline(axb, 0.0, ls="-", color=LINE)
    return fig


# ----------------------------------------------------------------------------------------------------------------- #
# Figure 5: the homeostats of the earlier controller study, re-scored on held-out data
# ----------------------------------------------------------------------------------------------------------------- #
CTL_NAMES = {"A1_rate_radial": "published homeostat", "A3_structure_matched": "structure controller",
             "A5_oracle_target": "oracle"}


def fig5(c):
    ct = c.R["test3"]["controllers"]
    fig = new_fig(66)
    ax = axmm(fig, 17, 13, 42, 40); letter(ax, "a")
    meas = (("sharpness", 0.08), ("identity", 0.05), ("decoding", 0.10))
    for i, (m, t) in enumerate(meas):
        ok = get(ct, f"interpretable.{m}") is True
        draw_pi(ax, i, get(ct, f"denominators.{m}"), color=INK if ok else NOT_USED)
        ax.plot([i - 0.35, i + 0.35], [t, t], color=INK2, lw=0.7, ls=(0, (3, 2)))
        ax.text(i + 0.37, t, f"{t:.2f}", ha="left", va="center", color=INK2)
        if not ok:                                   # two lines, so that neighbouring labels stay apart
            ax.text(i, 1.0, "too\nsmall", transform=ax.get_xaxis_transform(), ha="center", va="bottom", color=INK2,
                    linespacing=1.0)
    hline(ax, 0.0, ls="-", color=LINE)
    ax.set_xticks(range(3), [m for m, _ in meas]); ax.set_xlim(-0.6, 2.75)
    ax.set_ylabel("Denominator of recovery\n(reference minus frozen)")
    ax = axmm(fig, 78, 13, 84, 40); letter(ax, "b")
    groups = (("sharpness_recovery", "sharpness", "sharpness"), ("identity_recovery_redevelop", "identity vs\nre-development",
                                                                  "identity"),
              ("identity_recovery_reprobe", "identity vs\nre-probe", "identity"), ("decoding_recovery", "decoding",
                                                                                   "decoding"))
    marks = {"A1_rate_radial": "o", "A3_structure_matched": "s", "A5_oracle_target": "D"}
    drawn = []
    for gi, (k, lab, den) in enumerate(groups):
        grey = get(ct, f"interpretable.{den}") is not True or (den == "identity" and c.k2_fired)
        for ai, a in enumerate(CTL_NAMES):
            x = gi + (ai - 1) * 0.22
            q = get(ct, f"arms.{a}.{k}")
            p, lo, hi = ivl(q)
            colr = NOT_USED if grey else INK
            if p is None:
                continue
            if lo is not None and hi is not None:
                ax.plot([x, x], [lo, hi], color=colr, lw=0.9)
            ax.plot(x, p, marks[a], ms=3.4, color=colr, mfc=colr if ai != 1 else "white", mec=colr, mew=0.9,
                    label=CTL_NAMES[a] if gi == 0 else None)
            drawn.append((x, p, lo, hi, grey, colr, a))
    # the axis spans every interpreted value with its interval, and 0 and 1; a value beyond it (only ever a grey,
    # uninterpreted one) is marked at the edge with its value and interval printed, so no value is hidden or changed
    shown = [v for _, p, lo, hi, g, _, _ in drawn if not g for v in (p, lo, hi) if v is not None]
    y0, y1 = min([-0.2] + shown) - 0.1, max([1.2] + shown) + 0.1
    ax.set_ylim(y0, y1)
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    for x, p, lo, hi, g, colr, a in drawn:
        if y0 <= p <= y1:
            continue
        edge = y1 if p > y1 else y0
        ax.plot(x, edge, "^" if p > y1 else "v", ms=3.4, color=colr, mec=colr, clip_on=False, zorder=5)
        ax.annotate(f"{CTL_NAMES[a]}, off scale: {p:.2f}" +
                    (f" ({lo:.2f} to {hi:.2f})" if lo is not None and hi is not None else ""),
                    (x, edge), xytext=(5, 2), textcoords="offset points", ha="left",
                    va="bottom", color=INK2)       # above the axis, clear of every point and interval
    hline(ax, 0.0, "0", ls="-", color=LINE); hline(ax, 1.0, "1 = full recovery")
    ax.set_xticks(range(4), [g[1] for g in groups]); ax.set_xlim(-0.6, 3.6)
    ax.set_ylabel("Recovery")
    leg = ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.12), ncol=3)
    for h in leg.legend_handles:
        h.set_color(INK)
    return fig


# ----------------------------------------------------------------------------------------------------------------- #
# Figure 6: forecasts fixed before the run, against the observed values
# ----------------------------------------------------------------------------------------------------------------- #
ACC_STYLE = {"R": ("o", INK, INK), "C": ("s", INK2, "white"), "P": ("^", MUTED, MUTED)}
ACC_NAME = {"R": "R, total dose", "C": "C, maturity", "P": "P, prenatal"}


def run4_share_intervals(c):
    """Intervals for the run-4 shares of Fig. 6 (definitions in docs/EXP70_OUTPUTS.md section 3)."""
    import exp70_reading as RD
    defs = {"V4_F_lag45": ("V4_typ", "V4_lag45", "V4_clock45"), "V4_F_dose45": ("V4_typ", "V4_dose45", "V4_clock45"),
            "H_F_lag": ("H_typ", "H_lag", "H_clock"), "H_F_dose": ("H_typ", "H_dose", "H_clock")}
    out = {}
    for name, (t, x, k) in defs.items():
        cols = [per_seed(c.T4, a, c.seeds) for a in (t, x, k)]
        if any(v is None for col in cols for v in col):
            out[name] = None
            continue
        T_, X_, K_ = (np.array(col, float) for col in cols)
        q = RD.boot(RD.ratio_sums, T_ - X_, T_ - K_, key=f"fig6_{name}")
        if get(c.S, f"N1.observed.{name}") is not None and not close(q["point"], get(c.S, f"N1.observed.{name}")):
            stop(f"Fig. 6: the share {name} recomputed from run 4 differs from N1.observed")
        out[name] = q
    return out


ACC_WORD = {"R": "total dose", "C": "maturity", "P": "pre-sensory"}       # the accounts in words, as the text names them


def fig6(c):
    R, S, N1 = c.R, c.S, c.S.get("N1") or {}
    fig = new_fig(70)
    scored = N1.get("scored_quantities") or list(get(c.L, "scored") or [])
    obs, fc = N1.get("observed") or {}, N1.get("forecasts") or c.L.get("forecasts") or {}
    for k in scored:                                       # the posted forecasts are the ones scored
        if k in fc and k in (c.L.get("forecasts") or {}) and any(not close(fc[k][a], c.L["forecasts"][k][a])
                                                                  for a in ("R", "C", "P")):
            stop(f"Fig. 6: the forecasts of {k} differ between the ledger file and the secondary reading")
    r4 = run4_share_intervals(c)
    def obs_q(k):
        if k in r4:
            return r4[k]
        q = get(R, f"test1.{k}") or get(R, f"test2.{k}")
        if q is not None and obs.get(k) is not None and not close(q.get("point"), obs[k]):
            stop(f"Fig. 6: N1.observed.{k} differs from the reading's value")
        return q
    # a: observed against forecast
    ax = axmm(fig, 16, 8.5, 52, 52); letter(ax, "a")
    allv = []
    for k in scored:
        o = obs.get(k)
        if o is None or k not in fc:
            continue
        _, lo, hi = ivl(obs_q(k))
        for acc in ("R", "C", "P"):
            f = fc[k][acc]
            m, ec, fcol = ACC_STYLE[acc]
            if lo is not None and hi is not None:
                ax.plot([lo, hi], [f, f], color=LINE, lw=0.6, zorder=2)
            ax.plot(o, f, m, ms=3.2, mec=ec, mfc=fcol, mew=0.8, zorder=3)
            allv += [o, f] + ([lo, hi] if lo is not None and hi is not None else [])
    if allv:
        lo_, hi_ = min(allv) - 0.05, max(allv) + 0.05
        xs = np.array([lo_, hi_])
        ax.fill_between(xs, xs - 0.10, xs + 0.10, color=STRIP, lw=0, zorder=0)
        ax.plot(xs, xs, color=INK2, lw=0.6, zorder=1)
        ax.set_xlim(lo_, hi_); ax.set_ylim(lo_, hi_)
    else:
        note(ax, "No observed value available")
    for acc in ("R", "C", "P"):
        m, ec, fcol = ACC_STYLE[acc]
        ax.plot([], [], m, ms=3.2, mec=ec, mfc=fcol, mew=0.8, ls="none", label=ACC_WORD[acc])
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, handletextpad=0.2, columnspacing=0.8)
    ax.set_xlabel("Observed value (95% interval)"); ax.set_ylabel("Schedule-only forecast")
    ax.set_aspect("equal", adjustable="box")
    # b: mean absolute error per account
    ax = axmm(fig, 89, 8.5, 40, 52); letter(ax, "b", left=3)
    for i, acc in enumerate(("R", "C", "P")):
        mae = get(N1, f"accounts.{acc}.mae")
        if mae is not None:
            m, ec, fcol = ACC_STYLE[acc]
            if N1.get("scored") is not True:
                ec = NOT_USED
            ax.bar(i, mae, width=0.6, color=tint(ec, 0.25), ec=ec, lw=0.6)
    hline(ax, 0.10, "0.10")
    ax.set_xticks(range(3), ["total\ndose", "maturity", "pre-sensory"]); ax.set_ylabel("Mean absolute error")
    if N1.get("scored") is not True:
        ax.set_title("not scored", loc="left", color=MUTED)
    # c: F(45, lag) against the three forecasts
    ax = axmm(fig, 152, 8.5, 13, 52); letter(ax, "c")
    q = get(R, "test1.F_lag45")
    draw_pi(ax, 0, q, color=COL["lag"])
    for i, acc in enumerate(("R", "C", "P")):
        f = get(fc, f"F_lag45.{acc}")
        if f is None:
            continue
        m, ec, fcol = ACC_STYLE[acc]
        ax.axhline(f, color=ec, lw=0.7, ls="-", zorder=1)
        for s in (-0.10, 0.10):
            ax.axhline(f + s, color=ec, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
        ax.text(1.0, f, f" {ACC_WORD[acc]} {f:.2f}", transform=ax.get_yaxis_transform(), ha="left", va="center",
                color=ec)
    ax.set_xticks([0], ["observed"]); ax.set_xlim(-0.8, 0.8)
    ax.set_ylabel("F, share of the age-locked\ndeficit left")
    return fig


# ----------------------------------------------------------------------------------------------------------------- #
# Figure 7: robustness of the Test 1 verdict
# ----------------------------------------------------------------------------------------------------------------- #
def fig7(c):
    import exp70s_secondary_reading as Y
    R, S, t1 = c.R, c.S, c.R["test1"]
    vt1 = R["verdicts"]["test1"]
    status = get(S, "robustness.status_by_variant") or {}
    cap = lambda s: s[4:5].upper() + s[5:] if s.startswith("the ") else s[:1].upper() + s[1:]
    rows = [("Primary (lag, 45 weeks)", t1.get("F_lag45"), vt1.get("band"), t1.get("deficit_clock45"),
             t1.get("D_M45"), None, "primary")]
    for k, sens in (("lagLR45", "lagLR"), ("lagKM45", "lagKM")):
        rows.append((cap(Y.PLAIN_NAMES[k]), t1.get(f"F_{k}"), get(vt1, f"sensitivity_bands.{sens}"), "same",
                     "same", None, status.get(k)))
    rows.append((cap(Y.PLAIN_NAMES["A4"]) + " (A4)", get(S, "A4.F_H"), get(S, "A4.band_H"), get(S, "A4.deficit_H"),
                 get(S, "A4.D_M_H"), None, status.get("A4") if get(S, "A4.available") else "not available"))
    for v in Y.VARIANTS:
        a6 = get(S, f"A6.{v}") or {}
        rows.append((f"{v}, {Y.PLAIN_NAMES[v]}", a6.get("F"), a6.get("band"), a6.get("deficit"), a6.get("D_M"),
                     (a6.get("rateE_ratio"), a6.get("ei_ratio_ratio")),
                     status.get(v) if a6.get("available") else "not available"))
    n5 = get(S, "N5") or {}
    rows.append(("Weight-space read-out (N5)", n5.get("F_w"), n5.get("band_w"), n5.get("deficit_w"), n5.get("D_M_w"),
                 None, "n5" if n5.get("available") else "not available"))
    n = len(rows); ys = np.arange(n)[::-1]
    fig = new_fig(71)
    axs = [axmm(fig, x, 6, w, 50) for x, w in ((46, 46), (108, 23), (135, 23), (161, 25))]
    axT = axmm(fig, 92, 6, 14, 50); axT.set_axis_off(); axT.set_ylim(-0.7, n - 0.3)
    for i, ax in enumerate(axs):
        ax.set_ylim(-0.7, n - 0.3)
        ax.set_yticks(ys, [r[0] for r in rows] if i == 0 else [""] * n)
        if i:
            ax.tick_params(axis="y", length=0)
    # a: F with bands; the markers are smaller than the intervals, so that an interval across a band line is seen
    ax = axs[0]; letter(ax, "a", -0.0)
    f_bands(ax, horizontal=True)
    vals = []
    for y, r in zip(ys, rows):
        st = r[6]
        if st == "not available" or ivl(r[1])[0] is None:
            ax.text(0.5, y, "not available" if st == "not available" else "not estimable",
                    transform=ax.get_yaxis_transform(), ha="center", va="center", color=MUTED)
            continue
        hollow = st == "uninformative"
        draw_pi(ax, y, r[1], color=INK if st in ("primary", "held", "n5") else INK2, vertical=False, hollow=hollow,
                ms=1.9)
        lab = ("Band " + r[2] if r[2] in ("A", "B", "C") else (r[2] or ""))
        if st == "changed":
            lab += "\n(changed)"
        if hollow:
            lab += "\n(uninformative)"
        axT.text(0.1, y, lab, transform=axT.get_yaxis_transform(), ha="left", va="center", color=INK2,
                 linespacing=1.05)
        vals += list(ivl(r[1]))
    f_limits(ax, vals, horizontal=True)
    ax.set_xlabel("F, share of the clock deficit\nthat survives")
    # b, c: deficits
    for ax, idx, lab, l in ((axs[1], 3, "Clock deficit", "b"), (axs[2], 4, "Dose-arm deficit", "c")):
        letter(ax, l)
        margin_strip(ax, horizontal=True, label=False)
        for y, r in zip(ys, rows):
            if r[idx] == "same":
                ax.text(0.5, y, "as primary", transform=ax.get_yaxis_transform(), ha="center", va="center",
                        color=MUTED)
            elif r[6] == "not available":
                continue
            else:
                draw_pi(ax, y, r[idx], color=INK if idx == 3 else COL["dose"], vertical=False, ms=2.6)
        ax.set_xlabel(lab)
        ax.annotate("0.08", (0.08, 0.0), xycoords=ax.get_xaxis_transform(), xytext=(2, 1),
                    textcoords="offset points", ha="left", va="bottom", color=INK2)   # right of its line, off the 0 line
    # d: rate and E/I ratios
    ax = axs[3]; letter(ax, "d")
    ax.axvline(1.0, color=LINE, lw=0.6)
    for y, r in zip(ys, rows):
        if r[5] is None or r[6] == "not available":
            continue
        for q, dy, m, f in ((r[5][0], 0.14, "o", INK), (r[5][1], -0.14, "s", "white")):
            p, lo, hi = ivl(q)
            if p is None:
                continue
            if lo is not None and hi is not None:
                ax.plot([lo, hi], [y + dy, y + dy], color=INK, lw=0.8)
            ax.plot(p, y + dy, m, ms=2.4, mec=INK, mfc=f, mew=0.8)
    ax.plot([], [], "o", ms=2.4, mec=INK, mfc=INK, ls="none", label="excitatory rate")
    ax.plot([], [], "s", ms=2.4, mec=INK, mfc="white", ls="none", label="E/I conductance")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=1, handletextpad=0.3, handlelength=0.8,
              borderaxespad=0.0, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0,
              borderpad=0.15)                     # in the rows without ratios, over the line at 1
    ax.set_xlabel("Delayed over\ntypical (adult)")
    return fig


# ----------------------------------------------------------------------------------------------------------------- #
# Supplementary Fig. S1: development of every arm, age by age
# ----------------------------------------------------------------------------------------------------------------- #
NARROW = (20, 50, 200, 500)                     # age ticks of a narrow axis (8-pt labels would touch with five)


def traj_axis(ax, T, arms, seeds, key, styles=None, shade_clamp=None, legend=False, ylabel=None, counts=True,
              band=True, ticks=(20, 50, 100, 200, 500)):
    pcw_last = None
    for a in arms:
        g = traj(T, a, seeds, key)
        if g is None:
            continue
        x, m, sd, n = g
        colr, ls = (styles or {}).get(a, (color_of(a), arm_ls(a)))
        lab = nice(a) + (f" (n = {n} of {len(seeds)})" if counts and n < len(seeds) else "")
        band_traj(ax, x, m, sd, colr, lab, ls=ls, lw=0.9, shade=band, band=0.18)
        pcw_last = x
    if shade_clamp:
        ax.axvspan(18.0, shade_clamp, color=STRIP, lw=0, zorder=0)
    logx(ax, ticks, (18.0, 520.0))
    ax.set_xlabel("Age (pcw, log scale)")
    if pcw_last is not None:
        adult_marks(ax, pcw_last)
    if legend:
        ax.legend(loc="lower right", ncol=2, handlelength=2.6, columnspacing=1.2)
    if ylabel:
        ax.set_ylabel(ylabel)


def key_below(ax, handles=None, labels=None, ncol=2, x0=-0.02):
    """The key of a panel, under its own axis (below the age label)."""
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(x0, -0.33), ncol=ncol, handlelength=2.6,
              columnspacing=1.2, borderaxespad=0.0)


G_LS = {"mixw25d20": (0, (1, 1.2)), "mixw75d20": (0, (4, 1.2, 1, 1.2)), "mixw25d45": "-", "mixw75d45": (0, (7, 1.6)),
        "clock15": (0, (3, 1.5)), "lag15": (0, (3, 1.5)), "mix15": (0, (3, 1.5)), "clockDM45": "-"}   # S1 Fig g: one
                                                                                # colour and dash pattern for each line


def figS1(c):
    T1, T4, s = c.T1, c.T4, c.seeds
    below = float(c.D["clamp_below_pcw"])
    fig = new_fig(222)
    a45 = ["typ", "clock45", "lag45", "mix45", "dose45"]
    # a, b: sharpness by age
    ax = axmm(fig, 15, 8, 82, 27); letter(ax, "a")
    traj_axis(ax, T1, a45, s, "mean_selectivity", ylabel="Sharpness", legend=False)
    ax.set_title("45-week delay (severe)", loc="left")
    key_below(ax, ncol=5)
    for i, d in enumerate(x for x in c.D["delays"] if x != c.D["primary_delay"]):
        ax = axmm(fig, 113 + 40 * i, 8, 32, 27)
        if i == 0:
            letter(ax, "b", left=3)
        traj_axis(ax, T1, ["typ"] + [f"{r}{d}" for r in ("clock", "lag", "mix", "dose")], s, "mean_selectivity",
                  ticks=NARROW)
        ax.set_title(f"{d}-week delay", loc="left")
    # c, d, e: rates, E/I, gain and reversal potential (lines are means; no shading); one row, e's two axes together
    xs5 = (11.5, 47.5, 83.5, 119.5, 157)
    for i, (key, lab, t) in enumerate((("rateE", "Excitatory rate (Hz)", 8.0),
                                       ("rateI", "Inhibitory rate (Hz)", 15.0))):
        ax = axmm(fig, xs5[i], 53, 26, 25)
        if i == 0:
            letter(ax, "c")
        traj_axis(ax, T1, a45, s, key, shade_clamp=below, ylabel=lab, band=False, ticks=NARROW)
        hline(ax, t, f"{t:g} Hz", where="right")
    ax = axmm(fig, xs5[2], 53, 26, 25); letter(ax, "d")
    traj_axis(ax, T1, a45, s, "ei_ratio", ylabel="E/I conductance ratio", band=False, ticks=NARROW)
    ax = axmm(fig, xs5[3], 53, 26, 25); letter(ax, "e")
    traj_axis(ax, T1, a45, s, "plasticity_gain", ylabel="Plasticity gain", band=False, ticks=NARROW)
    ax = axmm(fig, xs5[4], 53, 26, 25)
    traj_axis(ax, T1, a45, s, "E_gaba", ylabel="GABA reversal (mV)", band=False, ticks=NARROW)
    # f: clamped arms and their unclamped partners; the key is under the panel
    ax = axmm(fig, 15, 91, 78, 27); letter(ax, "f")
    pairs = ["typ", "clock45", "lag45", "mix45", "dose45", "splitDT45"]
    sty = {}
    for a in pairs:
        colr = color_of(a) if a != "splitDT45" else SPLIT
        sty[a], sty[a + "_cl"] = (colr, "-"), (colr, (0, (3, 1.5)))
    traj_axis(ax, T1, [x for a in pairs for x in (a, a + "_cl")], s, "mean_selectivity", styles=sty, ylabel="Sharpness")
    hs = [Line2D([], [], color=sty[a][0], lw=0.9) for a in pairs]
    hs += [Line2D([], [], color=INK, lw=0.9), Line2D([], [], color=INK, lw=0.9, ls=(0, (3, 1.5)))]
    key_below(ax, hs, [nice(a) for a in pairs] + ["unclamped (solid)", "clamped (dashed)"], ncol=2)
    # g: additions of run 1; the key is under the panel
    ax = axmm(fig, 108, 91, 77, 27); letter(ax, "g")
    add1 = [x for k in c.D["additions_enabled"] for x in c.D["addition_arms"][k]]
    st = {a: (color_of(a), G_LS.get(a, "-")) for a in add1}
    traj_axis(ax, T1, add1, s, "mean_selectivity", styles=st, ylabel="Sharpness")
    ax.set_title("Additions in run 1", loc="left")
    ax.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(-0.16, -0.33), ncol=2,
              handlelength=2.2, columnspacing=1.0, borderaxespad=0.0)
    # h: additions of run 4, one small multiple each
    import exp70s_secondary_reading as Y
    variant_titles = {"V1a": "Homeostatic rules\nat half speed", "V1b": "Homeostatic rules\nat twice the speed",
                      "V2": "Twice the bouts\nat half gain", "V3": "A network\ntwice the size",
                      "V4": "A log-spaced\nage grid"}
    groups = [("Lifelong KCC2\nreduction (dashed)", ["typ", "kcc2low"]),
              ("Single-nucleus\nKCC2 timing", ["H_typ", "H_clock", "H_lag", "H_dose"])]
    groups += [(variant_titles[v], [f"{v}_typ", f"{v}_clock45", f"{v}_lag45", f"{v}_dose45"])
               for v in ("V1a", "V1b", "V2", "V3", "V4")]
    groups += [("Clamp settling bouts:\nhalf; twice (dashed)", ["typ_clK05", "clock45_clK05", "typ_clK2",
                                                             "clock45_clK2"]),
               ("Cap of −50.5 mV on\nGABA reversal", ["clock45_cap", "lag45_cap", "dose45_cap"])]
    T4typ = dict(T4); T4typ["typ"] = T1["typ"]       # A3 is read against the typical network of run 1
    dashed = {"kcc2low", "typ_clK2", "clock45_clK2"}
    first = None
    for i, (g, arms) in enumerate(groups):
        ax = axmm(fig, 15 + 35 * (i % 5), 151 + 39 * (i // 5), 27, 22)
        st = {a: (color_of(a), (0, (3, 1.5)) if a in dashed else arm_ls(a)) for a in arms}
        traj_axis(ax, T4typ, arms, s, "mean_selectivity", styles=st, ticks=NARROW)
        ax.set_title(g, loc="left", linespacing=1.1)
        if i % 5 == 0:
            ax.set_ylabel("Sharpness")
        first = first or ax
    letter(first, "h", left=3)
    kax = axmm(fig, 15 + 35 * 4, 190, 27, 22); kax.set_axis_off()
    for k, r in enumerate(("typ", "clock", "lag", "mix", "dose")):
        kax.plot([0.0, 0.2], [0.95 - k * 0.2] * 2, color=COL[r], lw=1.2, ls=ARM_LS.get(r, "-"),
                 transform=kax.transAxes)
        kax.text(0.25, 0.95 - k * 0.2, {"typ": "typical", "clock": "age-locked", "lag": "onset-locked",
                                        "mix": "half-and-half", "dose": "matched plasticity"}[r],
                 transform=kax.transAxes, va="center")
    return fig


# ----------------------------------------------------------------------------------------------------------------- #
# Supplementary Fig. S2: decoding read-outs and the input ceiling
# ----------------------------------------------------------------------------------------------------------------- #
def _dec_worker(args):
    import exp70_reading as RD
    s, path, arms = args
    out = {}
    with np.load(path) as raw:
        for a in arms:
            Xm, y = raw[f"{a}__st50_resp"].T.astype(float), raw[f"{a}__st50_order"].astype(int)
            out[a] = (RD.decode_cv(Xm, y, s), RD.adjacent_dprime(Xm, y, s))
    return s, out


def decoding_seeds(c, workers):
    import exp70_reading as RD
    arms = list(c.D["decode_arms"])
    jobs = [(s, c.raw(s), arms) for s in c.seeds]
    with mp.get_context("fork").Pool(max(1, min(workers, len(jobs)))) as pool:
        got = dict(pool.map(_dec_worker, jobs, chunksize=1))
    acc = {a: np.array([got[s][a][0] for s in c.seeds]) for a in arms}
    dpr = {a: np.array([got[s][a][1] for s in c.seeds]) for a in arms}
    for a in arms:
        for name, v in (("accuracy", acc[a]), ("dprime", dpr[a])):
            if not close(float(RD.mean_(v[None])[0]), get(c.R, f"test3.{name}.{a}.point")):
                stop(f"Supplementary Fig. S2: per-seed {name} of {a} recomputed from the raw arrays does not average "
                     "to the reading's value")
    return acc, dpr


def figS2(c, workers=10):
    import exp70_reading as RD
    t3, v3 = c.R["test3"], c.R["verdicts"]["test3"]
    acc, dpr = decoding_seeds(c, workers)
    arms = list(c.D["decode_arms"])
    labs = [DEC.get(a, a) for a in arms]
    fig = new_fig(113)
    ax = axmm(fig, 18, 6, 80, 34); letter(ax, "a")
    rg = v3["decoding"].get("accuracy_range") or [None, None]
    if None not in rg:
        ax.axhspan(rg[0], rg[1], color=STRIP, lw=0, zorder=0)
    hline(ax, RD.CHANCE, "chance"); hline(ax, t3["input_ceiling_posted"]["accuracy_mean"], "input ceiling")
    for i, a in enumerate(arms):
        strip(ax, i, list(acc[a]), color_of(a), width=0.5, seed=80 + i)
    ax.set_xticks(range(len(arms)), labs); rot(ax)
    ax.set_ylabel("Single-trial accuracy\n(50-ms trials, 16 stimuli)")
    axa, axb = axmm(fig, 133, 6, 20, 34), axmm(fig, 167, 6, 18, 34); letter(axa, "b")
    sd = c.IC.get("seeds") or list(range(1, len(c.IC["accuracy_per_seed"]) + 1))
    axa.plot(sd, c.IC["accuracy_per_seed"], "o", ms=2.6, color=INK)
    axa.axhline(c.IC["accuracy_mean"], color=INK2, lw=0.6, ls=(0, (3, 2)))
    axa.set_xlabel("Network"); axa.set_ylabel("Input accuracy")
    axb.plot(sd, c.IC["dprime_per_seed"], "s", ms=2.6, color=INK)
    axb.axhline(c.IC["dprime_mean"], color=INK2, lw=0.6, ls=(0, (3, 2)))
    axb.set_xlabel("Network"); axb.set_ylabel("Input d′")
    ax = axmm(fig, 18, 61, 80, 34); letter(ax, "c")
    ax.axhspan(*RD.DPRIME_RANGE, color=STRIP, lw=0, zorder=0)
    for i, a in enumerate(arms):
        strip(ax, i, list(dpr[a] / t3["input_ceiling_posted"]["dprime_mean"]), color_of(a), width=0.5, seed=90 + i)
    ax.set_xticks(range(len(arms)), labs); rot(ax)
    ax.set_ylabel("d′ as a share\nof the input d′")
    axa, axb = axmm(fig, 118, 61, 32, 34), axmm(fig, 169, 61, 16, 34); letter(axa, "d")
    la = list(c.D["long_decode_arms"])
    pi_column(axa, [DEC[x] for x in la],
              [get(t3, f"secondary_200ms.accuracy.{x}") for x in la], colors=[color_of(x) for x in la])
    hline(axa, RD.CHANCE, "chance", where="right")
    axa.set_ylabel("Accuracy, 200-ms trials")
    pi_column(axb, ["loss,\nage-locked"], [get(t3, "secondary_200ms.delta_clock45")], colors=[INK])
    hline(axb, 0.0, ls="-", color=LINE)
    return fig


# ----------------------------------------------------------------------------------------------------------------- #
# Supplementary Fig. S3: linear Fisher information (exploratory)
# ----------------------------------------------------------------------------------------------------------------- #
def figS3(c):
    import exp70_reading as RD
    fz = c.R["test3"]["secondary_fisher_deg2"]
    arms = list(c.D["decode_arms"])
    labs = [DEC.get(a, a) for a in arms]
    fig = new_fig(66)
    axs = [axmm(fig, 19 + 58.5 * j, 7, 49, 40) for j in range(3)]
    for j, (ax, n) in enumerate(zip(axs, RD.FISHER_N_CELLS)):
        miss = 0
        for i, a in enumerate(arms):
            miss += strip(ax, i, fz[a][str(n)], color_of(a), width=0.5, seed=100 + 10 * j + i)
        ax.set_xticks(range(len(arms)), labs); rot(ax)
        ax.set_title(f"{n} cells" + (f" ({miss} missing)" if miss else ""), loc="left")
        letter(ax, "abc"[j])
    axs[0].set_ylabel("Linear Fisher information\n(deg$^{-2}$)")
    return fig


# ----------------------------------------------------------------------------------------------------------------- #
# Supplementary Fig. S4: the clamp pilot (drawn before the run)
# ----------------------------------------------------------------------------------------------------------------- #
def figS4(c):
    P = c.pilot
    ladder, arms = P["ladder"], P["arms"]
    tol = 0.25
    fig = new_fig(92)
    axs = np.array([[axmm(fig, 15 + 58.5 * j, 13 + 36 * i, 53, 32) for j in range(len(ladder))] for i in range(2)])
    for j, K in enumerate(ladder):
        for i, (key, t) in enumerate((("rateE", 8.0), ("rateI", 15.0))):
            ax = axs[i, j]
            ax.axhspan(t * (1 - tol), t * (1 + tol), color=STRIP, lw=0, zorder=0)
            ax.axhline(t, color=LINE, lw=0.6, zorder=1)
            for r in P["records"]:
                if r["K"] == K:
                    ax.plot(r["pcw"], r[key], color=color_of(r["arm"]), lw=0.6, ls=arm_ls(r["arm"]), zorder=2)
            if j == 0:
                ax.set_ylabel(("Excitatory" if i == 0 else "Inhibitory") + " rate (Hz)")
            if i == 1:
                ax.set_xlabel("Age (pcw)")
            else:
                ax.tick_params(labelbottom=False)
        axs[i, j].set_xlim(axs[0, j].get_xlim())
        axs[0, j].set_title(f"{K} settling bouts", loc="left")
    for k, a in enumerate(arms):
        axs[0, 0].plot([], [], color=color_of(a), lw=1.0, ls=arm_ls(a), label=nice(a))
    fig.legend(loc="upper center", ncol=len(arms), bbox_to_anchor=(0.5, 1.0), handlelength=2.8)
    return fig


FIGS = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "6": fig6, "7": fig7, "S1": figS1, "S2": figS2,
        "S3": figS3, "S4": figS4, "S7": figS7}


# ----------------------------------------------------------------------------------------------------------------- #
# output
# ----------------------------------------------------------------------------------------------------------------- #
def save_pdf(fig, path, title):
    """One vector PDF, written in one pass; the title is the figure's label and nothing else is recorded."""
    fig.savefig(path, format="pdf", metadata={"Title": title, "Creator": None, "Producer": None,
                                              "CreationDate": None})
    return path
