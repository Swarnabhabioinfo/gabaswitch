"""Figures of experiment 70: main Figures 1-7 and Supplementary Figs S1-S4 of MANUSCRIPT_SREP.md and
SUPPLEMENTARY_INFORMATION_SREP.md.

Each figure is drawn only from the files named in its FIGURE SPEC comment in the templates; no number is typed in by hand.
Figure 1 (archived exp45 results and the schedule code) and Supplementary Fig. S4 (the clamp pilot posted with the
registration) can be drawn before the run. The other figures need the run's outputs and the two reading files.

The script computes no new decision quantity. Two kinds of value are recomputed, each with a check:
  - per-seed values that the reading file does not store (identity in Fig. 4a; decoding accuracy and d' in Supplementary
    Fig. S2) are recomputed with the reading's own functions (analysis/exp70_reading.py), and the script stops unless
    their means equal the reading file's values;
  - the four Fig. 6 intervals of run-4 shares that no reading file holds (V4_F_lag45, V4_F_dose45, H_F_lag, H_F_dose)
    come from the reading's paired percentile bootstrap with streams named "fig6_<quantity>", and the script stops
    unless their points equal N1.observed in the secondary reading.
Checks before drawing (any failure stops the script): the run files share one beacon value and one seed list; the
secondary reading was computed from these reading and run files (SHA-256); the reading has a verdict. No input may be
marked SYNTHETIC unless --synthetic is given; with --synthetic every run file must be marked SYNTHETIC, every page is
stamped "SYNTHETIC TEST DATA - NOT A RESULT", and the output may not go to figures/.

Usage
  python3 tools/make_figures_exp70.py                  all figures, from results/ into figures/exp70/
  python3 tools/make_figures_exp70.py --only 1,S4      the two figures that can be drawn before the run
  python3 tools/make_figures_exp70.py --results DIR --out DIR --synthetic      code test (tools/test_make_figures_exp70.py)
Outputs: Fig1 ... Fig7 and FigS1 ... FigS4, each as .pdf and .eps (vector) and .png (300 dpi), and FIGURES_MANIFEST.json
(SHA-256 of the script, every input and every output). Files are reproducible byte for byte for the same inputs.
Style (Scientific Reports): one sans-serif typeface at one size (7 pt) in every figure, white background, vector files,
180 mm wide. Colours mark the closure rules only (clock, lag, mix, dose; checked for colour-vision deficiency) and every
coloured group is also named on an axis or in a legend. Labels say "typical" and "45-week delay (severe)", never a
diagnostic label.
"""
from __future__ import annotations
import argparse, hashlib, json, multiprocessing as mp, os, subprocess, sys, textwrap, warnings
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "analysis"), os.path.join(ROOT, "experiments")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")          # fixed dates inside the PDF and EPS files
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullLocator

RESULTS = os.path.join(ROOT, "results")
OUT_DEFAULT = os.path.join(ROOT, "figures", "exp70")
BANK = os.path.join(ROOT, "results", "exp45_multiseed_bank.json")        # archived; always read from the repository
PRE_RUN = ("1", "S4")
ORDER = ("1", "2", "3", "4", "5", "6", "7", "S1", "S2", "S3", "S4")
MM = 1 / 25.4
WIDTH = 180 * MM
FS = 7
INK, INK2, MUTED, LINE = "#0b0b0b", "#52514e", "#8a8984", "#b8b7b2"
FILL = {"C": "#f5f4f1", "B": "#ebeae6", "A": "#dfded9"}                 # the F bands, neutral steps
STRIP = "#ebeae6"
NOT_USED = "#c4c3be"
COL = {"typ": "#52514e", "clock": "#2a78d6", "lag": "#eb6834", "mix": "#1baf7a", "dose": "#eda100", "other": "#0b0b0b"}
RULE_WORD = {"clock": "clock (age-locked)", "lag": "lag (onset-locked)", "mix": "mix (half and half)",
             "dose": "dose (typical gain, delayed chloride)"}
STAMP = "SYNTHETIC TEST DATA - NOT A RESULT"
TOL = 1e-9

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
    "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "legend.fontsize": FS, "figure.titlesize": FS, "axes.titlepad": 3, "axes.labelpad": 2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK, "lines.linewidth": 1.0, "legend.frameon": False,
    "legend.handlelength": 1.4, "legend.borderaxespad": 0.2, "legend.labelspacing": 0.25,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.facecolor": "white", "axes.facecolor": "white",
    "mathtext.default": "regular"})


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


def letter(ax, s, dx=0.0):
    ax.text(-0.02 + dx, 1.0, s, transform=ax.transAxes, fontweight="bold", ha="right", va="bottom")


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
                ax.text(i, 1.0, s, transform=ax.get_xaxis_transform(), ha="center", va="bottom", color=MUTED)


def f_bands(ax, horizontal=False, labels=True):
    """Band C below 1/3, Band B from 1/3 to 2/3, Band A above 2/3 (shaded on the F axis)."""
    for lo, hi, b in ((-50, 1 / 3, "C"), (1 / 3, 2 / 3, "B"), (2 / 3, 50, "A")):
        (ax.axvspan if horizontal else ax.axhspan)(lo, hi, color=FILL[b], lw=0, zorder=0)
    for t in (1 / 3, 2 / 3):
        (ax.axvline if horizontal else ax.axhline)(t, color=LINE, lw=0.6, zorder=1)
    if labels:
        for y, b in ((1 / 6, "C"), (0.5, "B"), (5 / 6, "A")):
            if horizontal:
                ax.text(y, 1.0, f"Band {b}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", color=INK2)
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


DEC = {"typ": "typical", "clock45": "clock", "lag45": "lag", "mix45": "mix", "dose45": "dose", "typ_rd1": "re-dev. 1",
       "typ_rd2": "re-dev. 2"}


def nice(a):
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
                                transform=ax.transAxes))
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
    fig = plt.figure(figsize=(WIDTH, 112 * MM))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.05, 1, 1], height_ratios=[1, 1.05], hspace=0.42, wspace=0.5,
                  left=0.075, right=0.985, top=0.93, bottom=0.075)
    # a: the network (no data)
    ax = fig.add_subplot(gs[0, 0]); ax.set_axis_off(); letter(ax, "a", 0.03)
    box(ax, 0.00, 0.42, 0.32, 0.30, "32 input\nchannels\n(16 stimulus\nfeatures)")
    box(ax, 0.58, 0.64, 0.42, 0.22, "400 excitatory\nneurons")
    box(ax, 0.58, 0.24, 0.42, 0.22, "100 inhibitory\nneurons (GABA)")
    arrow(ax, (0.32, 0.62), (0.58, 0.76), "feedforward synapses:\nSTDP × plasticity gain", tx=(0.36, 0.93))
    arrow(ax, (0.32, 0.52), (0.58, 0.35))
    arrow(ax, (0.79, 0.64), (0.79, 0.46), both=True)
    ax.text(0.81, 0.55, "recurrent", transform=ax.transAxes, ha="left", va="center", color=INK2)
    ax.text(0.5, 0.0, "Two homeostats hold firing rates near target:\none moves spike thresholds,\none scales "
            "feedforward weights", transform=ax.transAxes, ha="center", va="bottom", color=INK2, linespacing=1.2)
    # b: schedules
    ages = np.geomspace(8.0, 500.0, 500)
    def states(arm):
        d, fn, _, _ = E.arm_spec(arm)
        f = fn if fn is not None else E.schedule(d).state_at
        return [f(float(t)) for t in ages]
    sub = GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[0, 1:], hspace=0.12, width_ratios=[1, 0.44], wspace=0.04)
    axE, axG = fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[1, 0])
    legE, legG = fig.add_subplot(sub[0, 1]), fig.add_subplot(sub[1, 1])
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
    axE.text(8.6, 0.04, "clamp window\n(below 46 pcw)", transform=axE.get_xaxis_transform(), ha="left", va="bottom",
             color=INK2, linespacing=1.1)
    for o, s in ((on_t, "typical\nonset"), (on_d, "delayed\nonset")):
        axE.text(o, 1.0, s, transform=axE.get_xaxis_transform(), ha="center", va="bottom", color=INK2,
                 linespacing=1.0)
    axG.plot(ages, [s.plasticity_gain for s in st["typ"]], color=COL["typ"], lw=1.8, label="typical")
    for a in ("clock45", "lag45", "mix45", "dose45"):
        axG.plot(ages, [s.plasticity_gain for s in st[a]], color=color_of(a),
                 label=RULE_WORD[rule_of(a)].replace(" (typical gain, ", "\n(typical gain, \n").replace(", \n", ",\n"),
                 ls=(0, (3, 1.5)) if a == "dose45" else "-")
    axG.set_ylabel("Plasticity gain")
    axG.set_xlabel("Age (post-conception weeks, log scale)")
    legE.legend(*axE.get_legend_handles_labels(), loc="center left")
    legG.legend(*axG.get_legend_handles_labels(), loc="center left")
    letter(axE, "b")
    # c: archived adult ratios
    ax = fig.add_subplot(gs[1, 0]); letter(ax, "c")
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
    ax.set_ylim(0.0, 1.25)
    ax.set_ylabel(f"Adult value, delayed\nover typical ({len(B['headline']['bank_seeds'])} seeds)")
    # d: archived excitatory rate by age
    ax = fig.add_subplot(gs[1, 1]); letter(ax, "d")
    tr = B["trajectories"]; pcw = np.array(tr["pcw"], float)
    ax.axvspan(min(pcw.min(), 8.0), clamp_below, color=STRIP, lw=0, zorder=0)
    for k, colr, lab, ls, bt in (("delay0", COL["typ"], "typical", "-", 0.16),
                                 ("delay45", INK, "45-week delay (severe)", (0, (4, 1.5)), 0.32)):
        m, sd = np.array(tr[k]["rateE"]["mean"], float), np.array(tr[k]["rateE"]["sd"], float)
        band_traj(ax, pcw, m, sd, colr, lab, ls=ls, floor=0.0, band=bt)
    hline(ax, 8.0, "8 Hz")
    logx(ax, (20, 40, 100, 200, 500), (pcw.min(), pcw.max()))
    ax.set_xlabel("Age (pcw, log scale)")
    ax.set_ylabel("Excitatory rate (Hz),\nmean ± s.d. over seeds")
    ax.legend(loc="upper right")
    # e: design and order of reading
    ax = fig.add_subplot(gs[1, 2]); ax.set_axis_off(); letter(ax, "e", 0.03)
    steps = (("K7: reproduction checks", 0.84), ("Test 2: prenatal clamp\nkill criterion K4", 0.63),
             ("Test 1: closure rule\nK1; Bands A, B, C", 0.42), ("Test 3: identity and decoding\nK2, K3", 0.21))
    for i, (t, y) in enumerate(steps):
        box(ax, 0.06, y, 0.88, 0.15, t)
        if i:
            arrow(ax, (0.5, y + 0.21), (0.5, y + 0.15))
    xs = [0.02 + i * 0.196 + 0.085 for i in range(5)]
    ax.plot([0.5, 0.5], [0.21, 0.165], color=INK2, lw=0.7, transform=ax.transAxes)
    ax.plot([xs[0], xs[-1]], [0.165, 0.165], color=INK2, lw=0.7, transform=ax.transAxes)
    for i, s in enumerate(("S1", "S2a", "S2b", "S3", "S4")):
        arrow(ax, (xs[i], 0.165), (xs[i], 0.12))
        box(ax, 0.02 + i * 0.196, 0.0, 0.17, 0.12, s, fc=STRIP, bold=True)
    ax.text(0.5, 1.04, "verdicts read in this order", transform=ax.transAxes, ha="center", va="bottom", color=INK2)
    return fig


# ----------------------------------------------------------------------------------------------------------------- #
# Figure 2: Test 1, closure rule, with additions A1 and A2
# ----------------------------------------------------------------------------------------------------------------- #
def fig2(c):
    R, S, t1 = c.R, c.S, c.R["test1"]
    fig = plt.figure(figsize=(WIDTH, 124 * MM))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[0.85, 1.0, 1.55], hspace=0.62, wspace=0.42, left=0.085, right=0.965,
                  top=0.94, bottom=0.11)
    # a: adult sharpness per seed
    ax = fig.add_subplot(gs[0, :2]); letter(ax, "a")
    rules = ("clock", "lag", "mix", "dose")
    ticks, labs = [0], ["typical"]
    strip(ax, 0, per_seed(c.T1, "typ", c.seeds), COL["typ"], seed=0)
    for di, d in enumerate(c.D["delays"]):
        base = 1.6 + di * 4.7
        for k, r in enumerate(rules):
            x = base + k
            strip(ax, x, per_seed(c.T1, f"{r}{d}", c.seeds), COL[r], seed=10 * di + k + 1)
            ticks.append(x); labs.append(r)
        ax.text(base + 1.5, -0.13, f"{d}-week delay" + (" (severe)" if d == c.D["primary_delay"] else ""),
                transform=ax.get_xaxis_transform(), ha="center", va="top", color=INK)
    ax.set_xticks(ticks, labs)
    ax.set_xlim(-0.7, ticks[-1] + 0.7)
    ax.set_ylabel(f"Adult sharpness\n({len(c.seeds)} seeds; bar = mean)")
    # b: F with bands
    ax = fig.add_subplot(gs[0, 2]); letter(ax, "b")
    names = ["F_lag20", "F_lag45", "F_lag60", "F_mix20", "F_mix45", "F_mix60", "F_cl", "F_mix_cl"]
    labels = ["lag 20", "lag 45", "lag 60", "mix 20", "mix 45", "mix 60", "lag 45 clamped", "mix 45 clamped"]
    qs = [t1.get(n) for n in names]
    f_bands(ax)
    greyed = (6, 7) if not c.clamp_valid else ()
    pi_column(ax, labels, qs, colors=[COL["lag"]] * 3 + [COL["mix"]] * 3 + [COL["lag"], COL["mix"]], greyed=greyed,
              hollow=(6, 7))
    if greyed:
        ax.text(6.5, 0.02, "not used\n(clamp invalid)", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                color=MUTED)
    f_limits(ax, [v for q in qs for v in ivl(q)])
    ax.set_ylabel("F, share of the clock\ndeficit that survives")
    rot(ax)
    # c: deficits on their own axis
    ax = fig.add_subplot(gs[1, 0]); letter(ax, "c")
    names = ["D_M20", "D_M45", "D_M60"] + (["D_M_cl"] if c.clamp_valid else []) + ["R"]
    labels = ["dose 20", "dose 45", "dose 60"] + (["dose 45 clamped"] if c.clamp_valid else []) + ["R"]
    margin_strip(ax)
    pi_column(ax, labels, [t1.get(n) for n in names], colors=[COL["dose"]] * (len(names) - 1) + [INK],
              ninety=(len(names) - 1,), hollow=(3,) if c.clamp_valid else ())
    ax.set_ylabel("Deficit (share of\ntypical sharpness)")
    rot(ax)
    # d: A1
    ax = fig.add_subplot(gs[1, 1]); letter(ax, "d")
    if get(S, "A1.available") is True:
        ws = (0.0, 0.25, 0.5, 0.75)
        for d, colr, dx in ((45, INK, -0.012), (20, MUTED, 0.012)):
            qs = [t1.get(f"F_lag{d}"), t1.get(f"F_mixw25d{d}"), t1.get(f"F_mix{d}"), t1.get(f"F_mixw75d{d}")]
            pts = []
            for w, q in zip(ws, qs):
                draw_pi(ax, w + dx, q, color=colr, missing=False)
                pts.append(ivl(q)[0])
            ok = [(w + dx, p) for w, p in zip(ws, pts) if p is not None]
            ax.plot([w for w, _ in ok] + [1.0 + dx], [p for _, p in ok] + [1.0], color=colr, lw=0.7,
                    label=f"{d}-week delay", zorder=2)
            ax.plot(1.0 + dx, 1.0, "o", ms=3.6, mfc="white", mec=colr, mew=0.9, zorder=4)
        p, lo, hi = ivl(get(S, "A1.w_star45"))
        if p is not None:
            if lo is not None and hi is not None:
                ax.axvspan(lo, hi, color=STRIP, lw=0, zorder=0)
            ax.axvline(p, color=INK2, lw=0.6, zorder=1)
            ax.annotate("w*(45)", (p, 0.02), xycoords=ax.get_xaxis_transform(), xytext=(2, 0),
                        textcoords="offset points", ha="left", va="bottom", color=INK2)
        hline(ax, 1 / 3, "1/3")
        ax.set_xlim(-0.06, 1.06)
        ax.set_xticks((0, 0.25, 0.5, 0.75, 1.0), ("0\nlag", "0.25", "0.5\nmix", "0.75", "1\nclock"))
        ax.legend(loc="lower right")
        ax.set_xlabel("Age-locked weight w")
        ax.set_ylabel("F(delay, w)")
    else:
        ax.set_axis_off(); note(ax, "Addition A1 not available")
    # e: A2, three small axes
    sub = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, 2], wspace=0.95, width_ratios=[1, 1, 1])
    axa, axb, axc = (fig.add_subplot(sub[i]) for i in range(3))
    letter(axa, "e")
    if get(S, "A2.available") is True:
        margin_strip(axa, label=False)
        pi_column(axa, ["D15", "R15", "T_DM"], [get(S, "A2.D15"), get(S, "A2.R15"), get(S, "A2.T_DM")],
                  colors=[COL["clock"], INK, COL["clock"]], ninety=(1, 2))
        axa.set_ylabel("Deficit")
        f_bands(axb, labels=False)
        qs = [get(S, "A2.F15_lag"), get(S, "A2.F15_mix"), get(S, "A2.F_DM")]
        pi_column(axb, ["F15\nlag", "F15\nmix", "F_DM"], qs, colors=[COL["lag"], COL["mix"], COL["clock"]])
        f_limits(axb, [v for q in qs for v in ivl(q)])
        axb.set_ylabel("Share")
        for i, a in enumerate(("typ", "clock45", "clockDM45")):
            p, lo, hi = ivl(get(S, f"A2.saturation.{a}"))
            if p is not None:
                axc.bar(i, p, width=0.6, color=tint(color_of(a), 0.45), ec=color_of(a), lw=0.6)
                if lo is not None and hi is not None:
                    axc.plot([i, i], [lo, hi], color=INK, lw=0.8)
        axc.set_xticks(range(3), ["typ.", "clock", "dose-\nmatched"])
        axc.set_xlim(-0.6, 2.6)
        axc.set_ylabel("Share of weights\nat the upper bound")
    else:
        for axx in (axa, axb, axc):
            axx.set_axis_off()
        note(axb, "Addition A2 not available")
    return fig


# ----------------------------------------------------------------------------------------------------------------- #
# Figure 3: Test 2, the prenatal clamp, with additions N3 and N4
# ----------------------------------------------------------------------------------------------------------------- #
def fig3(c):
    import exp70_reading as RD
    R, S, t2 = c.R, c.S, c.R["test2"]
    fig = plt.figure(figsize=(WIDTH, 124 * MM))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.75, 0.55, 0.9], hspace=0.8, wspace=0.75, left=0.075,
                  right=0.945, top=0.93, bottom=0.17)
    # a: rates in the clamped arms below the clamp boundary
    sub = GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[0, 0], hspace=0.15, width_ratios=[1, 0.85], wspace=0.04)
    axE, axI, axL = fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[1, 0]), fig.add_subplot(sub[:, 1])
    axL.set_axis_off()
    letter(axE, "a")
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
            xx = x[sel] * (1 + 0.012 * (k - 1.5))
            mc = get(t2, f"manipulation_check.{a}") or {}
            sw, cf = mc.get("share_within"), mc.get("max_theta_clip_fraction")
            axx.errorbar(xx, m[sel], yerr=sd[sel], color=color_of(a), lw=0.8, marker="o", ms=2.2, capsize=0,
                         label=nice(a) + ("\nin band {:.2f}, at limit {:.2f}".format(sw, cf)
                                          if sw is not None and cf is not None else "\ncheck not available"))
        axx.set_ylabel(("Excitatory" if key == "rateE" else "Inhibitory") + "\nrate (Hz)")
    axE.tick_params(labelbottom=False)
    axI.set_xlabel("Age (pcw), plastic bouts below 46 pcw")
    axE.set_title("Registered check: " + ("passed" if c.clamp_valid else "failed"), loc="left")
    axL.legend(*axE.get_legend_handles_labels(), loc="center left", labelspacing=0.6)
    grey = not c.clamp_valid
    # b: F_clamp
    ax = fig.add_subplot(gs[0, 1]); letter(ax, "b")
    pi_column(ax, ["F_clamp"], [t2.get("F_clamp")], colors=[INK], greyed=(0,) if grey else ())
    hline(ax, RD.K4_F_MAX, "K4: 0.5")
    hline(ax, 0.0, ls="-", color=LINE)
    if grey:
        ax.set_title("not used\n(clamp invalid)", loc="left", color=MUTED)
    ax.set_ylabel("Share of the clock deficit\nleft with the clamp")
    # c: N3 next to the registered strength
    ax = fig.add_subplot(gs[0, 2]); letter(ax, "c")
    n3 = get(S, "N3") or {}
    if n3.get("applicable") and n3.get("available"):
        ks = get(c.R4, "K_star")
        qs = [get(n3, "K05.F_clamp"), t2.get("F_clamp"), get(n3, "K2.F_clamp")]
        val = [get(n3, "K05.clamp_valid"), c.clamp_valid, get(n3, "K2.clamp_valid")]
        labs = [f"{get(n3, 'K05.settle_bouts')} bouts", f"{ks} bouts\n(registered)", f"{get(n3, 'K2.settle_bouts')} bouts"]
        pi_column(ax, labs, qs, colors=[INK] * 3, greyed=tuple(i for i, v in enumerate(val) if v is not True),
                  sublabels=["valid" if v is True else "invalid" for v in val])
        hline(ax, RD.K4_F_MAX, "0.5")
        ax.set_ylabel("F_clamp")
    else:
        ax.set_axis_off()
        note(ax, "Addition N3 not applicable\n(the registered clamp\nwas invalid)" if n3.get("applicable") is False
             else "Addition N3 not available")
    # d: gate and chloride shares
    ax = fig.add_subplot(gs[1, 0:2]); letter(ax, "d")
    names = ["gate_share_off", "chloride_share_off", "interaction_off", "gate_share_on", "chloride_share_on",
             "interaction_on", "share_egaba45", "share_gcond45"]
    labels = ["gate, clamp off", "chloride, clamp off", "interaction, clamp off", "gate, clamp on",
              "chloride, clamp on", "interaction, clamp on", "reversal potential only", "conductance only"]
    hline(ax, 0.0, ls="-", color=LINE)
    pi_column(ax, labels, [t2.get(n) for n in names], colors=[INK] * 8, greyed=(3, 4, 5) if grey else (),
              hollow=(3, 4, 5))
    ax.set_ylabel("Share of the clock deficit")
    rot(ax, 25)
    # e: N4
    ax = fig.add_subplot(gs[1, 2]); letter(ax, "e")
    if get(S, "N4.available") is True:
        pi_column(ax, ["C_cap", "F_cap", "D_M_cap"], [get(S, "N4.C_cap"), get(S, "N4.F_cap"), get(S, "N4.D_M_cap")],
                  colors=[COL["clock"], COL["lag"], COL["dose"]])
        hline(ax, 0.5, "0.5")
        rot(ax)
        ax.set_ylabel("Value with immature\nGABA capped")
    else:
        ax.set_axis_off(); note(ax, "Addition N4\nnot available")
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
    fig = plt.figure(figsize=(WIDTH, 118 * MM))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.25, 1, 1.15], hspace=0.8, wspace=0.55, left=0.07, right=0.96,
                  top=0.94, bottom=0.13)
    # a: identity per seed
    ax = fig.add_subplot(gs[0, 0]); letter(ax, "a")
    I = identity_seeds(c)
    keys = ("r_probe", "r_dev", "r_del", "r_x", "r_crn")
    for i, k in enumerate(keys):
        strip(ax, i, list(I[k]), INK2, width=0.4, seed=40 + i, mean=False)
        draw_pi(ax, i + 0.33, t3["identity"][k], color=INK)
    ax.set_xticks(range(5), ["r_probe", "r_dev", "r_del", "r_x", "r_crn\n(descriptive)"])
    ax.set_ylabel("Map identity (r)")
    # b: 1 - r* with the percentile and BCa intervals
    ax = fig.add_subplot(gs[0, 1]); letter(ax, "b")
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
    ax = fig.add_subplot(gs[0, 2]); letter(ax, "c")
    mode = v3["decoding"].get("mode")
    arms = list(c.D["decode_arms"])
    labs = [DEC.get(a, a) for a in arms]
    if mode == "dprime":
        ic = t3["input_ceiling_posted"]["dprime_mean"]
        ax.axhspan(RD.DPRIME_RANGE[0] * ic, RD.DPRIME_RANGE[1] * ic, color=STRIP, lw=0, zorder=0)
        hline(ax, ic, "input d'", where="left")
        pi_column(ax, labs, [t3["dprime"].get(a) for a in arms], colors=[color_of(a) for a in arms])
        ax.set_ylabel("Adjacent-stimulus d'")
    else:
        rg = v3["decoding"].get("accuracy_range") or [None, None]
        if None not in rg:
            ax.axhspan(rg[0], rg[1], color=STRIP, lw=0, zorder=0)
        hline(ax, RD.CHANCE, "chance", where="left")
        hline(ax, t3["input_ceiling_posted"]["accuracy_mean"], "input ceiling", where="left")
        pi_column(ax, labs, [t3["accuracy"].get(a) for a in arms], colors=[color_of(a) for a in arms])
        ax.set_ylabel("Single-trial accuracy\n(50-ms trials)")
        if mode == "not testable":
            ax.set_title("decoding not testable", loc="left", color=MUTED)
    rot(ax)
    # d: decoding loss
    ax = fig.add_subplot(gs[1, 0]); letter(ax, "d")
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
    sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], wspace=0.9, width_ratios=[1.4, 0.8])
    axa, axb = fig.add_subplot(sub[0]), fig.add_subplot(sub[1]); letter(axa, "e")
    if c.k2_fired:
        for axx in (axa, axb):
            axx.set_axis_off()
        note(axa, "K2 fired, so placement\nwas not read")
    else:
        tr = t3["transfer"]
        pi_column(axa, ["typical\nto typical", "typical\nto delayed"],
                  [tr["ceiling_typ_rd1_to_typ_rd2"], tr["typ_rd1_to_clock45"]], colors=[COL["typ"], COL["clock"]])
        hline(axa, RD.CHANCE, "chance", where="left")
        axa.set_ylabel("Transfer accuracy")
        pi_column(axb, ["transfer\ncost"], [tr["transfer_cost"]], colors=[INK])
        hline(axb, RD.K3_DELTA_MIN, "0.10", where="right"); hline(axb, 0.0, ls="-", color=LINE)
    # f: Bono and Clopath
    sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 2], wspace=0.9, width_ratios=[1.4, 0.8])
    axa, axb = fig.add_subplot(sub[0]), fig.add_subplot(sub[1]); letter(axa, "f")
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
    fig = plt.figure(figsize=(WIDTH, 66 * MM))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[0.6, 1.6], wspace=0.3, left=0.08, right=0.88, top=0.84,
                  bottom=0.3)
    ax = fig.add_subplot(gs[0]); letter(ax, "a")
    meas = (("sharpness", 0.08), ("identity", 0.05), ("decoding", 0.10))
    for i, (m, t) in enumerate(meas):
        ok = get(ct, f"interpretable.{m}") is True
        draw_pi(ax, i, get(ct, f"denominators.{m}"), color=INK if ok else NOT_USED)
        ax.plot([i - 0.35, i + 0.35], [t, t], color=INK2, lw=0.7, ls=(0, (3, 2)))
        ax.text(i + 0.37, t, f"{t:.2f}", ha="left", va="center", color=INK2)
        if not ok:
            ax.text(i, 1.0, "too small", transform=ax.get_xaxis_transform(), ha="center", va="bottom", color=MUTED)
    hline(ax, 0.0, ls="-", color=LINE)
    ax.set_xticks(range(3), [m for m, _ in meas]); ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel("Denominator of recovery\n(reference minus frozen)")
    ax = fig.add_subplot(gs[1]); letter(ax, "b")
    groups = (("sharpness_recovery", "sharpness", "sharpness"), ("identity_recovery_redevelop", "identity vs\nre-development",
                                                                  "identity"),
              ("identity_recovery_reprobe", "identity vs\nre-probe", "identity"), ("decoding_recovery", "decoding",
                                                                                   "decoding"))
    marks = {"A1_rate_radial": "o", "A3_structure_matched": "s", "A5_oracle_target": "D"}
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
    hline(ax, 0.0, "0", ls="-", color=LINE); hline(ax, 1.0, "1 = full recovery")
    ax.set_xticks(range(4), [g[1] for g in groups]); ax.set_xlim(-0.6, 3.6)
    ax.set_ylabel("Recovery")
    leg = ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3)
    for h in leg.legend_handles:
        h.set_color(INK)
    cr, cp = ivl(ct.get("ceiling_redevelop_r"))[0], ivl(ct.get("ceiling_reprobe_r"))[0]
    fig.text(0.08, 0.02, "Identity ceilings: re-development r = " + (f"{cr:.3f}" if cr is not None else "n/a") +
             "; re-probe r = " + (f"{cp:.3f}" if cp is not None else "n/a") + ". Grey: denominator too small" +
             (" or K2 fired" if c.k2_fired else "") + "; not interpreted.", ha="left", va="bottom", color=INK2)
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


def fig6(c):
    R, S, N1 = c.R, c.S, c.S.get("N1") or {}
    fig = plt.figure(figsize=(WIDTH, 70 * MM))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.3, 0.75, 0.9], wspace=0.55, left=0.07, right=0.93, top=0.86,
                  bottom=0.17)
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
    ax = fig.add_subplot(gs[0]); letter(ax, "a")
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
        ax.plot([], [], m, ms=3.2, mec=ec, mfc=fcol, mew=0.8, ls="none", label=ACC_NAME[acc])
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, handletextpad=0.2, columnspacing=0.8)
    ax.set_xlabel("Observed value (95% interval)"); ax.set_ylabel("Forecast fixed before the run")
    ax.set_aspect("equal", adjustable="box")
    # b: mean absolute error per account
    ax = fig.add_subplot(gs[1]); letter(ax, "b")
    for i, acc in enumerate(("R", "C", "P")):
        mae = get(N1, f"accounts.{acc}.mae")
        if mae is not None:
            m, ec, fcol = ACC_STYLE[acc]
            if N1.get("scored") is not True:
                ec = NOT_USED
            ax.bar(i, mae, width=0.6, color=tint(ec, 0.25), ec=ec, lw=0.6)
    hline(ax, 0.10, "0.10")
    ax.set_xticks(range(3), ["R", "C", "P"]); ax.set_ylabel("Mean absolute error")
    if N1.get("scored") is True and N1.get("best"):
        ax.set_title(f"best: {N1['best']}, lowest error in\n{N1.get('best_share', 0):.0%} of resamples", loc="left")
    elif N1.get("scored") is True:
        ax.set_title("no account singled out", loc="left")
    else:
        ax.set_title("not scored (too few\nquantities available)", loc="left", color=MUTED)
    # c: F(45, lag) against the three forecasts
    ax = fig.add_subplot(gs[2]); letter(ax, "c")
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
        ax.text(1.0, f, f" {acc} {f:.2f}", transform=ax.get_yaxis_transform(), ha="left", va="center", color=ec)
    ax.set_xticks([0], ["observed\nF(45, lag)"]); ax.set_xlim(-0.8, 0.8)
    ax.set_ylabel("F(45, lag)")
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
    fig = plt.figure(figsize=(WIDTH, 92 * MM))
    gs = GridSpec(1, 5, figure=fig, width_ratios=[1.45, 0.62, 0.72, 0.72, 0.85], wspace=0.1, left=0.22,
                  right=0.985, top=0.86, bottom=0.2)
    axs = [fig.add_subplot(gs[i]) for i in (0, 2, 3, 4)]
    axT = fig.add_subplot(gs[1]); axT.set_axis_off(); axT.set_ylim(-0.7, n - 0.3)
    for i, ax in enumerate(axs):
        ax.set_ylim(-0.7, n - 0.3)
        ax.set_yticks(ys, [r[0] for r in rows] if i == 0 else [""] * n)
        if i:
            ax.tick_params(axis="y", length=0)
    # a: F with bands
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
        draw_pi(ax, y, r[1], color=INK if st in ("primary", "held", "n5") else INK2, vertical=False, hollow=hollow)
        lab = ("Band " + r[2] if r[2] in ("A", "B", "C") else (r[2] or ""))
        if st == "changed":
            lab += "\n(changed)"
        if hollow:
            lab += "\n(uninformative)"
        axT.text(0.04, y, lab, transform=axT.get_yaxis_transform(), ha="left", va="center", color=INK2,
                 linespacing=1.05)
        vals += list(ivl(r[1]))
    f_limits(ax, vals, horizontal=True)
    ax.set_xlabel("F, share of the clock deficit that survives")
    clause = get(S, "robustness.clause")
    if clause:
        fig.text(0.25, 0.02, textwrap.fill(clause + ".", 140), ha="left", va="bottom", color=INK2)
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
                draw_pi(ax, y, r[idx], color=INK if idx == 3 else COL["dose"], vertical=False)
        ax.set_xlabel(lab)
        ax.annotate("0.08", (0.08, 0.0), xycoords=ax.get_xaxis_transform(), xytext=(-2, 1),
                    textcoords="offset points", ha="right", va="bottom", color=INK2)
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
            ax.plot(p, y + dy, m, ms=3.0, mec=INK, mfc=f, mew=0.8)
    ax.plot([], [], "o", ms=3.0, mec=INK, mfc=INK, ls="none", label="excitatory rate")
    ax.plot([], [], "s", ms=3.0, mec=INK, mfc="white", ls="none", label="E/I conductance")
    ax.legend(loc="lower left", bbox_to_anchor=(0.1, 1.0), ncol=1)
    ax.set_xlabel("Delayed over typical (adult)")
    return fig


# ----------------------------------------------------------------------------------------------------------------- #
# Supplementary Fig. S1: development of every arm, age by age
# ----------------------------------------------------------------------------------------------------------------- #
def traj_axis(ax, T, arms, seeds, key, styles=None, shade_clamp=None, legend=False, ylabel=None, counts=True,
              band=True):
    pcw_last = None
    for a in arms:
        g = traj(T, a, seeds, key)
        if g is None:
            continue
        x, m, sd, n = g
        colr, ls = (styles or {}).get(a, (color_of(a), "-"))
        lab = nice(a) + (f" (n = {n} of {len(seeds)})" if counts and n < len(seeds) else "")
        band_traj(ax, x, m, sd, colr, lab, ls=ls, lw=0.9, shade=band, band=0.18)
        pcw_last = x
    if shade_clamp:
        ax.axvspan(18.0, shade_clamp, color=STRIP, lw=0, zorder=0)
    logx(ax, (20, 50, 100, 200, 500), (18.0, 520.0))
    if pcw_last is not None:
        adult_marks(ax, pcw_last)
    if legend:
        ax.legend(loc="best", ncol=1, handlelength=1.2)
    if ylabel:
        ax.set_ylabel(ylabel)


def side_legend(fig, spec, ax, title=None):
    lax = fig.add_subplot(spec); lax.set_axis_off()
    h, l = ax.get_legend_handles_labels()
    lax.legend(h, l, loc="center left", title=title, alignment="left", handlelength=1.6)
    return lax


def figS1(c):
    T1, T4, s = c.T1, c.T4, c.seeds
    below = float(c.D["clamp_below_pcw"])
    fig = plt.figure(figsize=(WIDTH, 238 * MM))
    gs = GridSpec(6, 4, figure=fig, hspace=0.62, wspace=0.5, left=0.075, right=0.985, top=0.965, bottom=0.035,
                  height_ratios=[1, 1, 1, 1, 0.9, 0.9])
    a45 = ["typ", "clock45", "lag45", "mix45", "dose45"]
    # a, b: sharpness by age
    ax = fig.add_subplot(gs[0, :2]); letter(ax, "a")
    traj_axis(ax, T1, a45, s, "mean_selectivity", ylabel="Sharpness", legend=True)
    ax.set_title("45-week delay (severe)", loc="left")
    for i, d in enumerate(x for x in c.D["delays"] if x != c.D["primary_delay"]):
        ax = fig.add_subplot(gs[0, 2 + i])
        if i == 0:
            letter(ax, "b")
        traj_axis(ax, T1, ["typ"] + [f"{r}{d}" for r in ("clock", "lag", "mix", "dose")], s, "mean_selectivity")
        ax.set_title(f"{d}-week delay", loc="left")
    # c, d, e: rates, E/I, gain and reversal potential (lines are means; no shading)
    for i, (key, lab, t) in enumerate((("rateE", "Excitatory rate (Hz)\ndashed: target 8 Hz", 8.0),
                                       ("rateI", "Inhibitory rate (Hz)\ndashed: target 15 Hz", 15.0))):
        ax = fig.add_subplot(gs[1, i])
        if i == 0:
            letter(ax, "c")
        traj_axis(ax, T1, a45, s, key, shade_clamp=below, ylabel=lab, band=False)
        hline(ax, t)
    ax = fig.add_subplot(gs[1, 2]); letter(ax, "d")
    traj_axis(ax, T1, a45, s, "ei_ratio", ylabel="E/I conductance ratio", band=False)
    ax = fig.add_subplot(gs[1, 3]); letter(ax, "e")
    traj_axis(ax, T1, a45, s, "plasticity_gain", ylabel="Plasticity gain", band=False)
    ax = fig.add_subplot(gs[2, 0])
    traj_axis(ax, T1, a45, s, "E_gaba", ylabel="GABA reversal (mV)", band=False)
    # f: clamped arms and their unclamped partners
    ax = fig.add_subplot(gs[2, 1:3]); letter(ax, "f")
    pairs = ["typ", "clock45", "lag45", "mix45", "dose45", "splitDT45"]
    sty = {}
    for a in pairs:
        colr = color_of(a) if a != "splitDT45" else INK
        sty[a], sty[a + "_cl"] = (colr, "-"), (colr, (0, (3, 1.5)))
    traj_axis(ax, T1, [x for a in pairs for x in (a, a + "_cl")], s, "mean_selectivity", styles=sty, ylabel="Sharpness")
    ax.set_title("clamped (dashed) and unclamped (solid)", loc="left")
    side_legend(fig, gs[2, 3], ax)
    # g: additions of run 1
    ax = fig.add_subplot(gs[3, 0:2]); letter(ax, "g")
    add1 = [x for k in c.D["additions_enabled"] for x in c.D["addition_arms"][k]]
    st = {a: (color_of(a), "-" if "d45" in a or a.endswith("DM45") else (0, (3, 1.5))) for a in add1}
    traj_axis(ax, T1, add1, s, "mean_selectivity", styles=st, ylabel="Sharpness")
    ax.set_title("A1 and A2 (run 1)", loc="left")
    side_legend(fig, gs[3, 2], ax)
    nax = fig.add_subplot(gs[3, 3]); nax.set_axis_off()
    nax.text(0.02, 0.5, "Lines: means over seeds.\nShading in a, b, f, g, h:\n± s.d. Ticks on top: the\n"
             "last three ages, whose\nmean is the adult value.\nGrey ages in c: below\n46 pcw.",
             transform=nax.transAxes, va="center", color=INK2, linespacing=1.25)
    # h: additions of run 4, one small multiple each
    import exp70s_secondary_reading as Y
    groups = [("A3, lifelong KCC2\nreduction (dashed)", ["typ", "kcc2low"]),
              ("A4\nsingle-nucleus timing", ["H_typ", "H_clock", "H_lag", "H_dose"])]
    groups += [(f"{v}\n{Y.PLAIN_NAMES[v]}", [f"{v}_typ", f"{v}_clock45", f"{v}_lag45", f"{v}_dose45"])
               for v in ("V1a", "V1b", "V2", "V3", "V4")]
    groups += [("N3, clamp strength\n(dashed: double)", ["typ_clK05", "clock45_clK05", "typ_clK2", "clock45_clK2"]),
               ("N4\nsubthreshold cap", ["clock45_cap", "lag45_cap", "dose45_cap"])]
    T4typ = dict(T4); T4typ["typ"] = T1["typ"]       # A3 is read against the typical network of run 1
    dashed = {"kcc2low", "typ_clK2", "clock45_clK2"}
    sub = GridSpecFromSubplotSpec(2, 5, subplot_spec=gs[4:, :], hspace=0.95, wspace=0.42)
    first = None
    for i, (g, arms) in enumerate(groups):
        ax = fig.add_subplot(sub[i // 5, i % 5])
        st = {a: (color_of(a), (0, (3, 1.5)) if a in dashed else "-") for a in arms}
        traj_axis(ax, T4typ, arms, s, "mean_selectivity", styles=st)
        ax.set_title(g, loc="left", linespacing=1.1)
        if i % 5 == 0:
            ax.set_ylabel("Sharpness")
        first = first or ax
    letter(first, "h")
    kax = fig.add_subplot(sub[1, 4]); kax.set_axis_off()
    for k, r in enumerate(("typ", "clock", "lag", "mix", "dose")):
        kax.plot([0.02, 0.2], [0.95 - k * 0.15] * 2, color=COL[r], lw=1.2, transform=kax.transAxes)
        kax.text(0.25, 0.95 - k * 0.15, "typical" if r == "typ" else r, transform=kax.transAxes, va="center")
    kax.text(0.02, 0.0, "colours in h:\nthe closure rule", transform=kax.transAxes, va="bottom", color=INK2)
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
    fig = plt.figure(figsize=(WIDTH, 112 * MM))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.4, 1], hspace=0.75, wspace=0.4, left=0.08, right=0.95, top=0.93,
                  bottom=0.14)
    ax = fig.add_subplot(gs[0, 0]); letter(ax, "a")
    rg = v3["decoding"].get("accuracy_range") or [None, None]
    if None not in rg:
        ax.axhspan(rg[0], rg[1], color=STRIP, lw=0, zorder=0)
    hline(ax, RD.CHANCE, "chance"); hline(ax, t3["input_ceiling_posted"]["accuracy_mean"], "input")
    for i, a in enumerate(arms):
        strip(ax, i, list(acc[a]), color_of(a), width=0.5, seed=80 + i)
    ax.set_xticks(range(len(arms)), labs); rot(ax)
    ax.set_ylabel("Single-trial accuracy\n(50-ms trials, 16 stimuli)")
    sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], wspace=1.0)
    axa, axb = fig.add_subplot(sub[0]), fig.add_subplot(sub[1]); letter(axa, "b")
    sd = c.IC.get("seeds") or list(range(1, len(c.IC["accuracy_per_seed"]) + 1))
    axa.plot(sd, c.IC["accuracy_per_seed"], "o", ms=2.6, color=INK)
    axa.axhline(c.IC["accuracy_mean"], color=INK2, lw=0.6, ls=(0, (3, 2)))
    axa.set_xlabel("Seed"); axa.set_ylabel("Input accuracy")
    axb.plot(sd, c.IC["dprime_per_seed"], "s", ms=2.6, color=INK)
    axb.axhline(c.IC["dprime_mean"], color=INK2, lw=0.6, ls=(0, (3, 2)))
    axb.set_xlabel("Seed"); axb.set_ylabel("Input d'")
    ax = fig.add_subplot(gs[1, 0]); letter(ax, "c")
    ax.axhspan(*RD.DPRIME_RANGE, color=STRIP, lw=0, zorder=0)
    for i, a in enumerate(arms):
        strip(ax, i, list(dpr[a] / t3["input_ceiling_posted"]["dprime_mean"]), color_of(a), width=0.5, seed=90 + i)
    ax.set_xticks(range(len(arms)), labs); rot(ax)
    ax.set_ylabel("d' as a share\nof the input d'")
    sub = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], wspace=0.8, width_ratios=[1.3, 0.7])
    axa, axb = fig.add_subplot(sub[0]), fig.add_subplot(sub[1]); letter(axa, "d")
    la = list(c.D["long_decode_arms"])
    pi_column(axa, [x.replace("typ", "typical").replace("45", " 45") for x in la],
              [get(t3, f"secondary_200ms.accuracy.{x}") for x in la], colors=[color_of(x) for x in la])
    hline(axa, RD.CHANCE, "chance", where="left")
    axa.set_ylabel("Accuracy, 200-ms trials")
    pi_column(axb, ["loss,\nclock 45"], [get(t3, "secondary_200ms.delta_clock45")], colors=[INK])
    hline(axb, 0.0, ls="-", color=LINE)
    fig.text(0.08, 0.005, f"Decoding read in mode \"{v3['decoding'].get('mode')}\".", color=INK2, ha="left",
             va="bottom")
    return fig


# ----------------------------------------------------------------------------------------------------------------- #
# Supplementary Fig. S3: linear Fisher information (exploratory)
# ----------------------------------------------------------------------------------------------------------------- #
def figS3(c):
    import exp70_reading as RD
    fz = c.R["test3"]["secondary_fisher_deg2"]
    arms = list(c.D["decode_arms"])
    labs = [DEC.get(a, a) for a in arms]
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 62 * MM))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.86, bottom=0.24, wspace=0.35)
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
    fig, axs = plt.subplots(2, len(ladder), figsize=(WIDTH, 108 * MM), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.74, bottom=0.15, hspace=0.18, wspace=0.25)
    for j, K in enumerate(ladder):
        for i, (key, t) in enumerate((("rateE", 8.0), ("rateI", 15.0))):
            ax = axs[i, j]
            ax.axhspan(t * (1 - tol), t * (1 + tol), color=STRIP, lw=0, zorder=0)
            ax.axhline(t, color=LINE, lw=0.6, zorder=1)
            for r in P["records"]:
                if r["K"] == K:
                    ax.plot(r["pcw"], r[key], color=color_of(r["arm"]), lw=0.6, zorder=2)
            if j == 0:
                ax.set_ylabel(("Excitatory" if i == 0 else "Inhibitory") + " rate (Hz)")
            if i == 1:
                ax.set_xlabel("Age (pcw)")
        rg = P["rungs"][str(K)]
        n_sa = rg[arms[0]].get("seed_ages", 35)
        counts = ", ".join(f"{rule_of(a)} {rg[a]['outside_25pct']}" for a in arms)
        axs[0, j].set_title(f"{K} settling bouts: " + ("passed" if all(rg[a]["pass"] for a in arms) else "failed") +
                            f"\noutside ±25% (of {n_sa} seed-ages):\n{counts}\nlargest bound fraction "
                            f"{max(rg[a]['max_clip_fraction'] for a in arms):.2f}", loc="left", linespacing=1.2)
    for k, a in enumerate(arms):
        axs[0, 0].plot([], [], color=color_of(a), lw=1.0, label=a.replace("_cl", ", clamped"))
    fig.legend(loc="upper center", ncol=len(arms), bbox_to_anchor=(0.5, 1.0))
    passed = [K for K in ladder if all(P["rungs"][str(K)][a]["pass"] for a in arms)]
    msg = (f"First rung that passed: {passed[0]} settling bouts." if passed else "No rung passed.") + \
          f" K* = {P['chosen_settle_bouts']} settling bouts." + \
          (" The registration stated in advance that S1 was probably out of reach." if P.get("s1_probably_out_of_reach")
           else "")
    fig.text(0.07, 0.02, msg, ha="left", va="bottom", color=INK)
    return fig


FIGS = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5, "6": fig6, "7": fig7, "S1": figS1, "S2": figS2,
        "S3": figS3, "S4": figS4}


# ----------------------------------------------------------------------------------------------------------------- #
# output
# ----------------------------------------------------------------------------------------------------------------- #
def save(fig, name, out, synthetic):
    title = STAMP if synthetic else f"Experiment 70, {name.replace('Fig', 'Figure ')}"
    if synthetic:
        fig.text(0.5, 0.5, STAMP, ha="center", va="center", rotation=28, fontsize=FS * 3, color="#e9b9b9",
                 zorder=100, fontweight="bold")
        fig.text(0.5, 0.995, STAMP, ha="center", va="top", color="#b42318", fontweight="bold")
    paths = []
    for ext in ("pdf", "eps", "png"):
        p = os.path.join(out, f"{name}.{ext}")
        kw = {"metadata": {"Creator": title}}            # the EPS writer takes its title from the file name
        if ext == "pdf":
            kw = {"metadata": {"Title": title, "Creator": None, "Producer": None, "CreationDate": None}}
        if ext == "png":
            kw = {"dpi": 300, "metadata": {"Title": title, "Software": None}}
        fig.savefig(p, **kw)
        paths.append(p)
    plt.close(fig)
    return paths


def git_head():
    try:
        return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=20).stdout.strip() or None
    except Exception:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default=None, help="comma-separated, from 1-7 and S1-S4")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args(argv)
    wanted = [w.strip().upper() for w in a.only.split(",")] if a.only else list(ORDER)
    bad = [w for w in wanted if w not in FIGS]
    if bad:
        stop("unknown figure(s): " + ", ".join(bad))
    out = os.path.abspath(a.out or OUT_DEFAULT)
    if a.synthetic and os.path.commonpath([out, os.path.join(ROOT, "figures")]) == os.path.join(ROOT, "figures"):
        stop("synthetic figures may not be written under figures/")
    a.results = os.path.abspath(a.results)
    c = load_inputs(a, wanted)
    os.makedirs(out, exist_ok=True)
    made = {}
    for w in [x for x in ORDER if x in wanted]:
        fig = FIGS[w](c, a.workers) if w == "S2" else FIGS[w](c)
        for p in save(fig, f"Fig{w}", out, a.synthetic):
            made[os.path.basename(p)] = sha256_file(p)
        print(f"drew Fig{w}")
    me = os.path.abspath(__file__)
    code = {os.path.relpath(p, ROOT): sha256_file(p) for p in
            (me, os.path.join(ROOT, "analysis", "exp70_reading.py"), os.path.join(ROOT, "analysis",
                                                                                  "exp70s_secondary_reading.py"),
             os.path.join(ROOT, "experiments", "exp70_declared_tests.py"), os.path.join(ROOT, "gabaswitch",
                                                                                         "developmental.py"))}
    man_path = os.path.join(out, "FIGURES_MANIFEST.json")
    man = {}
    if os.path.exists(man_path):
        with open(man_path) as fh:
            man = json.load(fh)
    if man.get("synthetic", a.synthetic) != a.synthetic:
        man = {}
    man.update({"what": "experiment 70 figures (tools/make_figures_exp70.py)", "synthetic": a.synthetic,
                "git_head": git_head(), "code_sha256": code})
    man.setdefault("inputs_sha256", {}).update({k: v for k, v in c.inputs.items() if v})
    man.setdefault("outputs_sha256", {}).update(made)
    with open(man_path, "w") as fh:
        json.dump(man, fh, indent=1, sort_keys=True)
    print(f"wrote {len(made)} files and FIGURES_MANIFEST.json to {out}")


if __name__ == "__main__":
    main()
