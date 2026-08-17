"""Experiment 4 -- Optimal timing of a neuromodulatory rescue.

If the deficit is caused by a *mistimed* switch, then transiently restoring the
switch (a KCC2 enhancer / NKCC1 blocker such as bumetanide, or targeted
neuromodulation) should rescue the map -- but only if delivered in the right
developmental window.  We apply a fixed-width rescue that restores the typical
GABA switch for a limited span of ages, sweep its onset, and read out the adult
map.  The result is an inverted-U: too early (before structured experience) or
too late (after the structural brake closes) fails; a well-timed rescue recovers
much of the deficit.  This is the model's translational prediction --
computational "dosing by timing" of an intervention.

Run:  python -m experiments.exp4_neuromodulation_timing
"""

from __future__ import annotations

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import matplotlib.pyplot as plt

from gabaswitch.developmental import DevelopmentalSchedule
from gabaswitch import plotting as P
from _common import FIGDIR, grounding, run_phenotype

RESCUE_WIDTH = 25.0        # weeks of restored switch (narrow -> reveals optimum)
DELAY = 45.0


def make_dev_fn(t0, width=RESCUE_WIDTH):
    """Developmental state = typical inside [t0, t0+width], delayed outside."""
    g = grounding()
    delayed = DevelopmentalSchedule(grounding=g, kcc2_delay_weeks=DELAY,
                                    label="asd_kcc2_delay")
    rescued = DevelopmentalSchedule(grounding=g, kcc2_delay_weeks=0.0,
                                    label="typical")

    def dev_fn(pcw):
        if t0 <= pcw < t0 + width:
            return rescued.state_at(pcw)
        return delayed.state_at(pcw)

    return dev_fn


def main():
    P.setup_style()

    # reference bounds
    hTyp = run_phenotype("typical")
    hDelay = run_phenotype("asd_kcc2_delay")
    ceil_sel = np.nanmean(hTyp["mean_selectivity"][-3:])
    base_sel = np.nanmean(hDelay["mean_selectivity"][-3:])

    onsets = np.unique(np.round(np.geomspace(14, 150, 12)))
    adult_sel, traj = [], {}
    for t0 in onsets:
        h = run_phenotype("asd_kcc2_delay", dev_fn=make_dev_fn(t0),
                          dev_fn_tag=f"rescue_{t0:.0f}_{RESCUE_WIDTH:.0f}")
        adult_sel.append(np.nanmean(h["mean_selectivity"][-3:]))
        traj[float(t0)] = h
    adult_sel = np.array(adult_sel)
    best_i = int(np.argmax(adult_sel))
    best_t0 = onsets[best_i]

    fig, axs = plt.subplots(1, 2, figsize=(12, 5))

    # (A) tuning curve of adult map quality vs rescue onset -----------------
    ax = axs[0]
    ax.axhline(ceil_sel, color=P.PHENO_COLORS["typical"], ls="--", lw=1.5,
               label="typical ceiling")
    ax.axhline(base_sel, color=P.PHENO_COLORS["asd_kcc2_delay"], ls=":", lw=1.5,
               label="no rescue (delay)")
    ax.plot(onsets, adult_sel, "o-", color="#000000", lw=2, ms=5,
            label="rescued")
    ax.scatter([best_t0], [adult_sel[best_i]], s=140, facecolors="none",
               edgecolors="#D55E00", linewidths=2, zorder=5)
    recovered = ((adult_sel[best_i] - base_sel) / (ceil_sel - base_sel) * 100
                 if ceil_sel > base_sel else 0.0)
    ax.annotate(f"optimal onset ~{best_t0:.0f} pcw\nrecovers {recovered:.0f}% "
                "of deficit", xy=(best_t0, adult_sel[best_i]),
                xytext=(best_t0 * 1.25, adult_sel[best_i] - 0.03), fontsize=9,
                ha="left", va="top",
                arrowprops=dict(arrowstyle="->", color="#D55E00"))
    ax.set_xscale("log")
    P.loglabels(ax, [20, 30, 50, 100])
    ax.set_xlabel("rescue onset (post-conception weeks, log)")
    ax.set_ylabel("adult map sharpness")
    ax.set_title("a  A well-timed rescue recovers the map")
    ax.legend(fontsize=8, loc="upper right")

    # (B) trajectories for early / optimal / late ---------------------------
    ax = axs[1]
    pick = [onsets[0], best_t0, onsets[-1]]
    styles = {onsets[0]: ("#56B4E9", "too early"),
              best_t0: ("#D55E00", f"optimal (~{best_t0:.0f} pcw)"),
              onsets[-1]: ("#7f7f7f", "too late")}
    ax.plot(hTyp["pcw"], hTyp["mean_selectivity"], color=P.PHENO_COLORS["typical"],
            lw=1.5, ls="--", label="typical")
    ax.plot(hDelay["pcw"], hDelay["mean_selectivity"],
            color=P.PHENO_COLORS["asd_kcc2_delay"], lw=1.5, ls=":",
            label="no rescue")
    for t0 in pick:
        col, lab = styles[t0]
        h = traj[float(t0)]
        ax.plot(h["pcw"], h["mean_selectivity"], color=col, lw=2, label=lab)
        ax.axvspan(t0, t0 + RESCUE_WIDTH, color=col, alpha=0.06)
    ax.set_xscale("log")
    P.loglabels(ax, [10, 30, 100, 300])
    ax.set_xlabel("post-conception weeks (log)")
    ax.set_ylabel("map sharpness (selectivity)")
    ax.set_title("b  Developmental trajectories by rescue timing")
    ax.legend(fontsize=7.5)

    fig.suptitle("Timing-dependent neuromodulatory rescue of the delayed switch",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, "exp4_neuromodulation_timing.png")
    fig.savefig(out, bbox_inches="tight")

    print(f"[exp4] ceiling(typ)={ceil_sel:.3f}  baseline(delay)={base_sel:.3f}")
    print(f"[exp4] optimal rescue onset ~ {best_t0:.0f} pcw -> "
          f"adult sel {adult_sel[best_i]:.3f} ({recovered:.0f}% of deficit)")
    print("[exp4] onset:sel " + ", ".join(f"{int(t)}:{s:.2f}"
                                          for t, s in zip(onsets, adult_sel)))
    print(f"[exp4] saved {out}")


if __name__ == "__main__":
    main()
