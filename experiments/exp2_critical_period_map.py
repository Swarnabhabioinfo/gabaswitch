"""Experiment 2 -- Critical-period formation of a sensory feature map.

A typical network builds a sharp, diverse feature map during its critical
window.  In the KCC2-delay phenotype the plasticity window opens late and under
a still-depolarising / weakly-inhibitory regime that cannot sharpen tuning, so
the map forms late and stays blurred.

Panels: (A) map sharpness (selectivity) over development with the plasticity
window shaded; (B) responsive fraction; (C-D) the adult cortical feature map for
each phenotype; (E) example adult tuning curves.

Run:  python -m experiments.exp2_critical_period_map
"""

from __future__ import annotations

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import matplotlib.pyplot as plt

from gabaswitch import make_phenotype
from gabaswitch import plotting as P
from _common import FIGDIR, GRID, SEED, grounding, maturation_age, run_phenotype


def main():
    P.setup_style()
    hT = run_phenotype("typical")
    hD = run_phenotype("asd_kcc2_delay")

    fig = plt.figure(figsize=(12, 7.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])

    # (A) selectivity development -------------------------------------------
    axA = fig.add_subplot(gs[0, 0])
    axA.fill_between(hT["pcw"], 0, hT["plasticity_gain"] * 0.6,
                     color=P.PHENO_COLORS["typical"], alpha=0.10,
                     label="typical window")
    axA.fill_between(hD["pcw"], 0, hD["plasticity_gain"] * 0.6,
                     color=P.PHENO_COLORS["asd_kcc2_delay"], alpha=0.10,
                     label="delayed window")
    P.plot_trajectory(axA, hT, "mean_selectivity", marker="o", ms=3)
    P.plot_trajectory(axA, hD, "mean_selectivity", marker="o", ms=3)
    axA.set_xlabel("post-conception weeks")
    axA.set_ylabel("map sharpness (selectivity)")
    axA.set_title("a  Map formation over development")
    axA.legend(fontsize=7.5)

    # (B) responsive fraction ------------------------------------------------
    axB = fig.add_subplot(gs[0, 1])
    P.plot_trajectory(axB, hT, "responsive_fraction", marker="o", ms=3)
    P.plot_trajectory(axB, hD, "responsive_fraction", marker="o", ms=3)
    axB.set_ylim(0, 1.05)
    axB.set_xlabel("post-conception weeks")
    axB.set_ylabel("responsive fraction")
    axB.set_title("b  Cells recruited into the map")
    axB.legend(fontsize=8)

    # (E) example tuning curves ---------------------------------------------
    axE = fig.add_subplot(gs[0, 2])
    feat = np.linspace(0, 180, hT["snapshots"][list(hT["snapshots"])[-1]].shape[1],
                       endpoint=False)
    adultT = hT["snapshots"][hT["pcw"][-1]]
    P.plot_tuning_curves(axE, adultT, feat, n=6, title="c  Adult tuning (typical)")

    # (C-D) adult feature maps ----------------------------------------------
    net = make_phenotype("typical", seed=SEED, grounding=grounding())
    positions = net.positions
    adultD = hD["snapshots"][hD["pcw"][-1]]

    axC = fig.add_subplot(gs[1, 0])
    sc = P.plot_preferred_map(axC, adultT, positions, feat,
                              title="d  Adult map — Typical")
    axD = fig.add_subplot(gs[1, 1])
    P.plot_preferred_map(axD, adultD, positions, feat,
                         title="e  Adult map — KCC2 delay")
    cb = fig.colorbar(sc, ax=[axC, axD], orientation="horizontal",
                      fraction=0.05, pad=0.04, aspect=40)
    cb.set_label("preferred feature (deg)")

    # summary panel ----------------------------------------------------------
    axS = fig.add_subplot(gs[1, 2])
    labels = ["Typical", "KCC2 delay"]
    adult_sel = [hT["mean_selectivity"][-1], hD["mean_selectivity"][-1]]
    axS.bar(labels, adult_sel,
            color=[P.PHENO_COLORS["typical"], P.PHENO_COLORS["asd_kcc2_delay"]])
    axS.set_ylabel("adult map sharpness")
    axS.set_title("f  Adult map quality")
    for i, v in enumerate(adult_sel):
        axS.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)

    fig.suptitle("Critical-period feature-map formation", fontsize=13,
                 fontweight="bold")
    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, "exp2_critical_period_map.png")
    fig.savefig(out, bbox_inches="tight")

    typ_adult = float(np.nanmean(hT["mean_selectivity"][-3:]))
    ageT = maturation_age(hT, reference_adult=typ_adult)
    ageD = maturation_age(hD, reference_adult=typ_adult)
    print(f"[exp2] typical  adult selectivity = {hT['mean_selectivity'][-1]:.3f} "
          f"(reaches 80%% of typical by {ageT:.0f} pcw)")
    print(f"[exp2] delayed  adult selectivity = {hD['mean_selectivity'][-1]:.3f} "
          f"(reaches 80%% of typical by {ageD if np.isfinite(ageD) else float('nan'):.0f} pcw)")
    print(f"[exp2] saved {out}")


if __name__ == "__main__":
    main()
