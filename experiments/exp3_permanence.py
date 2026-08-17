"""Experiment 3 -- E/I activity renormalises, but the miswiring is permanent.

The model's central prediction: a delayed GABA switch derails map formation
during the critical window, and although homeostasis renormalises the E/I
*activity* balance in adulthood, the *structural* map deficit persists.  A
dose-response confirms the effect is specific to switch timing -- longer delays
monotonically worsen the adult map while adult E/I stays normalised.

Run:  python -m experiments.exp3_permanence
"""

from __future__ import annotations

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import matplotlib.pyplot as plt

from gabaswitch import plotting as P
from _common import FIGDIR, run_phenotype


def main():
    P.setup_style()
    hT = run_phenotype("typical")
    hD = run_phenotype("asd_kcc2_delay")

    # dose-response over KCC2 delay
    delays = [0, 10, 20, 30, 45, 60]
    dose_sel, dose_ei, dose_rateE = [], [], []
    for d in delays:
        h = run_phenotype("typical", kcc2_delay_weeks=float(d),
                          label=f"delay{d}")
        dose_sel.append(np.nanmean(h["mean_selectivity"][-3:]))
        dose_ei.append(np.nanmean(h["ei_ratio"][-3:]))
        dose_rateE.append(np.nanmean(h["rateE"][-3:]))

    fig, axs = plt.subplots(2, 2, figsize=(11, 8))

    # (A) E/I ratio normalises (post-birth, where the ratio is meaningful) ---
    ax = axs[0, 0]
    for h in (hT, hD):
        pcw = np.asarray(h["pcw"])
        m = pcw >= 42
        ax.plot(pcw[m], np.asarray(h["ei_ratio"])[m], "o-", ms=3,
                color=P.color_for(h["label"]), label=P.nice_label(h["label"]))
    ax.set_xscale("log")
    ax.set_ylim(0, 1.2)
    ax.set_xlabel("post-conception weeks")
    ax.set_ylabel("E/I conductance ratio ($g_E/g_I$)")
    ax.set_title("a  E/I activity balance renormalises")
    ax.legend(fontsize=8)

    # (B) selectivity gap persists ------------------------------------------
    ax = axs[0, 1]
    P.plot_trajectory(ax, hT, "mean_selectivity", marker="o", ms=3)
    P.plot_trajectory(ax, hD, "mean_selectivity", marker="o", ms=3)
    ax.set_xlabel("post-conception weeks")
    ax.set_ylabel("map sharpness (selectivity)")
    ax.set_title("b  Structural map deficit is permanent")
    ax.legend(fontsize=8)
    P.birth_line(ax)

    # (C) dose-response ------------------------------------------------------
    ax = axs[1, 0]
    c1, c2 = P.PHENO_COLORS["asd_kcc2_delay"], "#0072B2"
    ax.plot(delays, dose_sel, "o-", color=c1, label="adult map sharpness")
    ax.set_xlabel("KCC2 switch delay (weeks)")
    ax.set_ylabel("adult map sharpness", color=c1)
    ax.tick_params(axis="y", labelcolor=c1)
    ax.set_title("c  Dose-response: timing is specific")
    ax2 = ax.twinx()
    ax2.plot(delays, dose_ei, "s--", color=c2, label="adult E/I ratio")
    ax2.set_ylabel("adult E/I ratio", color=c2)
    ax2.tick_params(axis="y", labelcolor=c2)
    ax2.spines["top"].set_visible(False)
    ax2.set_ylim(0, max(dose_ei) * 1.6)

    # (D) permanence summary: what recovered vs what didn't ------------------
    ax = axs[1, 1]
    ei_recovery = (np.nanmean(hD["ei_ratio"][-3:])
                   / np.nanmean(hT["ei_ratio"][-3:]))
    rate_recovery = (np.nanmean(hD["rateE"][-3:])
                     / np.nanmean(hT["rateE"][-3:]))
    map_recovery = (np.nanmean(hD["mean_selectivity"][-3:])
                    / np.nanmean(hT["mean_selectivity"][-3:]))
    names = ["E/I ratio", "E firing rate", "map sharpness"]
    vals = [ei_recovery, rate_recovery, map_recovery]
    colors = ["#0072B2", "#56B4E9", P.PHENO_COLORS["asd_kcc2_delay"]]
    ax.bar(names, vals, color=colors)
    ax.axhline(1.0, color="0.3", ls="--", lw=1)
    ax.text(2.4, 1.01, "typical level", fontsize=8, color="0.4", ha="right")
    ax.set_ylabel("ASD / typical  (adult)")
    ax.set_ylim(0, 1.25)
    ax.set_title("d  Activity recovers; structure does not")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v*100:.0f}%", ha="center", fontsize=9)

    fig.suptitle("Permanence of critical-period miswiring despite E/I "
                 "normalisation", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, "exp3_permanence.png")
    fig.savefig(out, bbox_inches="tight")

    print(f"[exp3] adult E/I recovery = {ei_recovery*100:.0f}%  "
          f"rate recovery = {rate_recovery*100:.0f}%  "
          f"MAP recovery = {map_recovery*100:.0f}%  (deficit persists)")
    print(f"[exp3] dose-response selectivity: "
          + ", ".join(f"{d}w:{s:.2f}" for d, s in zip(delays, dose_sel)))
    print(f"[exp3] saved {out}")


if __name__ == "__main__":
    main()
