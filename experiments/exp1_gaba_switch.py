"""Experiment 1 -- The BrainSpan-grounded developmental GABA switch.

Shows (A) that the model's chloride-machinery trajectories are fit to *real*
BrainSpan Early/Late gene archetypes; (B) the resulting excitatory->inhibitory
switch of the GABA_A reversal potential E_gaba over post-conception age, and how
an ASD-linked KCC2 delay prolongs the depolarising regime; (C) the maturation of
functional inhibition; and (D) the critical-period plasticity window as the
product of an inhibition-gated opening and an age-locked structural brake --
with the delayed window colliding with the closing brake.

Run:  python -m experiments.exp1_gaba_switch
"""

from __future__ import annotations

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import matplotlib.pyplot as plt

from gabaswitch.brainspan import BrainSpanGrounding
from gabaswitch.developmental import DevelopmentalSchedule
from gabaswitch import plotting as P

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGDIR = os.path.join(HERE, "figures")


def main():
    P.setup_style()
    g = BrainSpanGrounding()
    typ = DevelopmentalSchedule(grounding=g, kcc2_delay_weeks=0.0, label="typical")
    dly = DevelopmentalSchedule(grounding=g, kcc2_delay_weeks=45.0,
                                label="asd_kcc2_delay")

    pcw = np.geomspace(8, 500, 300)
    gt = typ.grid(pcw)
    gd = dly.grid(pcw)

    fig, axs = plt.subplots(2, 2, figsize=(11, 8))

    # (A) BrainSpan archetypes + fitted transporter curves ------------------
    ax = axs[0, 0]
    if g.provenance.startswith("brainspan"):
        la = (g.late_archetype - g.late_archetype.min()) / np.ptp(g.late_archetype)
        ea = (g.early_archetype - g.early_archetype.min()) / np.ptp(g.early_archetype)
        ax.scatter(g.ages, la, s=18, color="#009E73", alpha=0.7,
                   label="BrainSpan 'Late' genes (KCC2-like)")
        ax.scatter(g.ages, ea, s=18, color="#D55E00", alpha=0.7,
                   label="BrainSpan 'Early' genes (NKCC1-like)")
    ax.plot(pcw, g.kcc2(pcw), color="#009E73", lw=2.2, label="fit: KCC2 (SLC12A5)")
    ax.plot(pcw, g.nkcc1(pcw), color="#D55E00", lw=2.2, label="fit: NKCC1 (SLC12A2)")
    # the E_GABA sign-switch = chloride-maturation crossover (KCC2 == NKCC1, c=0.5),
    # ~56 pcw -- NOT the KCC2 rise-midpoint; keeps the figure consistent with the text
    _cross = float(pcw[np.argmin(np.abs(g.kcc2(pcw) - g.nkcc1(pcw)))])
    ax.axvline(_cross, color="0.4", ls="--", lw=1.2)
    ax.text(_cross, 1.02, f" switch $\\approx${_cross:.0f} pcw", fontsize=8, color="0.3")
    ax.set_xscale("log"); ax.set_xlabel("post-conception weeks")
    ax.set_ylabel("normalised expression / maturation")
    ax.set_title("a  Chloride transporters grounded in BrainSpan")
    ax.legend(fontsize=7.5, loc="center right")

    # (B) the E_gaba switch --------------------------------------------------
    ax = axs[0, 1]
    ax.plot(pcw, gt["E_gaba"], color=P.PHENO_COLORS["typical"], label="Typical")
    ax.plot(pcw, gd["E_gaba"], color=P.PHENO_COLORS["asd_kcc2_delay"],
            label="ASD: KCC2 delay")
    ax.axhline(-65, color="0.6", ls=":", lw=1)
    ax.text(9, -64.2, "rest (-65 mV)", fontsize=7.5, color="0.4")
    ax.axhline(-50, color="0.6", ls=":", lw=1)
    ax.text(9, -49.2, r"spike threshold ($-$50 mV)", fontsize=7.5, color="0.4",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    ax.fill_between(pcw, -50, gt["E_gaba"], where=(gt["E_gaba"] > -50),
                    color=P.PHENO_COLORS["typical"], alpha=0.08)
    ax.set_xscale("log"); ax.set_xlabel("post-conception weeks")
    ax.set_ylabel("$E_{GABA}$ (mV)")
    ax.set_title("b  GABA$_A$ reversal: depolarising $\\to$ hyperpolarising")
    ax.legend(fontsize=8)
    ax.annotate("depolarising\n(excitatory GABA)", xy=(10, -46.3), fontsize=8,
                color="0.3", va="top")
    ax.annotate("hyperpolarising\n(inhibitory GABA)", xy=(160, -72), fontsize=8,
                color="0.3")

    # (C) functional inhibition maturation ----------------------------------
    ax = axs[1, 0]
    ax.plot(pcw, gt["inhib_maturation"], color=P.PHENO_COLORS["typical"],
            label="Typical")
    ax.plot(pcw, gd["inhib_maturation"], color=P.PHENO_COLORS["asd_kcc2_delay"],
            label="ASD: KCC2 delay")
    ax.plot(pcw, gt["gaba_syn_scale"], color=P.PHENO_COLORS["typical"], ls="--",
            lw=1.5, alpha=0.7, label="GABA synapse scale (typ)")
    ax.set_xscale("log"); ax.set_xlabel("post-conception weeks")
    ax.set_ylabel("functional inhibition (0-1)")
    ax.set_title("c  Maturation of functional inhibition")
    ax.legend(fontsize=8)

    # (D) the critical-period window ----------------------------------------
    ax = axs[1, 1]
    ax.plot(pcw, typ.open_gate(pcw), color="0.5", ls="--", lw=1.5,
            label="permissive gate (inhibition)")
    ax.plot(pcw, typ.brake(pcw), color="0.2", ls=":", lw=1.5,
            label="age-locked brake")
    ax.plot(pcw, gt["plasticity_gain"], color=P.PHENO_COLORS["typical"], lw=2.4,
            label="Typical window")
    ax.plot(pcw, gd["plasticity_gain"], color=P.PHENO_COLORS["asd_kcc2_delay"],
            lw=2.4, label="ASD delayed window")
    ax.fill_between(pcw, 0, gt["plasticity_gain"],
                    color=P.PHENO_COLORS["typical"], alpha=0.12)
    ax.fill_between(pcw, 0, gd["plasticity_gain"],
                    color=P.PHENO_COLORS["asd_kcc2_delay"], alpha=0.12)
    ax.set_xscale("log"); ax.set_xlabel("post-conception weeks")
    ax.set_ylabel("plasticity gain $\\eta$")
    ax.set_title("d  Critical period = permissive gate $\\times$ brake")
    ax.legend(fontsize=7.5)

    for ax in axs.ravel():
        P.birth_line(ax)

    fig.suptitle("Dynamic E/I and the developmental GABA switch "
                 f"(grounding: {g.provenance})", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, "exp1_gaba_switch.png")
    fig.savefig(out, bbox_inches="tight")
    print(f"[exp1] provenance={g.provenance}  switch={g.switch_pcw:.1f} pcw")
    ipk_t = int(np.argmax(gt["plasticity_gain"]))
    ipk_d = int(np.argmax(gd["plasticity_gain"]))
    print(f"[exp1] typical window peak  ~ {pcw[ipk_t]:.0f} pcw "
          f"(eta={gt['plasticity_gain'][ipk_t]:.2f})")
    print(f"[exp1] delayed window peak  ~ {pcw[ipk_d]:.0f} pcw "
          f"(eta={gd['plasticity_gain'][ipk_d]:.2f})  <- weaker & later")
    print(f"[exp1] saved {out}")


if __name__ == "__main__":
    main()
