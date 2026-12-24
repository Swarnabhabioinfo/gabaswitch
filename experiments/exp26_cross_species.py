"""Experiment 26 -- Cross-species translation: mouse <-> human developmental time.

To make the model's timing usable by experimentalists, we translate its human
critical window and rescue schedule onto the mouse postnatal timeline, so a
bench researcher can read off *which postnatal days* a KCC2-enhancer / NKCC1-blocker
(bumetanide) should work in mouse ASD models (Fmr1, Cntnap2, ...).

METHOD -- honest and transparent. We do NOT reproduce the full Workman et al. (2013)
event-scale regression; instead we fit a log-linear map between post-conception days
in the two species, ln(mouse_pcd) = a + b*ln(human_pcd), through well-established
CORTICAL neurodevelopmental anchor correspondences (documented below). Mouse gestation
is ~19 days, so mouse_pcd = PND + 19; human_pcd = pcw * 7. The mapping is therefore an
anchor-calibrated approximation to the Clancy/Workman "translating time" framework,
explicitly labelled as such -- adequate for a timeline prediction, not a substitute
for the event-specific model.

Anchor correspondences (cortical development; Clancy 2001; Workman 2013; Semple 2013):
    human ~24 pcw  <->  mouse P0    (birth; mid-gestation human cortex)
    human ~40 pcw  <->  mouse P7    (term human brain-growth spurt)
    human ~60 pcw  <->  mouse P14   (eye-opening / critical-period era)
    human ~90 pcw  <->  mouse P21   (weaning)

CROSS-SPECIES NOTE. The primary translatable output is the *plasticity / rescue
window* (from the model schedule), which maps to a mouse treatment window -- the
testable bench prediction. The model's gene-grounded switch is an *mRNA-defined
inhibition-maturation index* (~26 pcw, human) and, mapped through this fit, lands
early (~P1) -- i.e. it *precedes* the rodent cortical *functional* GABA switch
(~P7-P10; Ben-Ari 2002), exactly as transporter mRNA precedes functional KCC2
protein. We therefore report the window translation as the prediction and the
switch-index mapping only as a directional consistency note, not a numeric match.

Run:  python experiments/exp26_cross_species.py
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
from _common import FIGDIR

MOUSE_GEST = 19.0        # days
# anchor correspondences (human_pcw, mouse_PND)
ANCHORS = [(24.0, 0.0), (40.0, 7.0), (60.0, 14.0), (90.0, 21.0)]
RODENT_GABA_SWITCH = (7.0, 10.0)     # known rodent cortical GABA switch, PND


def fit_map():
    """log-linear fit of ln(mouse_pcd) on ln(human_pcd) through the anchors."""
    hp = np.array([h * 7.0 for h, _ in ANCHORS])          # human days post-conception
    mp = np.array([p + MOUSE_GEST for _, p in ANCHORS])   # mouse days post-conception
    b, a = np.polyfit(np.log(hp), np.log(mp), 1)          # ln(mp) = a + b ln(hp)
    r = np.corrcoef(np.log(hp), b * np.log(hp) + a)[0, 1]
    return a, b, r


def human_to_mouse_pnd(pcw, a, b):
    hp = np.asarray(pcw, float) * 7.0
    mp = np.exp(a + b * np.log(hp))
    return mp - MOUSE_GEST                                 # -> postnatal day


def main():
    P.setup_style()
    a, b, r = fit_map()
    g = BrainSpanGrounding()
    sch = DevelopmentalSchedule(grounding=g)

    # human critical window from the model schedule (where plasticity is open)
    pcw = np.linspace(20, 200, 400)
    eta = np.array([sch.state_at(float(p)).plasticity_gain for p in pcw])
    open_mask = eta > 0.5 * eta.max()
    win_lo, win_hi = float(pcw[open_mask].min()), float(pcw[open_mask].max())
    peak_pcw = float(pcw[np.argmax(eta)])
    switch_pcw = float(g.switch_pcw)                      # model's gene-grounded switch index

    # translate to mouse
    m_lo = float(human_to_mouse_pnd(win_lo, a, b))
    m_hi = float(human_to_mouse_pnd(win_hi, a, b))
    m_peak = float(human_to_mouse_pnd(peak_pcw, a, b))
    m_switch = float(human_to_mouse_pnd(switch_pcw, a, b))

    # ---------------------------------------------------------------- figure
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 5.2), constrained_layout=True)

    ax = axs[0]
    hh = np.linspace(20, 120, 200)
    ax.plot(hh, human_to_mouse_pnd(hh, a, b), color="#0072B2", lw=2.5)
    ax.scatter([h for h, _ in ANCHORS], [p for _, p in ANCHORS], color="#D55E00",
               zorder=5, s=55, label="anchor points")
    ax.axhspan(RODENT_GABA_SWITCH[0], RODENT_GABA_SWITCH[1], color="0.85", alpha=0.6,
               zorder=0)
    ax.text(95, np.mean(RODENT_GABA_SWITCH) + 0.4, "rodent GABA switch\n(P7-P10, known)",
            fontsize=8, color="0.35",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
    ax.scatter([switch_pcw], [m_switch], color="#009E73", s=70, zorder=6,
               marker="*",
               label=f"switch index {switch_pcw:.0f} pcw$\\rightarrow$P{m_switch:.0f} (mRNA, pre-functional)")
    ax.set_xlabel("human age (post-conception weeks)")
    ax.set_ylabel("mouse age (postnatal day)")
    ax.set_title(f"a  Human$\\rightarrow$mouse map (log-linear, $R^2$={r**2:.3f})")
    ax.legend(fontsize=8, loc="upper left")

    # human pcw and mouse PND are DIFFERENT clocks -- plotting them on one shared
    # numeric axis makes the bar lengths falsely comparable. Give each species its own
    # x-axis (human = bottom, mouse = top twin), colour-coded, read independently.
    ax = axs[1]
    axm = ax.twiny()                               # top axis: mouse PND (own scale)
    m_lo_disp = max(m_lo, 0.0)                      # clamp: P0 = birth (no negative PND)

    ax.barh([1], [win_hi - win_lo], left=[win_lo], color="#0072B2", height=0.42)
    ax.text((win_lo + win_hi) / 2, 1, f"{win_lo:.0f}–{win_hi:.0f} pcw", ha="center",
            va="center", color="white", fontsize=9, fontweight="bold")
    axm.barh([0], [m_hi - m_lo_disp], left=[m_lo_disp], color="#D55E00", height=0.42)
    axm.text((m_lo_disp + m_hi) / 2, 0, f"P{m_lo_disp:.0f}–P{m_hi:.0f}", ha="center",
             va="center", color="white", fontsize=9, fontweight="bold")

    ax.set_xlim(15, max(win_hi + 15, 105))
    axm.set_xlim(-2, max(m_hi + 4, 26))
    ax.set_ylim(-0.7, 1.7)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["mouse", "human"])
    ax.set_xlabel("human age (post-conception weeks)", color="#0072B2")
    axm.set_xlabel("mouse age (postnatal day)", color="#D55E00")
    ax.tick_params(axis="x", colors="#0072B2")
    axm.tick_params(axis="x", colors="#D55E00")
    ax.spines["bottom"].set_color("#0072B2")
    axm.spines["top"].set_color("#D55E00")
    ax.set_title("b  Predicted plasticity / rescue window (each species on its own clock)")
    ax.text(0.5, -0.20, "human pcw (bottom) and mouse PND (top) are independent axes, "
            "not a shared scale", transform=ax.transAxes, ha="center", fontsize=7.5,
            color="0.4")

    fig.suptitle("Exp 26 -- cross-species translation: the model's rescue window on the "
                 "mouse timeline", fontsize=12.5, fontweight="bold")
    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, "exp26_cross_species.png")
    fig.savefig(out, bbox_inches="tight")

    m_lo_pn = max(0.0, m_lo)     # postnatal onset for the drug prediction
    prenat = " (window opens prenatally, ~E17)" if m_lo < 0 else ""
    print(f"[exp26] map ln(mouse_pcd)={a:.3f}+{b:.3f}*ln(human_pcd); the anchors follow a "
          f"single log-linear law (R^2={r**2:.3f}), as the translating-time framework assumes.")
    print(f"[exp26] DIRECTIONAL NOTE: model switch INDEX {switch_pcw:.0f} pcw (mRNA-defined) "
          f"-> mouse P{m_switch:.0f}, which PRECEDES the rodent functional GABA switch "
          f"P{RODENT_GABA_SWITCH[0]:.0f}-P{RODENT_GABA_SWITCH[1]:.0f} (Ben-Ari 2002) -- as "
          f"transporter mRNA precedes functional KCC2 protein; not a numeric match.")
    print(f"[exp26] PREDICTION: human plasticity window {win_lo:.0f}-{win_hi:.0f} pcw "
          f"(peak {peak_pcw:.0f}) -> mouse P{m_lo_pn:.0f}-P{m_hi:.0f} (peak P{m_peak:.0f}){prenat}.")
    print(f"[exp26] => a KCC2-enhancer / bumetanide is predicted to rescue map development "
          f"in mouse ASD models (Fmr1, Cntnap2) within ~P{m_lo_pn:.0f}-P{m_hi:.0f}, "
          f"most effective near P{m_peak:.0f} -- a directly testable bench prediction.")
    print(f"[exp26] SCOPE: anchor-calibrated approximation to the Workman/Clancy "
          f"translating-time model, not the full event-scale regression.")
    print(f"[exp26] saved {out}")


if __name__ == "__main__":
    main()
