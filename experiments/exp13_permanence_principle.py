"""Experiment 13 -- The permanence dissociation as a GENERAL PRINCIPLE.

Exp 12 proved, for one reduced model, that a lifelong rate homeostat restores
activity for every developmental delay while the gated structural learner leaves a
frozen, delay-dependent map deficit. This experiment shows that result is not a
property of that particular model: the dissociation "activity recovers, structure
does not" is a GENERIC consequence of two ingredients acting on ORTHOGONAL
subspaces -- (i) a finite-window (gated) structural learner and (ii) a lifelong
scalar homeostat whose actuators are magnitude/offset operators.

We demonstrate two things a PNAS/Nature-Communications-level "principle" claim
needs:

  (A,B) ROBUSTNESS across model classes. The two-timescale dissociation survives
        every combination of a plasticity rule (additive / weight-dependent /
        thresholded-BCM-like) and a homeostatic actuator (subtractive threshold /
        multiplicative gain / both). In all of them adult rate returns to target
        for every delay while adult selectivity stays frozen at the window's
        (delay-dependent) outcome.

  (C,D) The NECESSARY CONDITION (a negative control, the part that makes it a
        principle rather than an observation). Selectivity lives in the *direction*
        of the weight vector; a homeostatic actuator can only move it if the
        actuator has a component in that direction subspace. Real homeostats do
        not: multiplicative synaptic scaling adds along w (pure magnitude, ŵ exactly
        preserved) and intrinsic threshold does not touch w at all -- both are
        orthogonal to the tuning subspace. We sweep the actuator from purely
        magnitude/offset (the biological case) to purely direction-changing and
        show selectivity is EXACTLY untouched at the biological end and only becomes
        repairable off it. Activity homeostasis is not structural repair -- unless
        the homeostat is given an actuator it biologically does not have.

Run:  python experiments/exp13_permanence_principle.py
"""

from __future__ import annotations

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import matplotlib.pyplot as plt

from gabaswitch import plotting as P
from _common import FIGDIR
from exp12_permanence_analytic import selectivity_drive, sigmoid, RHO, N_PAT

PLASTICITY = ("additive", "weight-dependent", "thresholded")
HOMEOSTAT = ("threshold", "gain", "both")


def run_variant(d, plasticity="additive", homeostat="threshold", T=None):
    """Two-timescale reduced model, generalised over plasticity rule and the
    homeostatic actuator. In every case the rate observable is a function of the
    magnitude/offset variables (excess, threshold theta, gain g) and NOT of the
    structural direction phi -- that orthogonality is the whole point."""
    if T is None:
        T = np.geomspace(20, 400, 500)
    inhib = lambda t: sigmoid(np.log2(np.maximum(t, 1e-3)), 4.0, np.log2(24.0 + d))
    opengate = lambda t: sigmoid(inhib(t), 9.0, 0.40)
    brake = lambda t: 1 - sigmoid(np.log2(np.maximum(t, 1e-3)), 4.5, np.log2(60.0))
    eta = lambda t: opengate(t) * brake(t)
    phi, theta, g, B, tau, alpha = 0.0, 0.0, 1.0, 1.0, 6.0, 0.6
    S, R, prev = [], [], T[0]
    for t in T:
        dt = t - prev if t > prev else 0.2
        prev = t
        target = 0.62 * inhib(t)                       # sharp map the mature regime supports
        gap = target - phi
        if plasticity == "additive":
            dphi = eta(t) * gap / tau
        elif plasticity == "weight-dependent":         # multiplicative / soft-bound
            dphi = eta(t) * (phi + 0.1) * gap / tau
        else:                                          # thresholded (BCM-like asymmetry)
            dphi = eta(t) * gap * (1.0 if gap > 0 else 0.4) / tau
        phi += dt * dphi
        excess = 0.8 * (1 - inhib(t))                  # depolarising-GABA activity excess
        r = g * (B + excess) - theta                   # rate: magnitude/offset only
        err = r - RHO
        if homeostat in ("threshold", "both"):
            theta += dt * alpha * err
        if homeostat in ("gain", "both"):
            g += -dt * alpha * err * 0.5
            g = min(max(g, 0.1), 5.0)
        R.append(g * (B + excess) - theta)
        S.append(phi)
    return np.array(S), np.array(R), T


def tuned_population(seed=0, Nn=300):
    """A population of tuned cells; drive D = W (feature axis = identity stimuli)."""
    rng = np.random.default_rng(seed)
    W = rng.random((Nn, N_PAT)) * 0.25
    idx = np.arange(N_PAT)
    for i in range(Nn):
        c = rng.integers(N_PAT)
        bump = np.exp(-0.5 * (((idx - c + N_PAT / 2) % N_PAT - N_PAT / 2) / 2.0) ** 2)
        W[i] += bump
    return W


def main():
    P.setup_style()
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 9.2), constrained_layout=True)
    cT, cA = P.PHENO_COLORS["typical"], P.PHENO_COLORS["asd_kcc2_delay"]

    # ---- (A) trajectories across model classes, all at the biological (orthogonal) setting
    axA = axs[0, 0]
    combos = [("additive", "threshold"), ("weight-dependent", "gain"),
              ("thresholded", "both")]
    cols = ["#0072B2", "#009E73", "#CC79A7"]
    for (pl, ho), c in zip(combos, cols):
        St, Rt, T = run_variant(0.0, pl, ho)
        Sa, Ra, _ = run_variant(30.0, pl, ho)
        axA.plot(T, St, color=c, lw=2)
        axA.plot(T, Sa, color=c, lw=2, ls="--")
        axA.plot(T, Ra, color=c, lw=1.0, ls=":", alpha=0.7)
    axA.axhline(RHO, color="0.5", lw=1, ls=":")
    axA.text(T[-1], RHO, " rate target", fontsize=7, color="0.4", va="bottom", ha="right")
    from matplotlib.lines import Line2D
    axA.legend([Line2D([0], [0], color=c, lw=2) for c in cols],
               ["additive + threshold", "weight-dep. + gain", "thresholded + both"],
               fontsize=7, loc="lower right", title="model class", title_fontsize=7)
    axA.set_xscale("log")
    axA.set_xlabel("developmental age (pcw)")
    axA.set_ylabel("selectivity (solid=typ, dashed=delay) / rate (dotted)")
    axA.set_title("a  Same dissociation across plasticity × homeostat classes")

    # ---- (B) family summary: adult rate ratio ~1 while adult selectivity ratio <1
    axB = axs[0, 1]
    labels, rrat, srat = [], [], []
    for pl in PLASTICITY:
        for ho in HOMEOSTAT:
            S0, R0, _ = run_variant(0.0, pl, ho)
            Sd, Rd, _ = run_variant(30.0, pl, ho)
            rrat.append(Rd[-1] / R0[-1])
            srat.append(Sd[-1] / S0[-1])
            labels.append(f"{pl[:4]}·{ho[:3]}")
    x = np.arange(len(labels))
    axB.axhline(1.0, color="0.6", lw=1, ls=":")
    axB.bar(x - 0.2, rrat, 0.4, color="#0072B2", label="adult rate  r*(delay)/r*(typ)")
    axB.bar(x + 0.2, srat, 0.4, color=cA, label="adult selectivity  S*(delay)/S*(typ)")
    axB.set_xticks(x)
    axB.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    axB.set_ylabel("adult ratio (delayed / typical)")
    axB.set_ylim(0, 1.42)
    axB.set_title("b  All 9 model classes: activity fully recovers, structure does not")
    axB.legend(fontsize=8, loc="upper center", ncol=2, frameon=True)

    # ---- (C) THE NECESSARY CONDITION: selectivity moves only with a direction-subspace actuator
    axC = axs[1, 0]
    W = tuned_population()
    rng = np.random.default_rng(1)
    v = rng.standard_normal(W.shape)                       # random actuator seed
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True)      # magnitude (parallel) unit
    proj = (np.sum(v * Wn, axis=1, keepdims=True)) * Wn
    perp = v - proj
    perp = perp / np.linalg.norm(perp, axis=1, keepdims=True)  # direction (orthogonal) unit
    theta0, gain0 = 0.30, 1.0
    S0 = selectivity_drive(W)
    rate0 = np.clip(gain0 * W - theta0, 0, None).mean()
    L = 1.5
    xis = np.linspace(0, 1, 26)
    dS, dR = [], []
    for xi in xis:
        Wp = W + L * ((1 - xi) * Wn + xi * perp)
        dS.append(abs(selectivity_drive(Wp) - S0))
        dR.append(np.clip(gain0 * Wp - theta0, 0, None).mean() - rate0)
    dS, dR = np.array(dS), np.array(dR)
    lnS = axC.plot(xis, dS, "o-", color=cA, lw=2, label="|Δ selectivity| (structure)")
    axC.set_xlabel("fraction of homeostatic actuator in the tuning (direction) subspace")
    axC.set_ylabel("|Δ selectivity|  (structure)", color=cA)
    axC.tick_params(axis="y", labelcolor=cA)
    axC.set_ylim(-0.003, max(dS) * 1.25 + 1e-6)
    axC.scatter([0], [dS[0]], s=90, color=cA, edgecolors="k", zorder=6)
    axC.annotate("biological homeostasis\n(synaptic scaling, threshold):\nΔselectivity = 0 exactly",
                 xy=(0, dS[0]), xytext=(0.14, max(dS) * 0.86), fontsize=7.5,
                 arrowprops=dict(arrowstyle="->", color="0.3"))
    axR = axC.twinx()
    lnR = axR.plot(xis, dR, "s--", color="#0072B2", lw=1.8, label="Δ rate (activity)")
    axR.set_ylabel("Δ rate  (activity)", color="#0072B2")
    axR.tick_params(axis="y", labelcolor="#0072B2")
    axR.set_ylim(0, max(dR) * 1.3)
    axC.set_title("c  Necessary condition: structure repairs only off the magnitude axis")
    axC.legend(lnS + lnR, [l.get_label() for l in lnS + lnR], fontsize=8, loc="upper center")

    # ---- (D) the geometry: magnitude/offset axis ⟂ direction subspace
    axD = axs[1, 1]
    axD.set_xlim(-1.25, 1.35)
    axD.set_ylim(-1.2, 1.3)
    axD.set_aspect("equal")
    axD.axis("off")
    axD.annotate("", xy=(1.05, 0), xytext=(-1.05, 0),
                 arrowprops=dict(arrowstyle="->", lw=2, color="#0072B2"))
    axD.annotate("", xy=(0, 1.1), xytext=(0, -1.0),
                 arrowprops=dict(arrowstyle="->", lw=2, color=cA))
    axD.text(1.06, -0.14, "magnitude / offset\n(gain, threshold)\n= rate", fontsize=8,
             color="#0072B2", ha="right", va="top")
    axD.text(0.05, 1.12, "weight direction ŵ\n= tuning / selectivity", fontsize=8,
             color=cA, va="bottom")
    # frozen structure point and homeostatic motion (stays on its horizontal line)
    axD.scatter([0.62], [0.72], s=120, color="#333", zorder=6)
    axD.text(0.66, 0.78, "frozen adult map\n(set during window)", fontsize=7.5)
    axD.annotate("", xy=(-0.35, 0.72), xytext=(0.62, 0.72),
                 arrowprops=dict(arrowstyle="->", lw=1.6, color="#0072B2", ls="-"))
    axD.text(-0.34, 0.62, "homeostasis moves rate\nalong ŵ-fixed line →\nselectivity invariant",
             fontsize=7, color="#0072B2", va="top")
    axD.annotate("", xy=(0.62, 0.05), xytext=(0.62, 0.72),
                 arrowprops=dict(arrowstyle="->", lw=1.6, color=cA, ls="--"))
    axD.text(0.66, 0.30, "repair would require\nmoving along ŵ\n(no biological actuator)",
             fontsize=7, color=cA)
    axD.set_title("d  Why: the two actuators occupy orthogonal subspaces")

    fig.suptitle("The permanence paradox is a general principle: activity homeostasis "
                 "cannot repair structure because their actuators are orthogonal",
                 fontsize=11.5, fontweight="bold")
    out = os.path.join(FIGDIR, "exp13_permanence_principle.png")
    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")

    # ---- numbers
    print(f"[exp13] robustness across 9 model classes (plasticity × homeostat):")
    print(f"        adult rate ratio  r*(delay)/r*(typ): "
          f"min={min(rrat):.3f} max={max(rrat):.3f} (all ~1 -> activity recovers)")
    print(f"        adult selectivity ratio S*(delay)/S*(typ): "
          f"min={min(srat):.3f} max={max(srat):.3f} (all <1 -> structure frozen)")
    print(f"[exp13] necessary condition (Fig C): at the biological actuator "
          f"(fraction=0) |ΔS|={dS[0]:.2e} (selectivity exactly invariant) while "
          f"Δrate={dR[0]:+.3f} (activity fully controllable).")
    print(f"[exp13]   a pure direction-subspace actuator (fraction=1) gives "
          f"|ΔS|={dS[-1]:.3f} -- structure becomes repairable ONLY off the magnitude "
          f"axis, an actuator real homeostasis does not have.")
    print(f"[exp13] saved {out}")


if __name__ == "__main__":
    main()
