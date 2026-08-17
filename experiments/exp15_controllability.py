"""Experiment 15 -- A controllability test: the orthogonality picture is only an
idealized limit, and a thresholding homeostat can partially repair structure.

This experiment is the empirical basis for the manuscript's central *honesty caveat*:
that the subspace/orthogonality argument for permanence is exact only in an idealized
limit, and that a homeostat acting through a thresholding nonlinearity can in general
couple activity and selectivity. We deliberately remove the construction that makes the
reduced model's dissociation partly definitional: here the rate observable is a genuine
nonlinear functional of the FULL weight vector.

Cell model: tuning curve `t_i(s) = ReLU(w_i . x(s) - theta)`, with `x(s)` a bump over
feature-tuned channels; mean rate `rbar_i = <t_i(s)>_s` depends on the whole `w_i`
(direction included). We then measure, with NOTHING constructed to be orthogonal:

  (A) the angle between `grad_w rbar` (the direction any rate-driven homeostat descends,
      whatever its actuator) and `grad_w S` (the selectivity-repair direction). It is
      NOT 90 degrees -- the gradients are anti-aligned (~131 deg), so a rate homeostat's
      correction has a substantial component along the repair direction.
  (D) the fraction |cos| of the repair direction visible to the rate error (~0.65).
  (B,C) starting from a frozen, deficient (broad) map and giving the controller
      UNRESTRICTED access to every weight: a rate homeostat driven only by the scalar
      rate error PARTIALLY sharpens the map (selectivity ~0.50 -> ~0.70, ~73% of the way
      to typical) while driving rate to target -- because thresholding a broad tuning
      curve rectifies away its flanks and sharpens it. A structure-informed controller
      with the same actuator fully repairs it.

Conclusion (as used in the paper): the clean single-cell orthogonality picture is FALSE
outside the idealized limit; homeostatic thresholding can supply a *partial* restoring
force here. The permanence reported for the full spiking network (Fig 3, Fig S1) is
therefore claimed EMPIRICALLY for that model -- where the developmental deficit is a
disorganised, not merely broadened, map that this single-cell sharpening does not
recover -- not as a general impossibility.

Run:  python experiments/exp15_controllability.py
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

N = 24                                   # feature bins = input channels = stimuli
FEAT = np.linspace(0.0, 180.0, N, endpoint=False)
ANG = 2 * np.deg2rad(FEAT)               # orientation-like axis (period 180)
SIGMA = 16.0                             # input tuning width (deg)


def circ_gauss(center, width):
    d = (FEAT - center + 90.0) % 180.0 - 90.0
    return np.exp(-0.5 * (d / width) ** 2)


X = np.stack([circ_gauss(FEAT[s], SIGMA) for s in range(N)])   # (N_stim, N_chan)


def relu(z):
    return np.maximum(z, 0.0)


def tuning(w, theta):
    return relu(X @ w - theta)


def rbar(w, theta):
    return float(tuning(w, theta).mean())


def selec(w, theta):
    t = tuning(w, theta); tot = t.sum()
    if tot <= 1e-9:
        return 0.0
    return float(np.abs(t @ np.exp(1j * ANG)) / tot)


def _grad(fn, w, theta, eps=1e-4):
    g = np.zeros_like(w)
    for c in range(len(w)):
        wp = w.copy(); wp[c] += eps
        wm = w.copy(); wm[c] -= eps
        g[c] = (fn(wp, theta) - fn(wm, theta)) / (2 * eps)
    return g


def make_cell(center, width, rng, blur=1.0, noise=0.03):
    """A feature-tuned weight vector; ``blur``>1 widens it (a deficient, low-S map)."""
    w = circ_gauss(center, SIGMA * blur) + noise * rng.standard_normal(N)
    return np.clip(w, 0.0, None)


def population_angles(theta=0.15, n=300, seed=0):
    rng = np.random.default_rng(seed)
    angles, capture = [], []
    for _ in range(n):
        c = rng.uniform(0, 180)
        w = make_cell(c, SIGMA, rng, blur=rng.uniform(1.4, 2.2))
        gR = _grad(rbar, w, theta); gS = _grad(selec, w, theta)
        nR, nS = np.linalg.norm(gR), np.linalg.norm(gS)
        if nR < 1e-9 or nS < 1e-9:
            continue
        cos = float(np.dot(gR, gS) / (nR * nS))
        angles.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
        capture.append(abs(cos))
    return np.array(angles), np.array(capture)


def repair_runs(theta=0.15, steps=4000, seed=1):
    rng = np.random.default_rng(seed)
    c0 = 90.0
    w_typ = make_cell(c0, SIGMA, rng, blur=1.0, noise=0.0)
    S_typ = selec(w_typ, theta)
    w0 = make_cell(c0, SIGMA, rng, blur=2.0, noise=0.0)       # frozen deficient map
    rho = rbar(w_typ, theta)
    t_sharp = tuning(w_typ, theta)
    wR = w0.copy(); wS = w0.copy()
    S_rate, R_rate, S_struct = [], [], []
    for _ in range(steps):
        gR = _grad(rbar, wR, theta)
        wR = np.clip(wR - 0.02 * 2 * (rbar(wR, theta) - rho) * gR, 0.0, None)
        S_rate.append(selec(wR, theta)); R_rate.append(rbar(wR, theta))
        gS = np.array([float(((relu(X @ (wS + 1e-4 * ei) - theta) - t_sharp) ** 2).sum()
                             - ((relu(X @ (wS - 1e-4 * ei) - theta) - t_sharp) ** 2).sum())
                       / 2e-4 for ei in np.eye(N)])
        wS = np.clip(wS - 0.02 * 0.5 * gS, 0.0, None)
        S_struct.append(selec(wS, theta))
    return dict(S_typ=S_typ, S0=selec(w0, theta), rho=rho,
                S_rate=np.array(S_rate), R_rate=np.array(R_rate),
                S_struct=np.array(S_struct),
                dw_rate=float(np.linalg.norm(wR - w0) / (np.linalg.norm(w0) + 1e-9)))


def main():
    theta = 0.15
    angles, capture = population_angles(theta)
    r = repair_runs(theta)

    P.setup_style()
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 9.2), constrained_layout=True)
    cT, cA = P.PHENO_COLORS["typical"], P.PHENO_COLORS["asd_kcc2_delay"]

    axA = axs[0, 0]
    axA.hist(angles, bins=np.linspace(60, 150, 31), color="#0072B2", alpha=0.85)
    axA.axvline(90, color="k", lw=1.5, ls="--", label="90° (orthogonal)")
    axA.axvline(float(np.median(angles)), color=cA, lw=2,
                label=f"median = {np.median(angles):.0f}°")
    axA.set_xlabel("angle between ∇(mean rate) and ∇(selectivity)  (degrees)")
    axA.set_ylabel("cells")
    axA.set_title("a  Rate and selectivity gradients are anti-aligned, not orthogonal (measured)")
    axA.set_ylim(top=axA.get_ylim()[1] * 1.06)
    axA.legend(fontsize=8)

    axB = axs[0, 1]
    it = np.arange(len(r["S_rate"]))
    axB.plot(it, r["S_rate"], color=cA, lw=2, label="selectivity, rate homeostat")
    axB.plot(it, r["S_struct"], color=cT, lw=2, label="selectivity, structure control")
    axB.axhline(r["S_typ"], color=cT, lw=1, ls=":"); axB.axhline(r["S0"], color=cA, lw=1, ls=":")
    axB.text(len(it), r["S_typ"], " typical", fontsize=7, color=cT, ha="right", va="bottom",
             bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    axB.text(len(it), r["S0"], " frozen deficit", fontsize=7, color=cA, ha="right", va="top",
             bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    axB.set_xlabel("controller iteration"); axB.set_ylabel("selectivity")
    axB.set_title("b  Unrestricted actuator: a rate homeostat partially sharpens")
    axB.legend(fontsize=8, loc="center right")

    axC = axs[1, 0]
    axC.plot(it, r["R_rate"], color="#0072B2", lw=2, label="mean rate")
    axC.axhline(r["rho"], color="0.4", lw=1, ls="--", label=f"target ρ = {r['rho']:.2f}")
    axC.set_xlabel("controller iteration"); axC.set_ylabel("mean rate")
    axC.set_title(f"c  Rate reaches target ρ (moving w by {100*r['dw_rate']:.0f}%)")
    axC.legend(fontsize=8)

    axD = axs[1, 1]
    axD.hist(capture, bins=np.linspace(0, 1, 26), color="#009E73", alpha=0.85)
    axD.axvline(float(np.median(capture)), color=cA, lw=2,
                label=f"median = {np.median(capture):.2f}")
    axD.set_xlabel("|cos∠| — fraction of the repair direction visible to the rate error")
    axD.set_ylabel("cells")
    axD.set_title("d  Rate feedback sees part of the repair direction")
    axD.legend(fontsize=8)

    fig.suptitle("Controllability test: the single-cell orthogonality picture holds "
                 "only in an idealized limit",
                 fontsize=12, fontweight="bold")
    out = os.path.join(FIGDIR, "exp15_controllability.png")
    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")

    frac = (r["S_rate"][-1] - r["S0"]) / (r["S_typ"] - r["S0"] + 1e-12)
    print(f"[exp15] (A) angle ∠(∇rate, ∇selectivity): median={np.median(angles):.1f}° "
          f"(NOT 90°: anti-aligned), IQR=[{np.percentile(angles,25):.1f},"
          f"{np.percentile(angles,75):.1f}]°.")
    print(f"[exp15] (D) |cos| (repair direction seen by rate error): "
          f"median={np.median(capture):.3f} -- the scalar rate feedback is NOT blind to "
          f"structure.")
    print(f"[exp15] (B,C) UNRESTRICTED actuator from frozen deficit S0={r['S0']:.3f} "
          f"(typical {r['S_typ']:.3f}):")
    print(f"        rate homeostat: rbar {r['R_rate'][0]:.2f}->{r['R_rate'][-1]:.2f} "
          f"(target {r['rho']:.2f}); S {r['S0']:.3f}->{r['S_rate'][-1]:.3f} "
          f"(~{100*frac:.0f}% of the way to typical -- PARTIAL repair via thresholding).")
    print(f"        structure controller (same actuator): S {r['S0']:.3f}->"
          f"{r['S_struct'][-1]:.3f} (full repair).")
    print(f"[exp15] => the clean orthogonality/no-restoring-force picture is exact only in "
          f"an idealized limit; we claim it empirically for the full spiking model.")
    print(f"[exp15] saved {out}")


if __name__ == "__main__":
    main()
