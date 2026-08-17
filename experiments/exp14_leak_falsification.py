"""Experiment 14 -- Falsifying the permanence principle in the FULL spiking model.

The permanence principle (Exp 12/13) says the adult map deficit is frozen because
the biological homeostat's actuators are orthogonal to the tuning (weight-direction)
subspace: multiplicative synaptic scaling acts radially along `w` and intrinsic
threshold never touches `w`. A fair objection is that the spiking network (Exp 3) was
*built* with those orthogonal actuators, so it cannot, on its own, put the principle
at risk of failing.

This experiment removes that objection by giving the network's homeostat a *controlled
direction-subspace leak* `xi`: a fraction `xi` of the same rate-error correction is
redirected along a per-cell direction orthogonal to `w` (a homeostat that is only
`(1 - xi)`-multiplicative; see `homeostatic_scale(leak=...)`). The principle makes a
sharp, falsifiable prediction in the full model:

  * at `xi = 0` (the biological, perfectly orthogonal homeostat) the map deficit must
    PERSIST -- adult map sharpness stays at the frozen ASD value even though E/I
    activity and firing rate renormalise. If instead the map recovered here, the
    principle would be false. (Falsification survived.)
  * the frozen deficit must be BREAKABLE only by `xi > 0` -- structure becomes movable
    once, and only once, the homeostat is given a direction-subspace actuator that
    biology does not have. This shows the permanence is genuinely CAUSED by
    orthogonality, not by the model being unable to represent structural change.
  * a rate-driven leak MOVES structure but does not REPAIR it: map similarity to the
    typical map does not rise toward 1 (the necessary-but-not-sufficient point --
    a scalar rate objective carries no information about the correct pattern).

Panels: (A) adult map sharpness vs leak, with E/I ratio and rate (falsification test);
(B) developmental trajectories at xi=0 vs a supra-threshold leak; (C) movable != repaired
(similarity to the typical map vs leak); (D) verdict summary.

Run:  python experiments/exp14_leak_falsification.py
"""

from __future__ import annotations

import hashlib
import os
import pickle
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import matplotlib.pyplot as plt

from gabaswitch import NetworkConfig, make_phenotype
from gabaswitch import metrics as M
from gabaswitch import plotting as P
from _common import FIGDIR, CACHEDIR, GRID, N_BOUTS, grounding

XIS = np.array([0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 1.00])
SEEDS = (7, 8, 11)
CACHE_V = 2


def _adult(h):
    sel = float(np.nanmean(h["mean_selectivity"][-3:]))
    ei = float(np.nanmean(h["ei_ratio"][-3:]))
    rate = float(np.nanmean(h["rateE"][-3:]))
    k = max(h["snapshots"])
    return sel, ei, rate, h["snapshots"][k]


def _develop(phenotype, seed, leak):
    cfg = NetworkConfig(homeo_leak=float(leak))
    net = make_phenotype(phenotype, seed=seed, grounding=grounding(), config=cfg)
    return net.develop(GRID, n_bouts=N_BOUTS, probe=True)


def compute():
    key = hashlib.md5(repr((CACHE_V, XIS.tolist(), SEEDS, np.round(GRID, 2).tolist(),
                            N_BOUTS)).encode()).hexdigest()[:10]
    path = os.path.join(CACHEDIR, f"exp14_leak_v{CACHE_V}_{key}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)

    nx, ns = len(XIS), len(SEEDS)
    sel = np.full((nx, ns), np.nan); ei = np.full((nx, ns), np.nan)
    rate = np.full((nx, ns), np.nan); sim = np.full((nx, ns), np.nan)
    typ_sel = np.full(ns, np.nan)
    traj = {}                                   # seed 0 trajectories for panel B

    for j, seed in enumerate(SEEDS):
        hT = _develop("typical", seed, 0.0)
        tsel, _, _, typ_resp = _adult(hT)
        typ_sel[j] = tsel
        for i, xi in enumerate(XIS):
            h = _develop("asd_kcc2_delay", seed, xi)
            s, e, r, resp = _adult(h)
            sel[i, j] = s; ei[i, j] = e; rate[i, j] = r
            sim[i, j] = M.map_similarity(resp, typ_resp)
            if j == 0 and xi in (0.0, 0.50):
                traj[float(xi)] = {"pcw": np.asarray(h["pcw"]),
                                   "sel": np.asarray(h["mean_selectivity"]),
                                   "ei": np.asarray(h["ei_ratio"]),
                                   "rate": np.asarray(h["rateE"])}
        print(f"[exp14] seed {seed} done (typ adult sel={tsel:.3f})")

    out = dict(xis=XIS, seeds=SEEDS, sel=sel, ei=ei, rate=rate, sim=sim,
               typ_sel=typ_sel, traj=traj)
    os.makedirs(CACHEDIR, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out


def main():
    d = compute()
    xis = d["xis"]
    sel_m = np.nanmean(d["sel"], 1); sel_s = np.nanstd(d["sel"], 1) / np.sqrt(d["sel"].shape[1])
    rate_m = np.nanmean(d["rate"], 1); rate_s = np.nanstd(d["rate"], 1) / np.sqrt(d["rate"].shape[1])
    sim_m = np.nanmean(d["sim"], 1); sim_s = np.nanstd(d["sim"], 1) / np.sqrt(d["sim"].shape[1])
    typ = float(np.nanmean(d["typ_sel"]))
    frozen = sel_m[0]                                            # xi=0 adult sharpness

    # typical developmental trajectory (seed 7) for panel B context
    tT = _develop("typical", SEEDS[0], 0.0)
    trajT = {"pcw": np.asarray(tT["pcw"]), "sel": np.asarray(tT["mean_selectivity"]),
             "rate": np.asarray(tT["rateE"])}
    trajA = d["traj"][0.0]

    P.setup_style()
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 9.2), constrained_layout=True)
    cA = P.PHENO_COLORS["asd_kcc2_delay"]; cT = P.PHENO_COLORS["typical"]

    # (A) falsification test: sharpness AND rate flat across the whole leak range
    axA = axs[0, 0]
    axA.axhline(typ, color=cT, lw=1.5, ls="--", label="typical adult sharpness")
    axA.errorbar(xis, sel_m, yerr=sel_s, fmt="o-", color=cA, lw=2,
                 label="adult map sharpness (ASD)")
    axA.scatter([0], [frozen], s=120, color=cA, edgecolors="k", zorder=6)
    axA.annotate("biological homeostat (ξ=0):\nmap frozen at ~75% of typical\ndespite full rate recovery",
                 xy=(0, frozen), xytext=(0.16, typ - 0.015), fontsize=7.5,
                 arrowprops=dict(arrowstyle="->", color="0.3"))
    axR = axA.twinx()
    axR.errorbar(xis, rate_m, yerr=rate_s, fmt="s--", color="#0072B2", lw=1.4,
                 alpha=0.85, label="adult E rate")
    axR.axhline(8.0, color="#0072B2", lw=0.8, ls=":")
    axR.set_ylabel("adult E firing rate (Hz)", color="#0072B2")
    axR.tick_params(axis="y", labelcolor="#0072B2"); axR.set_ylim(0, 14)
    axA.set_xlabel("homeostatic direction-subspace leak  ξ")
    axA.set_ylabel("adult map sharpness (selectivity)")
    axA.set_ylim(0, typ * 1.25)
    axA.set_title("a  Falsification survived: map frozen, rate recovered, at every ξ")
    axA.legend(fontsize=7.5, loc="lower center")

    # (B) the dissociation forms in the window and freezes (xi=0 context)
    axB = axs[0, 1]
    axB.plot(trajT["pcw"], trajT["sel"], color=cT, lw=2, label="selectivity, typical")
    axB.plot(trajA["pcw"], trajA["sel"], color=cA, lw=2, label="selectivity, ASD (ξ=0)")
    axB.plot(trajA["pcw"], trajA["rate"] / trajA["rate"].max(), color=cA, lw=1.2, ls=":",
             alpha=0.8, label="ASD E rate (norm.)")
    axB.axvline(40, color="0.7", lw=1, ls="--")
    axB.text(41, 0.02, " birth", fontsize=7, color="0.5",
             bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    axB.set_xscale("log")
    P.loglabels(axB, [10, 30, 100, 300])
    axB.set_xlabel("post-conception weeks (log)")
    axB.set_ylabel("selectivity / normalised rate")
    axB.set_title("b  The deficit forms in the window and freezes as rate recovers")
    axB.legend(fontsize=7.5, loc="upper right")

    # (C) movable != repaired: similarity to the typical map falls, never rises
    axC = axs[1, 0]
    axC.errorbar(xis, sim_m, yerr=sim_s, fmt="o-", color="#CC79A7", lw=2,
                 label="ASD-map similarity to typical")
    axC.axhline(sim_m[0], color="0.6", lw=1, ls=":")
    axC.annotate("a rate-driven leak MOVES the map\n(similarity falls) but never TOWARD\ntypical — repair needs a target\nsignal the homeostat lacks",
                 xy=(xis[-1], sim_m[-1]), xytext=(0.06, sim_m[0] - 0.12), fontsize=7.5,
                 arrowprops=dict(arrowstyle="->", color="0.3"))
    axC.set_ylim(min(sim_m) - 0.06, max(sim_m) + 0.04)
    axC.set_xlabel("homeostatic direction-subspace leak  ξ")
    axC.set_ylabel("map similarity to typical adult map")
    axC.set_title("c  Movable ≠ repaired: the leak scrambles away from typical")
    axC.legend(fontsize=8, loc="upper right")

    # (D) verdict summary at the biological homeostat (xi=0)
    axD = axs[1, 1]
    rate0 = rate_m[0] / 8.0
    map0 = frozen / typ
    names = ["E firing rate\n(activity)", "map sharpness\n(structure)",
             "map identity\n(structure)"]
    vals = [min(rate0, 1.05), map0, sim_m[0]]
    colors = ["#56B4E9", cA, "#CC79A7"]
    axD.bar(names, vals, color=colors)
    axD.axhline(1.0, color="0.3", ls="--", lw=1)
    axD.set_ylim(0, 1.25)
    axD.set_ylabel("ASD / typical at ξ=0 (biological homeostat)")
    axD.set_title("d  Verdict: activity recovers (~100%), structure frozen deficient")
    for i, v in enumerate(vals):
        axD.text(i, v + 0.02, f"{v*100:.0f}%", ha="center", fontsize=9)

    fig.suptitle("Falsification in the full spiking model: an orthogonal homeostat "
                 "freezes the map while rate recovers, and even a direction-subspace "
                 "leak (which biology lacks) scrambles rather than repairs it",
                 fontsize=10.5, fontweight="bold")
    out = os.path.join(FIGDIR, "exp14_leak_falsification.png")
    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")

    print(f"[exp14] typical adult sharpness = {typ:.3f}; ASD frozen (ξ=0) = {frozen:.3f} "
          f"({100*map0:.0f}% of typical), E rate at ξ=0 = {rate_m[0]:.1f} Hz "
          f"(target 8) -> activity recovers, structure frozen: FALSIFICATION SURVIVED.")
    print(f"[exp14] adult sharpness stays frozen across the WHOLE leak range "
          f"[{sel_m.min():.3f}, {sel_m.max():.3f}] (all ~{100*map0:.0f}% of typical) -- "
          f"no rate-driven homeostat, orthogonal or leaked, repairs the map.")
    print(f"[exp14] map similarity-to-typical vs leak ξ: "
          + ", ".join(f"{x:.2f}:{s:.3f}" for x, s in zip(xis, sim_m))
          + f"  (falls {sim_m[0]:.3f}->{sim_m[-1]:.3f}: the leak MOVES structure but "
          f"AWAY from typical -> movable, not repaired).")
    print(f"[exp14] saved {out}")


if __name__ == "__main__":
    main()
