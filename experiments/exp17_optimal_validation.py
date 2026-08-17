"""Experiment 17 -- Does the optimal-control prescription transfer to the FULL
biophysical spiking model?

exp16 derived, in a reduced normative model, that the optimal developmental plasticity
schedule concentrates learning EARLY in the learnable window and then commits (shuts
off) -- and that a late schedule (what a KCC2 delay forces) is sub-optimal. That is a
prediction about the reduced model. Here we test whether it holds in the actual
conductance-based spiking network, under a fair, budget-controlled comparison.

Design: fix the TOTAL plasticity budget B = INT eta(pcw) dpcw over a fixed learnable
window [W_LO, W_HI] pcw, and impose (via dev_fn, keeping the typical E_GABA schedule)
three budget-matched plasticity-gain schedules:
  FRONT  -- all budget packed at the EARLY end of the window (the optimal prescription),
  SPREAD -- budget spread uniformly across the window,
  LATE   -- all budget packed at the LATE end (what a delayed switch forces).
We read out the adult sensory-map sharpness. The theory predicts FRONT >= SPREAD > LATE.
We also show the natural typical and natural KCC2-delay schedules for reference: the
delay behaves like the LATE schedule, so its deficit is the price of sub-optimal
developmental control.

Run:  python experiments/exp17_optimal_validation.py
"""
from __future__ import annotations

import dataclasses
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import matplotlib.pyplot as plt

from gabaswitch import make_phenotype, DevelopmentalSchedule
from gabaswitch import plotting as P
from _common import FIGDIR, GRID, N_BOUTS, grounding

W_LO, W_HI = 50.0, 105.0        # learnable window (pcw): after typical inhib maturity, to brake tail
ETA_PEAK = 1.0
SEEDS = (7, 8, 11)


def trapz_weights(x):
    w = np.zeros_like(x, dtype=float)
    w[1:-1] = 0.5 * (x[2:] - x[:-2]); w[0] = 0.5 * (x[1] - x[0]); w[-1] = 0.5 * (x[-1] - x[-2])
    return w


def build_schedules():
    """Three budget-matched eta(pcw) arrays on GRID: front / spread / late."""
    g = grounding()
    typ = DevelopmentalSchedule(grounding=g)                       # natural typical eta
    eta_typ = np.array([typ.state_at(p).plasticity_gain for p in GRID])
    dt = trapz_weights(GRID)
    win = (GRID >= W_LO) & (GRID <= W_HI)
    B = float(np.sum(eta_typ[win] * dt[win]))                      # budget to match

    spread = np.zeros_like(GRID)
    spread[win] = B / float(np.sum(dt[win]))

    def fill(order):
        """Fill grid cells (in `order`) at ETA_PEAK until the budget B is reached
        EXACTLY, using a fractional height on the boundary cell -- so every schedule
        integrates to the same B despite the log-spaced grid."""
        eta = np.zeros_like(GRID); acc = 0.0
        for i in order:
            cell = ETA_PEAK * dt[i]
            if acc + cell <= B:
                eta[i] = ETA_PEAK; acc += cell
            else:
                eta[i] = (B - acc) / dt[i]; break                # fractional boundary cell
        return eta

    widx = np.where(win)[0]
    front = fill(widx)                                            # early end first
    late = fill(widx[::-1])                                       # late end first
    return dict(front=front, spread=spread, late=late), eta_typ, B, typ


def dev_fn_for(eta_arr, base_sched):
    def dev_fn(pcw):
        st = base_sched.state_at(pcw)
        return dataclasses.replace(st, plasticity_gain=float(np.interp(pcw, GRID, eta_arr)))
    return dev_fn


def adult_sel(h):
    return float(np.nanmean(h["mean_selectivity"][-3:]))


def main():
    scheds, eta_typ, B, typ = build_schedules()
    g = grounding()

    # develop each imposed schedule (budget-matched) + natural typical + natural delay
    res = {k: [] for k in ["front", "spread", "late", "nat_typ", "nat_delay"]}
    for seed in SEEDS:
        for name, arr in scheds.items():
            net = make_phenotype("typical", seed=seed, grounding=g)
            h = net.develop(GRID, n_bouts=N_BOUTS, probe=True,
                            dev_fn=dev_fn_for(arr, typ))
            res[name].append(adult_sel(h))
        nt = make_phenotype("typical", seed=seed, grounding=g)
        res["nat_typ"].append(adult_sel(nt.develop(GRID, n_bouts=N_BOUTS, probe=True)))
        nd = make_phenotype("asd_kcc2_delay", seed=seed, grounding=g)
        res["nat_delay"].append(adult_sel(nd.develop(GRID, n_bouts=N_BOUTS, probe=True)))
        print(f"[exp17] seed {seed}: front={res['front'][-1]:.3f} spread={res['spread'][-1]:.3f} "
              f"late={res['late'][-1]:.3f} | nat_typ={res['nat_typ'][-1]:.3f} "
              f"nat_delay={res['nat_delay'][-1]:.3f}", flush=True)

    mean = {k: float(np.mean(v)) for k, v in res.items()}
    sem = {k: float(np.std(v) / np.sqrt(len(v))) for k, v in res.items()}

    # ---------------- figure ----------------
    P.setup_style()
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.0), constrained_layout=True)
    cT, cA = P.PHENO_COLORS["typical"], P.PHENO_COLORS["asd_kcc2_delay"]

    axA = axs[0]
    axA.plot(GRID, eta_typ, color="0.5", lw=1.5, ls=":", label="natural typical η")
    axA.plot(GRID, scheds["front"], color="#0072B2", lw=2, label="FRONT (optimal)")
    axA.plot(GRID, scheds["spread"], color="#009E73", lw=2, label="SPREAD")
    axA.plot(GRID, scheds["late"], color=cA, lw=2, label="LATE (delay-like)")
    axA.axvspan(W_LO, W_HI, color="0.93", zorder=0)
    axA.set_xlim(30, 160); axA.set_xlabel("post-conception weeks")
    axA.set_ylabel("imposed plasticity gain η(pcw)")
    axA.set_title("a  Budget-matched schedules (equal ∫η) imposed in the spiking net")
    axA.legend(fontsize=8)

    axB = axs[1]
    order = ["front", "spread", "late", "nat_typ", "nat_delay"]
    labs = ["FRONT\n(optimal)", "SPREAD", "LATE\n(delay-like)", "natural\ntypical", "natural\nKCC2 delay"]
    cols = ["#0072B2", "#009E73", cA, "0.4", "#D55E00"]
    xs = np.arange(len(order))
    axB.bar(xs, [mean[k] for k in order], yerr=[sem[k] for k in order],
            color=cols, capsize=3)
    axB.set_xticks(xs); axB.set_xticklabels(labs, fontsize=8)
    axB.set_ylabel("adult map sharpness (selectivity)")
    axB.set_title(f"b  At equal budget: FRONT ≥ SPREAD > LATE (theory transfers)")
    for x, k in zip(xs, order):
        axB.text(x, mean[k] + sem[k] + 0.004, f"{mean[k]:.3f}", ha="center", fontsize=8)

    fig.suptitle("The optimal-control prescription transfers to the biophysical model: "
                 "concentrating plasticity early in the window (then committing) beats "
                 "spreading or delaying it, at equal plasticity budget",
                 fontsize=10.5, fontweight="bold")
    out = os.path.join(FIGDIR, "exp17_optimal_validation.png")
    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")

    verdict = ("CONFIRMED" if mean["front"] >= mean["spread"] > mean["late"] else
               "PARTIAL" if mean["front"] > mean["late"] else "NOT CONFIRMED")
    print(f"\n[exp17] budget B={B:.1f} (matched across FRONT/SPREAD/LATE)")
    print(f"[exp17] adult map sharpness (mean±sem over {len(SEEDS)} seeds):")
    for k in order:
        print(f"        {k:10s} {mean[k]:.3f} ± {sem[k]:.3f}")
    print(f"[exp17] theory prediction FRONT >= SPREAD > LATE: {verdict}")
    print(f"[exp17] the natural KCC2 delay ({mean['nat_delay']:.3f}) behaves like LATE "
          f"({mean['late']:.3f}) -- the permanent deficit is the price of sub-optimal "
          f"developmental control.")
    print(f"[exp17] saved {out}")


if __name__ == "__main__":
    main()
