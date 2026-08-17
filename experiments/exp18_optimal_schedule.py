"""Experiment 18 -- Computing the optimal developmental schedule DIRECTLY in the
biophysical spiking model (closing the loop with the theory).

exp16 derived the optimal plasticity schedule analytically in a reduced model; exp17
showed its qualitative prescription (front-load, then commit) transfers to the spiking
network. Here we go the whole way: we OPTIMISE the developmental plasticity schedule
directly in the full conductance-based model and ask two questions.

  1. Does the optimum found in the mechanistic model match the theory's shape
     (an early, single window)?
  2. Can rescheduling plasticity ALONE rescue a delayed brain, or is there a ceiling
     set by the (late-maturing) inhibitory substrate?

Method: at a fixed plasticity budget B (= the natural typical schedule's), we impose a
one-window schedule parameterised by (onset, width) -- height B/width, capped at 1 --
via dev_fn, and grid-search the adult map sharpness over (onset, width). We do this on
two substrates: a TYPICAL brain (normal E_GABA) and a DELAYED brain (KCC2 delay: E_GABA
matures late, so early plasticity acts on immature, still-depolarising inhibition). The
argmax is the model-optimal schedule; comparing the two substrates' optima and ceilings
answers question 2.

Run:  python experiments/exp18_optimal_schedule.py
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
from exp17_optimal_validation import trapz_weights

ONSETS = np.array([42.0, 50.0, 58.0, 66.0, 74.0, 84.0])
WIDTHS = np.array([16.0, 24.0, 34.0, 46.0, 60.0])
GRID_SEED = 7
VERIFY_SEEDS = (7, 8, 11)


def box_eta(onset, width, B):
    height = min(B / width, 1.0)
    return np.where((GRID >= onset) & (GRID <= onset + width), height, 0.0)


def dev_fn_for(eta_arr, base_sched):
    def dev_fn(pcw):
        st = base_sched.state_at(pcw)
        return dataclasses.replace(st, plasticity_gain=float(np.interp(pcw, GRID, eta_arr)))
    return dev_fn


def adult_sel(h):
    return float(np.nanmean(h["mean_selectivity"][-3:]))


def run_sched(eta_arr, base_sched, seed):
    net = make_phenotype("typical", seed=seed, grounding=grounding())
    return adult_sel(net.develop(GRID, n_bouts=N_BOUTS, probe=True,
                                 dev_fn=dev_fn_for(eta_arr, base_sched)))


def main():
    g = grounding()
    typ_sub = DevelopmentalSchedule(grounding=g)                     # typical E_GABA substrate
    del_sub = DevelopmentalSchedule(grounding=g, kcc2_delay_weeks=45.0)  # delayed substrate
    eta_typ = np.array([typ_sub.state_at(p).plasticity_gain for p in GRID])
    dt = trapz_weights(GRID)
    B = float(np.sum(eta_typ * dt))

    # grid-search the schedule in each substrate (1 seed for the landscape)
    landscapes = {}
    for name, sub in [("typical", typ_sub), ("delayed", del_sub)]:
        L = np.full((len(ONSETS), len(WIDTHS)), np.nan)
        for i, o in enumerate(ONSETS):
            for j, w in enumerate(WIDTHS):
                if o + w > GRID[-1]:
                    continue
                L[i, j] = run_sched(box_eta(o, w, B), sub, GRID_SEED)
            print(f"[exp18] {name} substrate, onset={o:.0f}: "
                  + " ".join(f"{L[i,j]:.3f}" for j in range(len(WIDTHS))), flush=True)
        landscapes[name] = L

    # optima + verification over more seeds
    def best(L):
        k = np.nanargmax(L); return np.unravel_index(k, L.shape)
    verdicts = {}
    for name, sub in [("typical", typ_sub), ("delayed", del_sub)]:
        bi, bj = best(landscapes[name])
        o_star, w_star = ONSETS[bi], WIDTHS[bj]
        sel = [run_sched(box_eta(o_star, w_star, B), sub, s) for s in VERIFY_SEEDS]
        verdicts[name] = dict(onset=o_star, width=w_star, sel=float(np.mean(sel)),
                              sem=float(np.std(sel) / np.sqrt(len(sel))))

    # reference: natural typical / natural delayed adult maps
    nat = {}
    for name, ph in [("nat_typ", "typical"), ("nat_delay", "asd_kcc2_delay")]:
        sel = [adult_sel(make_phenotype(ph, seed=s, grounding=g).develop(
            GRID, n_bouts=N_BOUTS, probe=True)) for s in VERIFY_SEEDS]
        nat[name] = dict(sel=float(np.mean(sel)), sem=float(np.std(sel) / np.sqrt(len(sel))))

    # ---------------- figure ----------------
    P.setup_style()
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 9.2), constrained_layout=True)
    cT, cA = P.PHENO_COLORS["typical"], P.PHENO_COLORS["asd_kcc2_delay"]

    for ax, name in [(axs[0, 0], "typical"), (axs[0, 1], "delayed")]:
        L = landscapes[name]
        im = ax.imshow(L, origin="lower", aspect="auto", cmap="viridis",
                       extent=[WIDTHS[0], WIDTHS[-1], ONSETS[0], ONSETS[-1]])
        bi, bj = best(L)
        ax.scatter([WIDTHS[bj]], [ONSETS[bi]], s=120, marker="*", color="w",
                   edgecolors="k", zorder=5)
        fig.colorbar(im, ax=ax, label="adult map sharpness")
        ax.set_xlabel("window width (pcw)"); ax.set_ylabel("window onset (pcw)")
        ax.set_title(f"{'A' if name=='typical' else 'B'}  Optimise schedule in the "
                     f"{name} substrate  (★ = model-optimal)")

    axC = axs[1, 0]
    for name, sub, col in [("typical", typ_sub, cT), ("delayed", del_sub, cA)]:
        v = verdicts[name]
        axC.plot(GRID, box_eta(v["onset"], v["width"], B), color=col, lw=2.2,
                 label=f"{name}-substrate optimum (onset {v['onset']:.0f}, w {v['width']:.0f})")
    axC.plot(GRID, eta_typ, color="0.5", lw=1.4, ls=":", label="natural typical η")
    axC.set_xlim(30, 160); axC.set_xlabel("post-conception weeks")
    axC.set_ylabel("optimal plasticity gain η(pcw)")
    axC.set_title("c  Model-optimal schedules: early wide windows; the delayed one opens later")
    axC.legend(fontsize=7.5)

    axD = axs[1, 1]
    bars = [("natural\ntypical", nat["nat_typ"], "0.4"),
            ("optimal\n(typ substrate)", verdicts["typical"], cT),
            ("optimal\n(delay substrate)", verdicts["delayed"], "#E69F00"),
            ("natural\nKCC2 delay", nat["nat_delay"], cA)]
    xs = np.arange(len(bars))
    axD.bar(xs, [b[1]["sel"] for b in bars], yerr=[b[1]["sem"] for b in bars],
            color=[b[2] for b in bars], capsize=3)
    axD.set_xticks(xs); axD.set_xticklabels([b[0] for b in bars], fontsize=8)
    axD.set_ylabel("adult map sharpness")
    axD.set_title("d  Optimal rescheduling recovers a delayed brain -- up to a ceiling")
    for x, b in zip(xs, bars):
        axD.text(x, b[1]["sel"] + b[1]["sem"] + 0.004, f"{b[1]['sel']:.3f}", ha="center", fontsize=8)

    fig.suptitle("The optimal developmental schedule computed DIRECTLY in the biophysical "
                 "model is an early, broad window; the delayed brain must reopen it later, "
                 "and doing so rescues most (not all) of the deficit -- a substrate-set ceiling",
                 fontsize=10.0, fontweight="bold")
    out = os.path.join(FIGDIR, "exp18_optimal_schedule.png")
    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")

    print(f"\n[exp18] budget B={B:.1f}")
    for name in ("typical", "delayed"):
        v = verdicts[name]
        print(f"[exp18] {name} substrate: model-optimal onset={v['onset']:.0f} "
              f"width={v['width']:.0f} -> adult map {v['sel']:.3f} ± {v['sem']:.3f}")
    print(f"[exp18] references: natural typical={nat['nat_typ']['sel']:.3f}, "
          f"natural KCC2 delay={nat['nat_delay']['sel']:.3f}")
    ceil = verdicts['typical']['sel']                          # optimal-typical = achievable ceiling
    od, nd = verdicts['delayed']['sel'], nat['nat_delay']['sel']
    closed = (od - nd) / (ceil - nd + 1e-9)                    # gap closed toward the optimum
    print(f"[exp18] DECOMPOSITION of the delay deficit (ceiling = optimal typical {ceil:.3f}):")
    print(f"        natural delay {nd:.3f} -> optimal-rescheduled delay {od:.3f} "
          f"(past natural typical {nat['nat_typ']['sel']:.3f}); closes {100*closed:.0f}% of the "
          f"gap to the optimal-typical ceiling.")
    print(f"        => most of the 'permanent' deficit is a TIMING problem (rescuable by "
          f"reopening the window at onset {verdicts['delayed']['onset']:.0f} pcw, past the "
          f"natural brake); the residual {100*(1-closed):.0f}% is the genuine SUBSTRATE cost "
          f"of delayed inhibition (needs fixing the switch itself).")
    print(f"[exp18] saved {out}")


if __name__ == "__main__":
    main()
