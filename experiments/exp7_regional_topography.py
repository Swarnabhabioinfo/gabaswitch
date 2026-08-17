"""Experiment 7 -- Regional heterogeneity: which networks collapse first.

Exp 6 perturbed every region equally. Here each Desikan-Killiany node inherits
its *own* developmental timing from BrainSpan (the maturation midpoint of its
"Late" gene archetype, per anatomical area). Because a fixed KCC2 delay does more
damage to an early, short critical period than to a protracted one, the
per-region deficit -- measured from the Project-1 spiking model as a function of
critical-period closure age -- is largest for early-maturing **primary sensory /
somatomotor** cortex and smallest for late-maturing **prefrontal / default-mode**
cortex.

Feeding that heterogeneous atypicality map into the whole-brain model turns the
generic "long-range hypoconnectivity" of Exp 6 into a **topographic prediction**:
the functional networks that lose the most connectivity are the earliest-maturing
sensory networks -- a qualitative, falsifiable hypothesis for ABIDE / dHCP data.

Run:  python experiments/exp7_regional_topography.py
"""

from __future__ import annotations

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import matplotlib.pyplot as plt

from gabaswitch import connectome as C
from gabaswitch import regional as R
from gabaswitch import plotting as P
from _common import FIGDIR, run_phenotype

N_SEEDS = 6
DURATION_S = 300.0
BRAKES = [55.0, 62.0, 72.0, 85.0, 100.0, 115.0]     # critical-period closure grid

NET_COLORS = {
    "Visual": "#781286", "Somatomotor": "#4682B4", "DorsalAttn": "#00760E",
    "Salience": "#C43AFA", "Limbic": "#b8a000", "Control": "#E69422",
    "Default": "#CD3E4E",
}


def deficit_curve():
    """Spiking-model adult-selectivity deficit as a function of brake age."""
    grid = np.unique(np.round(np.concatenate([
        np.geomspace(20, 40, 5), np.geomspace(42, 120, 13),
        np.geomspace(130, 450, 6)]), 1))
    defs = []
    for brake in BRAKES:
        st = np.nanmean(run_phenotype("typical", grid=grid,
                                      brake_close_pcw=brake)["mean_selectivity"][-3:])
        sd = np.nanmean(run_phenotype("asd_kcc2_delay", grid=grid,
                                      brake_close_pcw=brake)["mean_selectivity"][-3:])
        defs.append(max(0.0, (st - sd) / st))
    return np.array(BRAKES), np.array(defs)


def mean_fc(net, seeds, **kw):
    return np.mean([net.simulate_bold_fc(duration_s=DURATION_S, seed=s, **kw)[0]
                    for s in seeds], axis=0)


def main():
    P.setup_style()

    # 1. per-region deficit from BrainSpan timing + spiking deficit(brake) curve
    brake_grid, def_grid = deficit_curve()
    midpoints = R.brainspan_area_midpoints()
    mat = R.dk_maturation_pcw(midpoints)
    brake_node = R.maturation_to_brake(mat)
    deficit_node = R.deficit_from_brake(brake_node, brake_grid, def_grid)
    nets = R.node_networks()
    a_reg = deficit_node / deficit_node.max()            # per-node atypicality [0,1]
    detune, noise = C.atypicality_gains(1.0, 1.0 - deficit_node.max())

    # 2. whole-brain FC: typical, uniform-ASD (Exp-6 style), regional-ASD
    SC, dist, hemi, homotopic, names = C.make_structural_connectivity(seed=0)
    cats = C.pair_categories(dist, hemi, homotopic)
    net = C.HopfConnectome(SC, G=1.0)
    seeds = list(range(1, 1 + N_SEEDS))
    FCt = mean_fc(net, seeds)
    FCu = mean_fc(net, seeds, atypicality=np.ones(net.N), detune=detune, noise_gain=noise)
    FCr = mean_fc(net, seeds, atypicality=a_reg, detune=detune, noise_gain=noise)

    net_t = R.network_mean_fc(FCt, nets)
    net_u = R.network_mean_fc(FCu, nets)
    net_r = R.network_mean_fc(FCr, nets)
    order = sorted(R.NETWORKS, key=lambda n: -(net_t[n] - net_r[n]) / net_t[n])

    # per-network mean atypicality
    net_atyp = {n: float(a_reg[nets == n].mean()) for n in R.NETWORKS}

    # ---------------------------------------------------------------- figure
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 9), constrained_layout=True)

    # A  atypicality vs region maturation, coloured by network
    ax = axs[0, 0]
    for n in R.NETWORKS:
        m = nets == n
        ax.scatter(mat[m], a_reg[m], s=45, color=NET_COLORS[n], label=n,
                   edgecolors="0.3", linewidths=0.4)
    ax.set_xscale("log")
    P.loglabels(ax, [30, 100, 300])
    ax.set_xlabel("region maturation age (pcw, BrainSpan, log)")
    ax.set_ylabel("atypicality (local perturbation)")
    ax.set_title("a  Early-maturing regions are most vulnerable")
    ax.legend(fontsize=7, ncol=2, loc="upper right")

    # B  per-network atypicality (sorted)
    ax = axs[0, 1]
    o2 = sorted(R.NETWORKS, key=lambda n: -net_atyp[n])
    ax.barh([n for n in o2][::-1], [net_atyp[n] for n in o2][::-1],
            color=[NET_COLORS[n] for n in o2][::-1])
    ax.set_xlabel("mean atypicality")
    ax.set_title("b  Vulnerability by network")

    # C  within-network FC: typical vs regional-ASD
    ax = axs[1, 0]
    x = np.arange(len(order))
    ax.bar(x - 0.2, [net_t[n] for n in order], 0.4, color="0.6", label="Typical")
    ax.bar(x + 0.2, [net_r[n] for n in order], 0.4,
           color=[NET_COLORS[n] for n in order], label="ASD (regional)")
    ax.set_xticks(x); ax.set_xticklabels(order, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("within-network FC")
    ax.set_title("c  Sensory networks lose the most FC")
    ax.legend(fontsize=8)

    # D  regional vs uniform FC drop per network
    ax = axs[1, 1]
    drop_r = [(net_t[n] - net_r[n]) / net_t[n] * 100 for n in order]
    drop_u = [(net_t[n] - net_u[n]) / net_t[n] * 100 for n in order]
    ax.plot(range(len(order)), drop_r, "o-", color="#D55E00", lw=2,
            label="regional (BrainSpan-driven)")
    ax.plot(range(len(order)), drop_u, "s--", color="0.5", lw=1.6,
            label="uniform (Exp 6)")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("within-network FC drop (%)")
    ax.set_title("d  Regional model predicts a vulnerability gradient")
    ax.legend(fontsize=8)

    fig.suptitle("Regional heterogeneity: BrainSpan timing predicts which "
                 "networks desynchronise first", fontsize=12.5, fontweight="bold")
    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, "exp7_regional_topography.png")
    fig.savefig(out, bbox_inches="tight")

    print("[exp7] deficit(brake): " +
          ", ".join(f"{int(b)}w:{d*100:.0f}%" for b, d in zip(brake_grid, def_grid)))
    print("[exp7] per-network atypicality (desc): " +
          ", ".join(f"{n}:{net_atyp[n]:.2f}" for n in o2))
    print("[exp7] within-network FC drop %% (regional): " +
          ", ".join(f"{n}:{(net_t[n]-net_r[n])/net_t[n]*100:.0f}" for n in order))
    print(f"[exp7] most affected: {order[0]}  least affected: {order[-1]}")
    print(f"[exp7] saved {out}")


if __name__ == "__main__":
    main()
