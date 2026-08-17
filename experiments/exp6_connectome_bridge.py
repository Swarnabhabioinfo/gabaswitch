"""Experiment 6 -- From the cellular GABA switch to whole-brain hypoconnectivity.

The capstone: does a *local* developmental delay, applied identically to every
region, propagate up to the network scale as the **long-range functional
hypoconnectivity** seen in autistic fMRI?

Pipeline:
1. Run the Project-1 spiking model -> the KCC2-delay's permanent **map-selectivity
   deficit** (typical vs ASD adult sharpness).
2. Map that single micro-scale number to a local-dynamics perturbation
   (intrinsic-frequency dispersion + variability) via ``atypicality_gains``.
3. Wire 68 Hopf neural masses on a Desikan-Killiany-like structural connectome,
   apply the perturbation to *all* nodes, and simulate resting-state activity.
4. HRF-filter to BOLD, compute the functional-connectivity matrix, and compare a
   "typical" brain to an "ASD" brain.

Result: because inter-areal coupling falls with distance, the local detuning
desynchronises weakly-coupled **long-range / inter-hemispheric** pairs far more
than strongly-coupled local ones -- long-range hypoconnectivity emerges from a
purely cellular delay.

Run:  python experiments/exp6_connectome_bridge.py
"""

from __future__ import annotations

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import matplotlib.pyplot as plt

from gabaswitch import connectome as C
from gabaswitch import plotting as P
from _common import FIGDIR, run_phenotype

N_SEEDS = 6
DURATION_S = 300.0
G = 1.0


def mean_fc(net, seeds, **kw):
    return np.mean([net.simulate_bold_fc(duration_s=DURATION_S, seed=s, **kw)[0]
                    for s in seeds], axis=0)


def main():
    P.setup_style()

    # 1-2. micro-scale deficit -> macro perturbation ------------------------
    sel_typ = float(np.nanmean(run_phenotype("typical")["mean_selectivity"][-3:]))
    sel_asd = float(np.nanmean(
        run_phenotype("asd_kcc2_delay")["mean_selectivity"][-3:]))
    detune, noise = C.atypicality_gains(sel_typ, sel_asd)
    deficit = (sel_typ - sel_asd) / sel_typ

    # 3. structural connectome + whole-brain model --------------------------
    SC, dist, hemi, homotopic, names = C.make_structural_connectivity(seed=0)
    cats = C.pair_categories(dist, hemi, homotopic)
    iu = cats["iu"]
    net = C.HopfConnectome(SC, G=G)
    seeds = list(range(1, 1 + N_SEEDS))
    atyp = np.ones(net.N)

    FCt = mean_fc(net, seeds)
    FCa = mean_fc(net, seeds, atypicality=atyp, detune=detune, noise_gain=noise)
    st, sa = C.fc_summary(FCt, cats), C.fc_summary(FCa, cats)
    fc_sc = np.corrcoef(FCt[iu], SC[iu])[0, 1]

    # distance-binned FC
    d = dist[iu]
    edges = np.percentile(d, np.linspace(0, 100, 7))
    centers, fct_d, fca_d = [], [], []
    for b in range(len(edges) - 1):
        m = (d >= edges[b]) & (d <= edges[b + 1])
        centers.append(0.5 * (edges[b] + edges[b + 1]))
        fct_d.append(FCt[iu][m].mean())
        fca_d.append(FCa[iu][m].mean())

    # ---------------------------------------------------------------- figure
    fig = plt.figure(figsize=(13.5, 8), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    cT, cA = P.PHENO_COLORS["typical"], P.PHENO_COLORS["asd_kcc2_delay"]
    Nh = net.N // 2

    def draw_matrix(ax, M, title, cmap="magma", vmin=None, vmax=None):
        im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.axhline(Nh - 0.5, color="w", lw=0.6); ax.axvline(Nh - 0.5, color="w", lw=0.6)
        ax.set_xticks([Nh / 2, Nh + Nh / 2]); ax.set_xticklabels(["L", "R"])
        ax.set_yticks([Nh / 2, Nh + Nh / 2]); ax.set_yticklabels(["L", "R"])
        ax.set_title(title)
        return im

    # A structural connectome
    axA = fig.add_subplot(gs[0, 0])
    imA = draw_matrix(axA, np.log10(SC + SC[SC > 0].min()),
                      "a  Surrogate connectome (DK-68, distance rule)", cmap="viridis")
    fig.colorbar(imA, ax=axA, fraction=0.046, pad=0.02).set_label("log SC weight")

    # B / C functional connectivity
    vmax = max(np.nanpercentile(FCt, 98), np.nanpercentile(FCa, 98))
    FCt_v = FCt.copy(); np.fill_diagonal(FCt_v, np.nan)
    FCa_v = FCa.copy(); np.fill_diagonal(FCa_v, np.nan)
    axB = fig.add_subplot(gs[0, 1])
    draw_matrix(axB, FCt_v, "b  FC — Typical", cmap="magma", vmin=0, vmax=vmax)
    axC = fig.add_subplot(gs[0, 2])
    imC = draw_matrix(axC, FCa_v, "c  FC — ASD (KCC2 delay)", cmap="magma",
                      vmin=0, vmax=vmax)
    fig.colorbar(imC, ax=axC, fraction=0.046, pad=0.02).set_label("FC (Pearson r)")

    # D FC vs distance
    axD = fig.add_subplot(gs[1, 0])
    axD.plot(centers, fct_d, "o-", color=cT, label="Typical")
    axD.plot(centers, fca_d, "s-", color=cA, label="ASD")
    axD.set_xlabel("inter-regional distance (mm)")
    axD.set_ylabel("mean FC")
    axD.set_title("d  Hypoconnectivity grows with distance")
    axD.legend(fontsize=8)

    # E FC by anatomical class
    axE = fig.add_subplot(gs[1, 1])
    keys = ["short_intra", "long_intra", "homotopic", "heterotopic"]
    labels = ["short\nlocal", "long\nintra", "homotopic\ninter", "hetero\ninter"]
    xpos = np.arange(len(keys))
    axE.bar(xpos - 0.2, [st[k] for k in keys], 0.4, color=cT, label="Typical")
    axE.bar(xpos + 0.2, [sa[k] for k in keys], 0.4, color=cA, label="ASD")
    for i, k in enumerate(keys):
        drop = (st[k] - sa[k]) / st[k] * 100
        axE.text(i, max(st[k], sa[k]) + 0.01, f"-{drop:.0f}%", ha="center",
                 fontsize=8, color=cA)
    axE.set_xticks(xpos); axE.set_xticklabels(labels, fontsize=8)
    axE.set_ylabel("mean FC")
    axE.set_ylim(0, max(st[k] for k in keys) * 1.30)
    axE.set_title("e  Long-range classes lose the most")
    axE.legend(fontsize=8, loc="upper center", ncol=2)

    # F FC change matrix (ASD - Typical)
    axF = fig.add_subplot(gs[1, 2])
    diff = FCa - FCt; np.fill_diagonal(diff, 0.0)
    lim = np.nanpercentile(np.abs(diff), 98)
    imF = draw_matrix(axF, diff, "f  FC change (ASD − Typical)", cmap="RdBu_r",
                      vmin=-lim, vmax=lim)
    fig.colorbar(imF, ax=axF, fraction=0.046, pad=0.02).set_label("Δ FC")

    fig.suptitle("From the cellular GABA switch to whole-brain long-range "
                 f"hypoconnectivity  (micro deficit {deficit*100:.0f}% → "
                 f"detune {detune:.2f})", fontsize=12.5, fontweight="bold")
    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, "exp6_connectome_bridge.png")
    fig.savefig(out, bbox_inches="tight")

    lr = np.mean([(st[k] - sa[k]) / st[k] for k in ["long_intra", "heterotopic",
                                                    "interhemispheric"]]) * 100
    loc = np.mean([(st[k] - sa[k]) / st[k] for k in ["short_intra",
                                                     "homotopic"]]) * 100
    print(f"[exp6] micro: sel typ={sel_typ:.3f} asd={sel_asd:.3f} "
          f"(deficit {deficit*100:.0f}%) -> detune={detune:.3f} noise={noise:.3f}")
    print(f"[exp6] FC-SC correspondence (typical) = {fc_sc:.3f}")
    print(f"[exp6] mean FC: typ={st['all']:.3f} asd={sa['all']:.3f}")
    print(f"[exp6] FC drop -- LOCAL (short+homotopic) {loc:.0f}%  vs  "
          f"LONG-RANGE (long+inter) {lr:.0f}%  -> long-range hypoconnectivity")
    print(f"[exp6] inter-hemispheric FC: typ={st['interhemispheric']:.3f} "
          f"asd={sa['interhemispheric']:.3f} "
          f"(-{(st['interhemispheric']-sa['interhemispheric'])/st['interhemispheric']*100:.0f}%)")
    print(f"[exp6] saved {out}")


if __name__ == "__main__":
    main()
