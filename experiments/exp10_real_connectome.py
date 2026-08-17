"""Experiment 10 -- Real HCP connectome + spatially-rigorous test of timing vs topology.

Exp 6-9 ran the whole-brain model on a *surrogate* connectome, which has no real
hub topology and so cannot test the topological hub-vulnerability hypothesis. Here
we use a **real HCP group-consensus diffusion connectome** (Hansen et al. 2023,
Schaefer-100; parcel order verified vs ABIDE at edgewise r=0.83) and test, with
proper controls, whether developmental **timing** or real topological **hub-ness**
predicts the spatial pattern of ASD hypoconnectivity.

Controls that matter (and that flipped the conclusion):
* **Spin test** (2000 per-hemisphere rotations) for spatial autocorrelation --
  parametric p-values on smooth brain maps are anticonservative.
* **Stable prediction** -- the model FC drop is averaged over 40 simulation seeds,
  because at 8 seeds the significance flips with the noise draw.
* **Two cohorts** -- ABIDE-I (n=1102) and an independent second cohort, ABIDE-II (n=300).
* **Model-free reference** -- the raw BrainSpan timing / participation maps.

Honest outcome (after an independent adversarial audit + method corrections --
bijective spherical spin, both cohorts motion-controlled):
* **Topological hub-ness ALONE: not supported** -- null in both cohorts and across
  eight centrality metrics (audited); it adds no independent signal.
* **Composite timing+hub: a WEAK, positive, directionally-consistent association** --
  robustly spin-significant in the independent ABIDE-II cohort (r~0.24-0.37, p<=0.003) but
  only BORDERLINE in the larger ABIDE-I (r~0.09-0.14, p~0.03-0.06 across seed sets).
  The signal is carried by developmental timing; hub-weighting sharpens the
  parcel-level structure but adds nothing on its own.
* A reproducible ASD spatial pattern exists (the two cohorts agree, r~0.41).
* Verdict: **suggestive but not conclusive.** Hub-alone is rejected; a
  timing-dominated signal hovers at the significance threshold in the higher-powered
  cohort. It warrants a properly pre-registered, independent-cohort test -- not a
  claim of a validated predictor. NB the composite variant was chosen from an
  exploratory sweep and the pre-registration here is attestation-only (see
  PREREGISTRATION.md), so the ABIDE-II result is an external-predictor test, not a
  formal held-out confirmation.

Run:  python experiments/exp10_real_connectome.py
"""

from __future__ import annotations

import glob
import os
import re
import sys
import warnings

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from scipy.optimize import linear_sum_assignment

from gabaswitch import connectome as CN
from gabaswitch import regional as R
from gabaswitch import plotting as P
from _common import FIGDIR
import exp8_abide_validation as e8

OBJ2 = os.environ.get("NEUROGEN_DATA", "/DATA/NeuroGen-4D-Starter/Objective 2")
CENTROIDS = os.path.join(OBJ2, "rigorous/results/schaefer_centroids.npy")
N_SEEDS = 40
N_SPIN = 2000
NET_COLORS = e8.NET_COLORS


def parc_hypoconnectivity(tsdir, phenopath, net_labels):
    ph = pd.read_csv(phenopath, encoding="latin-1", low_memory=False)
    ph.columns = [c.strip() for c in ph.columns]
    ph = ph[["SUB_ID", "DX_GROUP", "AGE_AT_SCAN", "SEX", "SITE_ID"]].dropna(
        subset=["SUB_ID", "DX_GROUP"])
    meta = {int(r.SUB_ID): r for _, r in ph.iterrows()}
    rows, strn = [], []
    for f in sorted(glob.glob(tsdir)):
        m = re.match(r"(.+)_(\d+)_timeseries", os.path.basename(f))
        if not m or int(m.group(2)) not in meta:
            continue
        ts = np.load(f)
        if ts.shape[0] < 30 or ts.shape[1] != 100:
            continue
        r = meta[int(m.group(2))]
        fc = np.corrcoef(ts.T); np.fill_diagonal(fc, np.nan)
        rows.append({"DX": 1 if int(r.DX_GROUP) == 1 else 0, "AGE": float(r.AGE_AT_SCAN),
                     "SEX": int(r.SEX), "SITE": str(r.SITE_ID), "fd": 0.0})
        strn.append(np.nanmean(fc, 1))
    df = pd.DataFrame(rows); strn = np.array(strn)
    hypo = np.array([-e8.adjusted_delta(df, strn[:, j], has_fd=False)[0]
                     for j in range(100)])
    return hypo, len(df)


def gen_spins(coords, hemi, n=N_SPIN, seed=0):
    """Bijective spherical spin null (Alexander-Bloch / Vasa).

    Per hemisphere: project centroids to the unit sphere, apply a random rotation,
    and match rotated->original one-to-one by the Hungarian algorithm (a true
    permutation, so the observed all-parcel statistic is exchangeable with the
    null).  This corrects the biased non-bijective volumetric spin flagged by the
    audit.
    """
    rng = np.random.default_rng(seed)
    N = len(coords); spins = np.zeros((N, n), int)
    for k in range(n):
        perm = np.arange(N)
        for h in (0, 1):
            idx = np.where(hemi == h)[0]
            c = coords[idx] - coords[idx].mean(0)
            u = c / np.linalg.norm(c, axis=1, keepdims=True)      # project to sphere
            M = rng.standard_normal((3, 3)); Q, _ = np.linalg.qr(M)
            if np.linalg.det(Q) < 0:
                Q[:, 0] *= -1
            cost = 1.0 - (u @ Q) @ u.T                             # cosine distance
            ri, cj = linear_sum_assignment(cost)                  # rotated ri <-> original cj
            p = np.empty(len(idx), int)
            p[cj] = idx[ri]                                        # original cj takes rotated ri's value
            perm[idx] = p
        spins[:, k] = perm
    return spins


def main():
    try:
        SC = CN.load_hcp_connectome()
    except Exception as e:
        print(f"[exp10] SKIPPED: real HCP connectome unavailable ({e}).")
        return
    if not os.path.exists(CENTROIDS):
        print("[exp10] SKIPPED: Schaefer centroids / ABIDE data not found.")
        return
    P.setup_style()
    net_labels = e8.schaefer_networks(); NETS = e8.NETS
    coords = np.load(CENTROIDS)
    spins = gen_spins(coords, (coords[:, 0] > 0).astype(int))

    def spin_p(pred, emp):
        r0 = spearmanr(pred, emp)[0]
        null = np.array([spearmanr(pred[spins[:, i]], emp)[0] for i in range(spins.shape[1])])
        return r0, (np.sum(null >= r0) + 1) / (spins.shape[1] + 1)

    # maps
    mp = R.brainspan_area_midpoints()
    mat = np.array([mp[e8.YEO2BS[n]] for n in net_labels])
    timing = R.deficit_from_brake(R.maturation_to_brake(mat), *e8.e7.deficit_curve())
    timing_n = timing / timing.max()
    pc = CN.participation_coefficient(SC, net_labels)
    pc_n = (pc - pc.min()) / np.ptp(pc)

    # stable model predictions (40 seeds)
    net = CN.HopfConnectome(SC, G=1.0)
    detune, noise = CN.atypicality_gains(1.0, 0.70)
    seeds = range(1, 1 + N_SEEDS)
    fct = np.mean([net.simulate_bold_fc(duration_s=250.0, seed=s)[0] for s in seeds], 0)

    def pred(a):
        fcr = np.mean([net.simulate_bold_fc(duration_s=250.0, seed=s, atypicality=a,
                                            detune=detune, noise_gain=noise)[0]
                       for s in seeds], 0)
        A = fct.copy(); B = fcr.copy(); np.fill_diagonal(A, np.nan); np.fill_diagonal(B, np.nan)
        return np.nanmean(A, 1) - np.nanmean(B, 1)

    variants = {"timing": timing_n, "hub": pc_n,
                "timing+hub": (timing_n + pc_n) / (timing_n + pc_n).max(),
                "uniform": np.ones(100)}
    preds = {k: pred(v) for k, v in variants.items()}

    # empirical targets (both motion-controlled: ABIDE-I via func_mean_fd covariate,
    # ABIDE-II via motion-regressed timeseries)
    df1, strengths1, hf1 = e8.load_empirical(net_labels)
    h1 = np.array([-e8.adjusted_delta(df1, strengths1[:, j], hf1)[0]
                   for j in range(100)])
    n1 = len(df1)
    h2, n2 = parc_hypoconnectivity(
        f"{OBJ2}/rigorous/abide2_matrices_v2_motion/*_timeseries.npy",
        f"{OBJ2}/ABIDEII_Composite_Phenotypic.csv", net_labels)

    res = {k: {"I": spin_p(preds[k], h1), "II": spin_p(preds[k], h2)} for k in variants}
    cohort_consistency = spin_p(h1, h2)          # do the two targets even agree?
    fc_sc = np.corrcoef(fct[np.triu_indices(100, 1)], SC[np.triu_indices(100, 1)])[0, 1]

    # ---------------------------------------------------------------- figure
    fig, axs = plt.subplots(2, 2, figsize=(12.5, 9), constrained_layout=True)

    # A participation (real hubs) by network
    ax = axs[0, 0]
    o = sorted(NETS, key=lambda n: -pc_n[net_labels == n].mean())
    ax.barh([e8.NICE[n] for n in o][::-1], [pc_n[net_labels == n].mean() for n in o][::-1],
            color=[NET_COLORS[e8.NICE[n]] for n in o][::-1])
    ax.set_xlabel("participation coefficient (real HCP connectome)")
    ax.set_title("a  Real hubs identified — but hub-ness does not predict ASD")

    # B spin-corrected r per variant, both cohorts
    ax = axs[0, 1]
    names = ["timing", "hub", "timing+hub", "uniform"]
    x = np.arange(len(names))
    r1 = [res[k]["I"][0] for k in names]; p1 = [res[k]["I"][1] for k in names]
    r2 = [res[k]["II"][0] for k in names]; p2 = [res[k]["II"][1] for k in names]
    ax.bar(x - 0.2, r1, 0.4, color="#0072B2", label=f"ABIDE-I (n={n1})")
    ax.bar(x + 0.2, r2, 0.4, color="#D55E00", label=f"ABIDE-II (independent, n={n2})")
    for i in range(len(names)):
        if p1[i] < 0.05: ax.text(i - 0.2, r1[i] + 0.005, "*", ha="center", fontsize=13)
        if p2[i] < 0.05: ax.text(i + 0.2, r2[i] + 0.005, "*", ha="center", fontsize=13)
    ax.axhline(0, color="0.4", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("Spearman r vs ASD hypoconnectivity\n(bijective-spin corrected; * = p<0.05)")
    ax.set_title("b  Hub-alone null; timing+hub weak (robust ABIDE-II, borderline ABIDE-I)")
    ax.legend(fontsize=8)

    # C cohort consistency of the empirical target
    ax = axs[1, 0]
    for n in NETS:
        m = net_labels == n
        ax.scatter(h1[m], h2[m], s=26, alpha=0.8, color=NET_COLORS[e8.NICE[n]],
                   edgecolors="none")
    ax.set_xlabel("ABIDE-I parcel hypoconnectivity")
    ax.set_ylabel("ABIDE-II parcel hypoconnectivity")
    ax.set_title(f"c  A reproducible ASD pattern exists "
                 f"(cohorts agree r={cohort_consistency[0]:.2f}, p={cohort_consistency[1]:.3f})"
                 f"\n— yet timing/hub don't robustly capture it")

    # D the one nominal association + its non-replication
    ax = axs[1, 1]
    for n in NETS:
        m = net_labels == n
        ax.scatter(timing_n[m], h2[m], s=28, alpha=0.85, color=NET_COLORS[e8.NICE[n]],
                   edgecolors="none", label=e8.NICE[n])
    ax.set_xlabel("BrainSpan maturation-timing map (model-free; 7 network values)")
    ax.set_ylabel("ABIDE-II hypoconnectivity")
    rt1, pt1 = spin_p(timing_n, h1); rt2, pt2 = spin_p(timing_n, h2)
    ax.set_title(f"d  Raw 7-value timing map: ABIDE-II r={rt2:.2f}; "
                 f"the model spreads it to 100 parcels")
    ax.legend(fontsize=6.5, ncol=2)

    fig.suptitle("Real HCP connectome: hub-alone rejected; timing+topology weakly "
                 "& borderline associated (robust ABIDE-II, marginal ABIDE-I)",
                 fontsize=11.5, fontweight="bold")
    out = os.path.join(FIGDIR, "exp10_real_connectome.png")
    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")

    print(f"[exp10] real HCP connectome (Schaefer-100), model FC–SC r={fc_sc:.2f}")
    print(f"[exp10] spin-corrected Spearman r (p) vs ASD hypoconnectivity, {N_SEEDS}-seed stable:")
    print(f"        {'variant':12s} {'ABIDE-I (n=%d)'%n1:>18s}  {'ABIDE-II indep (n=%d)'%n2:>22s}")
    for k in names:
        print(f"        {k:12s}  r=%+.3f p=%.3f       r=%+.3f p=%.3f"
              % (res[k]['I'][0], res[k]['I'][1], res[k]['II'][0], res[k]['II'][1]))
    print(f"[exp10] raw 7-value timing map: ABIDE-I r={rt1:+.3f} p={pt1:.3f} | "
          f"ABIDE-II r={rt2:+.3f} p={pt2:.3f} (model spreads to 100 parcels & adds "
          f"structure on ABIDE-I)")
    print(f"[exp10] cohort consistency of the empirical target: "
          f"spin r={cohort_consistency[0]:.3f} p={cohort_consistency[1]:.3f} "
          f"(a reproducible ASD pattern exists)")
    print("[exp10] VERDICT: hub-ness ALONE is NOT supported (null in both cohorts). "
          "The composite timing+hub model shows a WEAK, positive, directionally-consistent "
          "association: robust in ABIDE-II (p<=0.003) but only BORDERLINE in the larger "
          "ABIDE-I (p~0.03-0.06 across seeds). Suggestive, NOT conclusive; carried by "
          "timing (hub adds no independent signal). Warrants an independent pre-registered test.")
    print(f"[exp10] saved {out}")


if __name__ == "__main__":
    main()
