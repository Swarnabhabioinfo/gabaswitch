"""Experiment 19 -- Developmental archaeology: dating a developmental insult from
adult data, and a Fisher-information identifiability theory of the permanence result.

NEW METHODOLOGY / CANDIDATE DISCOVERY. The project's headline permanence result
(adult activity renormalises; the critical-period map stays frozen) is re-posed here
as an INVERSE / IDENTIFIABILITY problem: given only an ADULT brain's observables, can
we reconstruct WHEN the developmental insult (the KCC2/GABA-switch delay d) occurred,
and can we tell that etiology apart from a pruning deficit (p)? The unifying idea is a
duality: the same Fisher information that makes the structural deficit *permanent*
makes it an accurate *developmental clock*, while the homeostatically-recovered
activity is information-free about d (a "blind clock").

Deliverables (each with a PRE-REGISTERED pass/fail; a null is reported AS the result):
  L. Blind-clock lemma (reduced model): integral-control forces adult rate to target
     for every d, so d(rate*)/dd = 0 EXACTLY (zero Fisher info), while d(S*)/dd < 0.
  1. Blind-clock test in the full spiking model (Spearman of each adult observable vs d).
  2. Sensitivity Jacobian J = [dO/dd, dO/dp], noise covariance Sigma, and the
     Fisher information matrix FIM = J^T Sigma^-1 J.
  3. Etiology-separability (confound) verdict: whitened principal angle between the
     d- and p-columns of J, with a seed-bootstrap CI (< 20 deg => unidentifiable
     equivalence class; else jointly datable).
  4. Dating-resolution curve sigma_d(d) in WEEKS (Cramer-Rao) + identifiability window.
  5. The "developmental archaeology" estimator + HELD-OUT validation vs the CR band.

Run:  python experiments/exp19_developmental_archaeology.py
"""
from __future__ import annotations

import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from gabaswitch import plotting as P
from _common import FIGDIR, run_phenotype
import exp12_permanence_analytic as e12

# ---- observables (responsive_fraction dropped: degenerate ~0.998) -------------
OBS = ["mean_selectivity", "map_smoothness", "ei_ratio", "rateE"]
OBS_NICE = ["map selectivity", "map smoothness", "E/I ratio", "E firing rate"]
STRUCTURAL = {"mean_selectivity", "map_smoothness"}     # gated / frozen channel
NB = 3
D_GRID = np.array([0.0, 10.0, 20.0, 30.0, 45.0, 60.0])
P_GRID = np.array([1.0, 0.7, 0.5, 0.35])
SEEDS = list(range(1, 9))                                # 8 training seeds
HELDOUT_SEEDS = list(range(101, 121))                    # 20 fresh seeds
HELDOUT_D = [15.0, 37.0, 52.0]                           # off-grid true delays


def adult(h, k):
    return float(np.nanmean(np.asarray(h[k], float)[-3:]))


def obs_vec(h):
    return np.array([adult(h, k) for k in OBS])


def bank_cell(d, p, seeds):
    return np.array([obs_vec(run_phenotype("typical", seed=s, n_bouts=NB,
                                           kcc2_delay_weeks=float(d),
                                           pruning_deficit=float(p)))
                     for s in seeds])


# ============================ L. reduced-model lemma ==========================
def reduced_lemma():
    ds = np.linspace(0, 80, 161)
    S = np.array([e12.run_reduced(d)[0][-1] for d in ds])
    R = np.array([e12.run_reduced(d)[1][-1] for d in ds])
    dS, dR = np.gradient(S, ds), np.gradient(R, ds)
    ratio = np.abs(dR).max() / (np.abs(dS).max() + 1e-30)
    return dict(ds=ds, S=S, R=R, dS=dS, dR=dR,
                max_dR=np.abs(dR).max(), max_dS=np.abs(dS).max(), ratio=ratio)


# ============================ spiking bank + analysis =========================
def build_bank():
    print(f"[exp19] building spiking bank: {len(D_GRID)}x{len(P_GRID)}x{len(SEEDS)} "
          f"= {len(D_GRID)*len(P_GRID)*len(SEEDS)} runs (cached)...", flush=True)
    bank = {}
    for d in D_GRID:
        for p in P_GRID:
            bank[(d, p)] = bank_cell(d, p, SEEDS)
        print(f"[exp19]   d={d:.0f} done", flush=True)
    return bank


def analyse(bank, lemma):
    nobs = len(OBS)
    # mean forward map Ohat(d,p) and pooled noise covariance Sigma
    cells = [(d, p) for d in D_GRID for p in P_GRID]
    means = {c: bank[c].mean(0) for c in cells}
    resid = np.vstack([bank[c] - means[c] for c in cells])          # (N, nobs)
    n_rep = len(SEEDS)
    Sigma = np.cov(resid.T) + 1e-9 * np.eye(nobs)                    # per-adult noise cov
    sig = np.sqrt(np.diag(Sigma))

    # (1) blind-clock test: Spearman(observable, d) pooled over all p & seeds
    alld = np.concatenate([[d] * (len(P_GRID) * n_rep) for d in D_GRID])
    allO = np.vstack([np.vstack([bank[(d, p)] for p in P_GRID]) for d in D_GRID])
    sp_d = {OBS[i]: spearmanr(allO[:, i], alld)[0] for i in range(nobs)}

    # (2) global-linear Jacobian: O_i ~ a + b*d + c*p  (b=dO/dd, c=dO/dp)
    Xdp = np.array([[1.0, d, p] for (d, p) in cells])
    Ym = np.array([means[c] for c in cells])                        # (ncell, nobs)
    coef, *_ = np.linalg.lstsq(Xdp, Ym, rcond=None)                 # (3, nobs)
    J = np.vstack([coef[1], coef[2]]).T                             # (nobs, 2): [dO/dd, dO/dp]

    # Fisher information matrix + whitened columns for the confound angle
    Si = np.linalg.inv(Sigma)
    FIM = J.T @ Si @ J
    L = np.linalg.cholesky(Si)                                      # Sigma^{-1/2}-ish
    wd, wp = L.T @ J[:, 0], L.T @ J[:, 1]
    cos = abs(wd @ wp) / (np.linalg.norm(wd) * np.linalg.norm(wp) + 1e-30)
    angle = np.degrees(np.arccos(np.clip(cos, 0, 1)))
    cond = np.linalg.cond(FIM)
    # p-column signal-to-noise: is dO/dp distinguishable from 0 across seeds?
    p_snr = np.linalg.norm(wp)

    # bootstrap the confound angle over seeds
    rng = np.random.default_rng(0)
    angs = []
    for _ in range(300):
        bs = rng.choice(n_rep, n_rep, replace=True)
        mb = {c: bank[c][bs].mean(0) for c in cells}
        Yb = np.array([mb[c] for c in cells])
        cb, *_ = np.linalg.lstsq(Xdp, Yb, rcond=None)
        Jb = np.vstack([cb[1], cb[2]]).T
        wdb, wpb = L.T @ Jb[:, 0], L.T @ Jb[:, 1]
        cb_ = abs(wdb @ wpb) / (np.linalg.norm(wdb) * np.linalg.norm(wpb) + 1e-30)
        angs.append(np.degrees(np.arccos(np.clip(cb_, 0, 1))))
    ang_lo, ang_hi = np.percentile(angs, [2.5, 97.5])

    # (4) resolution: local single-parameter CR for d, using p=1.0 slice slope
    p0 = 1.0
    Sd = np.array([means[(d, p0)] for d in D_GRID])                 # (nd, nobs)
    dOdd = np.gradient(Sd, D_GRID, axis=0)                          # (nd, nobs) local slopes
    fisher_d = (dOdd ** 2 / sig ** 2).sum(1)                        # scalar total Fisher info(d)
    sigma_d = 1.0 / np.sqrt(fisher_d + 1e-30)                       # weeks (single adult)
    # identifiability window from the structural clock (selectivity slope)
    sel_slope = np.abs(dOdd[:, OBS.index("mean_selectivity")])
    thr = 0.05 * sel_slope.max()
    ident = sel_slope > thr
    d_sat = D_GRID[ident].max() if ident.any() else 0.0

    return dict(means=means, Sigma=Sigma, sig=sig, sp_d=sp_d, J=J, FIM=FIM,
                angle=angle, ang_lo=ang_lo, ang_hi=ang_hi, cond=cond, p_snr=p_snr,
                Sd=Sd, dOdd=dOdd, sigma_d=sigma_d, d_sat=d_sat, cells=cells,
                bank=bank, n_rep=n_rep, fisher_d=fisher_d)


# ================= 5. estimator + held-out validation =========================
def estimator_and_heldout(res):
    # monotone selectivity clock S*(d) at p=1.0 (structural channel), averaged seeds
    si = OBS.index("mean_selectivity")
    Sstar = res["Sd"][:, si]
    order = np.argsort(Sstar)                      # ascending selectivity
    Sg, Dg = Sstar[order], D_GRID[order]

    def estimate_d(S_obs):
        return float(np.interp(S_obs, Sg, Dg))     # invert the monotone clock

    # local CR sigma at each held-out d (interp of the sigma_d(d) curve)
    def cr_at(d):
        return float(np.interp(d, D_GRID, res["sigma_d"]))

    rows = []
    for d_true in HELDOUT_D:
        cell = bank_cell(d_true, 1.0, HELDOUT_SEEDS)        # fresh seeds, off-grid d
        dhat = np.array([estimate_d(o[si]) for o in cell])
        rows.append(dict(d_true=d_true, dhat_mean=float(dhat.mean()),
                         dhat_std=float(dhat.std()), bias=float(dhat.mean() - d_true),
                         cr=cr_at(d_true), samples=dhat))
    return dict(Sg=Sg, Dg=Dg, rows=rows)


# ================================ figure ======================================
def make_figure(lemma, res, est):
    P.setup_style()
    fig, axs = plt.subplots(2, 3, figsize=(16.5, 9.4), constrained_layout=True)
    cS, cA = "#0072B2", P.PHENO_COLORS["asd_kcc2_delay"]

    # A reduced-model blind-clock lemma
    ax = axs[0, 0]
    ax.plot(lemma["ds"], lemma["S"], color=cA, lw=2.4, label="structure  S*(d)")
    ax.plot(lemma["ds"], lemma["R"], color=cS, lw=2.4, ls="--", label="activity  r*(d)")
    ax.set_xlabel("developmental delay  d  (weeks)"); ax.set_ylabel("adult value")
    ax.set_title(f"a  Blind-clock lemma: activity is flat\n"
                 f"max|dr*/dd|/max|dS*/dd| = {lemma['ratio']:.1e}")
    ax.legend(fontsize=8)

    # B spiking blind-clock: |Spearman(observable, d)|
    ax = axs[0, 1]
    vals = [abs(res["sp_d"][k]) for k in OBS]
    cols = [cA if k in STRUCTURAL else cS for k in OBS]
    ax.bar(range(len(OBS)), vals, color=cols)
    ax.axhline(0.7, color="0.4", ls="--", lw=1); ax.axhline(0.3, color="0.6", ls=":", lw=1)
    ax.text(len(OBS) - 0.5, 0.71, "structural target", fontsize=7, color="0.4", ha="right")
    ax.set_xticks(range(len(OBS))); ax.set_xticklabels(OBS_NICE, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("|Spearman( observable , d )|")
    ax.set_title("b  Which adult signals carry the delay?\n(structure informative; activity blind)")

    # C the clock: selectivity forward map with seed scatter
    ax = axs[0, 2]
    for j, d in enumerate(D_GRID):
        pts = res["bank"][(d, 1.0)][:, OBS.index("mean_selectivity")]
        ax.scatter([d] * len(pts), pts, s=14, color="0.6", alpha=0.6, zorder=2)
    ax.plot(est["Dg"], est["Sg"], "o-", color=cA, lw=2.2, zorder=3, label="calibrated clock S*(d)")
    ax.set_xlabel("true delay  d  (weeks)"); ax.set_ylabel("adult map selectivity")
    ax.set_title("c  The developmental clock (p=1.0)"); ax.legend(fontsize=8)

    # D dating-resolution curve sigma_d(d) in weeks
    ax = axs[1, 0]
    ax.plot(D_GRID, res["sigma_d"], "o-", color="#000000", lw=2)
    ax.axvline(res["d_sat"], color="0.5", ls="--", lw=1.2)
    ax.text(res["d_sat"], ax.get_ylim()[1] * 0.9, f" d_sat={res['d_sat']:.0f}w",
            fontsize=8, color="0.4")
    ax.set_xlabel("delay  d  (weeks)"); ax.set_ylabel("dating resolution  σ_d  (weeks, 1 adult)")
    ax.set_title("d  Cramér–Rao dating resolution")

    # E confound verdict: whitened d vs p sensitivity directions (unit, principal angle)
    ax = axs[1, 1]
    Si = np.linalg.inv(res["Sigma"]); L = np.linalg.cholesky(Si)
    wd, wp = L.T @ res["J"][:, 0], L.T @ res["J"][:, 1]
    cosang = abs(wd @ wp) / (np.linalg.norm(wd) * np.linalg.norm(wp) + 1e-12)
    ad = np.array([1.0, 0.0])
    ap = np.array([cosang, np.sqrt(max(0.0, 1 - cosang ** 2))])
    ax.annotate("", xy=tuple(ad), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=cA, lw=3))
    ax.annotate("", xy=tuple(ap), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#009E73", lw=3))
    ax.plot([0], [0], "ko", ms=3)
    ax.text(ad[0], ad[1] - 0.07, "d (delay)", color=cA, fontsize=10, ha="right")
    ax.text(ap[0] + 0.02, ap[1] + 0.02, "p (pruning)", color="#009E73", fontsize=10)
    ax.set_xlim(-0.2, 1.3); ax.set_ylim(-0.2, 1.3); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    verdict = "unidentifiable\nequivalence class" if res["ang_hi"] < 20 else \
              ("JOINTLY DATABLE" if res["ang_lo"] > 20 else "borderline")
    ax.set_title(f"e  Etiology separability: angle={res['angle']:.0f}°\n"
                 f"CI [{res['ang_lo']:.0f},{res['ang_hi']:.0f}]° → {verdict}")

    # F held-out estimator vs Cramer-Rao band
    ax = axs[1, 2]
    dt = [r["d_true"] for r in est["rows"]]
    dh = [r["dhat_mean"] for r in est["rows"]]
    er = [r["dhat_std"] for r in est["rows"]]
    cr = [r["cr"] for r in est["rows"]]
    ax.plot([0, 60], [0, 60], color="0.6", ls="--", lw=1, label="identity")
    ax.errorbar(dt, dh, yerr=er, fmt="o", color=cA, ms=8, capsize=4, label="estimate ± empirical SD")
    for r in est["rows"]:
        ax.fill_between([r["d_true"] - 1, r["d_true"] + 1],
                        r["d_true"] - r["cr"], r["d_true"] + r["cr"],
                        color="0.75", alpha=0.5, zorder=0)
    ax.set_xlabel("true delay  d  (weeks)"); ax.set_ylabel("estimated delay  d̂  (weeks)")
    ax.set_title("f  Held-out dating (fresh seeds)\ngrey = Cramér–Rao ±σ_d band")
    ax.legend(fontsize=8)

    fig.suptitle("Developmental archaeology: dating a developmental insult from adult data — "
                 "the permanence deficit is an accurate clock; recovered activity is blind",
                 fontsize=12.5, fontweight="bold")
    out = os.path.join(FIGDIR, "exp19_developmental_archaeology.png")
    os.makedirs(FIGDIR, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    return out


def main():
    lemma = reduced_lemma()
    print("\n===== L. REDUCED-MODEL BLIND-CLOCK LEMMA =====")
    print(f"[exp19] max|dr*/dd|={lemma['max_dR']:.2e}  max|dS*/dd|={lemma['max_dS']:.2e}  "
          f"ratio={lemma['ratio']:.2e}  (PASS if <1e-4: {'PASS' if lemma['ratio']<1e-4 else 'FAIL'})")

    bank = build_bank()
    res = analyse(bank, lemma)
    est = estimator_and_heldout(res)

    print("\n===== 1. SPIKING BLIND-CLOCK TEST (Spearman vs d) =====")
    for k in OBS:
        tag = "structural" if k in STRUCTURAL else "ACTIVITY"
        print(f"[exp19]   {k:18s} ({tag:10s}) Spearman(.,d) = {res['sp_d'][k]:+.3f}")
    sel = res["sp_d"]["mean_selectivity"]; rate = res["sp_d"]["rateE"]; ei = res["sp_d"]["ei_ratio"]
    blind_pass = (abs(rate) < 0.3 and abs(ei) < 0.3 and sel < -0.7)
    print(f"[exp19]   blind-clock PASS (|rate|,|ei|<0.3 & sel<-0.7): {blind_pass}")

    print("\n===== 2-3. FISHER INFORMATION + ETIOLOGY-SEPARABILITY VERDICT =====")
    print(f"[exp19]   FIM=\n{res['FIM']}")
    print(f"[exp19]   whitened d–p angle = {res['angle']:.1f} deg "
          f"(95% CI [{res['ang_lo']:.1f},{res['ang_hi']:.1f}]); FIM cond={res['cond']:.1f}; "
          f"p-column SNR={res['p_snr']:.2f}")
    if res["ang_hi"] < 20:
        print("[exp19]   VERDICT: d and p are an UNIDENTIFIABLE equivalence class from adult data.")
    elif res["ang_lo"] > 20:
        print("[exp19]   VERDICT: d and p are JOINTLY DATABLE (well-separated sensitivity axes).")
    else:
        print("[exp19]   VERDICT: borderline; p-axis fingerprint weak (see p-column SNR).")

    print("\n===== 4. DATING RESOLUTION (Cramér–Rao, weeks) =====")
    for d, s in zip(D_GRID, res["sigma_d"]):
        print(f"[exp19]   d={d:5.0f} wk  σ_d≈{s:6.2f} wk (single adult)")
    print(f"[exp19]   identifiability window: d in [0, {res['d_sat']:.0f}] wk; "
          f"best σ_d={res['sigma_d'].min():.2f} wk")

    print("\n===== 5. HELD-OUT DATING (fresh seeds, off-grid d) =====")
    for r in est["rows"]:
        ok = (abs(r["bias"]) < r["cr"]) and (r["dhat_std"] < 1.5 * r["cr"])
        print(f"[exp19]   d_true={r['d_true']:4.0f}: d_hat={r['dhat_mean']:5.1f}±{r['dhat_std']:.1f} wk "
              f"(bias {r['bias']:+.1f}; CR σ_d={r['cr']:.1f})  {'PASS' if ok else 'CHECK'}")

    out = make_figure(lemma, res, est)
    print(f"\n[exp19] saved {out}")


if __name__ == "__main__":
    main()
