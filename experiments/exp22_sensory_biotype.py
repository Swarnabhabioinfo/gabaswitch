"""Experiment 22 -- The sensory/RRB biotype: does clinical stratification rescue
the ABIDE-II non-replication?

HONEST FRAMING (read this before believing the result)
------------------------------------------------------
This is an **exploratory, post-hoc** biotype analysis, NOT a git-timestamped
pre-registration. It was conceived *after* Exp 9 showed the un-stratified
whole-brain hypoconnectivity effect does not replicate on ABIDE-II. Its
credibility therefore rests entirely on the discipline of the design, not on
timing:

  * MECHANISTIC, SINGLE AXIS.  The model's phenotype is a *sensory map* deficit.
    The one clinical axis closest to sensory/repetitive processing is the ADOS
    restricted-and-repetitive-behaviour (RRB) domain (ADOS_STEREO_BEHAV /
    ADOS_G_STEREO_BEHAV).  We commit to this ONE axis and do NOT search over
    ADOS_TOTAL / SOCIAL / SRS subscales for a winner.
  * THRESHOLD-FREE PRIMARY TEST.  The primary statistic is the within-ASD
    partial association between global within-network FC and RRB severity
    (adjusted for age/sex/site[/motion]).  Directional prediction: NEGATIVE
    (more RRB -> more hypoconnectivity).  No median/tertile knife-edge is used
    for the primary test; a top-tertile "biotype" contrast is reported only for
    interpretability.
  * HELD-OUT VALIDATION.  The identical model is fit on ABIDE-II, which the
    un-stratified contrast failed to replicate.  ABIDE-II is not used to choose
    the axis, the direction, or the covariates.
  * PERMUTATION NULL.  RRB labels are shuffled among ASD (within cohort) to build
    a null for the association; we report an empirical p and z.
  * A NULL IS A RESULT.  If RRB does not track hypoconnectivity, or does not
    validate on ABIDE-II, this file says so plainly.

Run:  python experiments/exp22_sensory_biotype.py
"""

from __future__ import annotations

import glob
import os
import re
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                os.path.dirname(os.path.abspath(__file__))]

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

from gabaswitch import plotting as P
from _common import FIGDIR
import exp8_abide_validation as e8

OBJ2 = os.environ.get("NEUROGEN_DATA", "/DATA/NeuroGen-4D-Starter/Objective 2")
NETS = e8.NETS

A1_PHENO = os.path.join(OBJ2, "Phenotypic_V1_0b_preprocessed1.csv")
A1_TS = os.path.join(OBJ2, "processed_matrices", "*_timeseries.npy")
A2_PHENO = os.path.join(OBJ2, "ABIDEII_Composite_Phenotypic.csv")
# primary ABIDE-II variant = motion-regressed (matches Exp 9 pre-registration);
# the larger standard variant is reported as a power/robustness check.
A2_TS_PRIMARY = os.path.join(OBJ2, "rigorous", "abide2_matrices_v2_motion", "*_timeseries.npy")
A2_TS_ROBUST = os.path.join(OBJ2, "rigorous", "abide2_matrices", "*_timeseries.npy")

RRB_A1 = "ADOS_STEREO_BEHAV"     # ABIDE-I RRB (ADOS module-agnostic subscore)
RRB_A2 = "ADOS_G_STEREO_BEHAV"   # ABIDE-II RRB (ADOS-G subscore)
_SEED = 20260814


def _global_within_fc(fc, net_labels):
    """Mean within-network FC across the 7 Yeo networks (the global outcome)."""
    vals = []
    for nn in NETS:
        idx = np.where(net_labels == nn)[0]
        sub = fc[np.ix_(idx, idx)]
        vals.append(np.nanmean(sub[np.triu_indices(len(idx), 1)]))
    return float(np.mean(vals))


def load_cohort(pheno, ts_glob, rrb_col, net_labels, encoding=None, fd_col=None):
    """Per-subject global within-network FC merged with DX, RRB and confounds."""
    ph = pd.read_csv(pheno, encoding=encoding, low_memory=False)
    ph.columns = [c.strip() for c in ph.columns]
    keep = [c for c in ["SUB_ID", "DX_GROUP", "AGE_AT_SCAN", "SEX", "SITE_ID",
                        rrb_col] + ([fd_col] if fd_col else []) if c in ph.columns]
    ph = ph[keep].dropna(subset=["SUB_ID", "DX_GROUP"])
    meta = {int(r["SUB_ID"]): r for _, r in ph.iterrows()}
    rows = []
    for f in sorted(glob.glob(ts_glob)):
        m = re.match(r"(.+)_(\d+)_timeseries", os.path.basename(f))
        if not m or int(m.group(2)) not in meta:
            continue
        ts = np.load(f)
        if ts.shape[0] < 30 or ts.shape[1] != 100:
            continue
        r = meta[int(m.group(2))]
        rrb = pd.to_numeric(r.get(rrb_col, np.nan), errors="coerce")
        if pd.notna(rrb) and rrb <= -9000:
            rrb = np.nan
        rows.append({
            "DX": 1 if int(r["DX_GROUP"]) == 1 else 0,
            "AGE": float(r["AGE_AT_SCAN"]), "SEX": int(r["SEX"]),
            "SITE": str(r["SITE_ID"]),
            "RRB": float(rrb) if pd.notna(rrb) else np.nan,
            "fd": float(r[fd_col]) if fd_col and pd.notna(r.get(fd_col)) else 0.0,
            "gFC": _global_within_fc(np.corrcoef(ts.T), net_labels)})
    return pd.DataFrame(rows)


def _cov(has_fd):
    return "AGE + C(SEX) + C(SITE)" + (" + fd" if has_fd else "")


def within_asd_slope(df, has_fd):
    """PRIMARY: within-ASD adjusted slope of global FC on standardised RRB."""
    d = df[(df.DX == 1) & df.RRB.notna()].copy()
    d["RRBz"] = (d.RRB - d.RRB.mean()) / (d.RRB.std() + 1e-9)
    res = smf.ols(f"gFC ~ RRBz + {_cov(has_fd)}", data=d).fit()
    return {"beta": float(res.params["RRBz"]), "p": float(res.pvalues["RRBz"]),
            "n": int(len(d))}


def perm_slope_null(df, has_fd, beta_obs, n_perm=5000, seed=_SEED):
    """Permutation null: shuffle RRB among ASD, refit the slope."""
    d = df[(df.DX == 1) & df.RRB.notna()].copy()
    rng = np.random.default_rng(seed)
    base = f"gFC ~ RRBz + {_cov(has_fd)}"
    null = np.empty(n_perm)
    rrb = d.RRB.values.copy()
    for k in range(n_perm):
        perm = rng.permutation(rrb)
        d["RRBz"] = (perm - perm.mean()) / (perm.std() + 1e-9)
        null[k] = smf.ols(base, data=d).fit().params["RRBz"]
    # one-sided (predicted negative): fraction of null <= observed
    p = float((np.sum(null <= beta_obs) + 1) / (n_perm + 1))
    z = float((beta_obs - null.mean()) / (null.std() + 1e-12))
    return {"p_perm": p, "z_perm": z}


def tertile_contrast(df, has_fd):
    """INTERPRETIVE: top-RRB-tertile ASD vs controls (and low-RRB vs controls)."""
    d = df.copy()
    asd = d[(d.DX == 1) & d.RRB.notna()]
    thi = asd.RRB.quantile(2.0 / 3.0)
    grp = np.where(d.DX == 0, "ctrl",
                   np.where(d.RRB.notna() & (d.RRB >= thi), "hiRRB",
                            np.where(d.RRB.notna(), "loRRB", "drop")))
    d = d.assign(grp=grp)
    d = d[d.grp != "drop"]
    res = smf.ols(f"gFC ~ C(grp, Treatment('ctrl')) + {_cov(has_fd)}", data=d).fit()
    out = {}
    for lvl in ("hiRRB", "loRRB"):
        key = f"C(grp, Treatment('ctrl'))[T.{lvl}]"
        out[lvl] = {"delta": float(res.params[key]), "p": float(res.pvalues[key]),
                    "n": int((d.grp == lvl).sum())}
    out["thi"] = float(thi)
    return out


def unstratified(df, has_fd):
    """Baseline the biotype must beat: all-ASD vs control on global FC."""
    beta, p = e8.adjusted_delta(df, df.gFC.values, has_fd)
    return {"delta": beta, "p": p}


def summarise(tag, df, has_fd, n_perm):
    slope = within_asd_slope(df, has_fd)
    perm = perm_slope_null(df, has_fd, slope["beta"], n_perm=n_perm)
    tert = tertile_contrast(df, has_fd)
    allasd = unstratified(df, has_fd)
    n_asd = int((df.DX == 1).sum()); n_ctrl = int((df.DX == 0).sum())
    print(f"\n[{tag}] n={n_asd} ASD / {n_ctrl} ctrl | ASD-with-RRB={slope['n']}")
    print(f"[{tag}] baseline all-ASD vs ctrl (global within-net FC): "
          f"delta={allasd['delta']:+.4f} p={allasd['p']:.3f}")
    print(f"[{tag}] PRIMARY within-ASD RRB->FC slope: beta={slope['beta']:+.4f} "
          f"(OLS p={slope['p']:.3f}); perm p={perm['p_perm']:.4f} z={perm['z_perm']:+.2f}")
    print(f"[{tag}] high-RRB tertile (>= {tert['thi']:.0f}) vs ctrl: "
          f"delta={tert['hiRRB']['delta']:+.4f} p={tert['hiRRB']['p']:.3f} "
          f"(n_hi={tert['hiRRB']['n']})")
    print(f"[{tag}] low-RRB (rest) vs ctrl:            "
          f"delta={tert['loRRB']['delta']:+.4f} p={tert['loRRB']['p']:.3f} "
          f"(n_lo={tert['loRRB']['n']})")
    return {"slope": slope, "perm": perm, "tert": tert, "all": allasd,
            "n_asd": n_asd, "n_ctrl": n_ctrl}


def main(n_perm=5000):
    if not os.path.exists(A1_PHENO):
        print("[exp22] SKIPPED: ABIDE phenotypes/timeseries not found under "
              f"{OBJ2}.")
        return
    P.setup_style()
    net_labels = e8.schaefer_networks()

    print("=" * 74)
    print("EXP 22  Sensory/RRB biotype -- exploratory, held-out validated")
    print("Primary: within-ASD adjusted slope of global within-net FC on RRB")
    print("Direction predicted NEGATIVE (more RRB -> more hypoconnectivity)")
    print("=" * 74)

    # ---- ABIDE-I (discovery) ----
    df1 = load_cohort(A1_PHENO, A1_TS, RRB_A1, net_labels,
                      fd_col="func_mean_fd")
    r1 = summarise("ABIDE-I discovery", df1, has_fd=True, n_perm=n_perm)

    # ---- ABIDE-II (held-out validation): primary motion-regressed variant ----
    df2 = load_cohort(A2_PHENO, A2_TS_PRIMARY, RRB_A2, net_labels,
                      encoding="latin-1", fd_col=None)
    r2 = summarise("ABIDE-II validation (v2-motion)", df2, has_fd=False, n_perm=n_perm)

    # ---- ABIDE-II robustness: larger standard variant (power) ----
    r2b = None
    if glob.glob(A2_TS_ROBUST):
        df2b = load_cohort(A2_PHENO, A2_TS_ROBUST, RRB_A2, net_labels,
                           encoding="latin-1", fd_col=None)
        r2b = summarise("ABIDE-II robustness (standard, larger n)", df2b,
                        has_fd=False, n_perm=n_perm)

    # ---- honest verdict ----
    disc_ok = (r1["slope"]["beta"] < 0) and (r1["perm"]["p_perm"] < 0.05)
    val_ok = (r2["slope"]["beta"] < 0) and (r2["perm"]["p_perm"] < 0.05)
    val_dir = (r2["slope"]["beta"] < 0)
    print("\n" + "=" * 74)
    if disc_ok and val_ok:
        verdict = ("BIOTYPE SUPPORTED: RRB tracks hypoconnectivity in ABIDE-I AND "
                   "replicates on held-out ABIDE-II (perm p<.05 both).")
    elif disc_ok and val_dir:
        verdict = ("BIOTYPE PARTIAL: discovered in ABIDE-I; ABIDE-II is "
                   "directionally consistent but not significant (likely power).")
    elif disc_ok:
        verdict = ("BIOTYPE NOT VALIDATED: seen in ABIDE-I but fails to replicate "
                   "on held-out ABIDE-II -- reported as a non-replication.")
    else:
        verdict = ("NULL: RRB does not track global hypoconnectivity even in "
                   "ABIDE-I. No sensory/RRB biotype under this pre-specified test.")
    print("VERDICT:", verdict)
    print("=" * 74)

    # ---------------------------------------------------------------- figure
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 5.2), constrained_layout=True)
    cohorts = [("ABIDE-I", r1), ("ABIDE-II\n(v2-motion)", r2)]
    if r2b is not None:
        cohorts.append(("ABIDE-II\n(standard)", r2b))

    # A: within-ASD RRB->FC slope with permutation z, per cohort
    ax = axs[0]
    xs = np.arange(len(cohorts))
    betas = [c[1]["slope"]["beta"] for c in cohorts]
    cols = ["#0072B2"] + ["#D55E00"] * (len(cohorts) - 1)
    ax.bar(xs, betas, color=cols, width=0.6)
    for i, c in enumerate(cohorts):
        z = c[1]["perm"]["z_perm"]; pp = c[1]["perm"]["p_perm"]
        # labels sit just above the zero line (bars are negative) -> clear of both
        # the bars and the x-axis tick labels
        ax.text(i, 0.0009, f"z={z:+.1f}\np={pp:.3f}", ha="center", va="bottom",
                fontsize=9)
    ax.axhline(0, color="0.4", lw=1)
    ax.set_ylim(min(betas) - 0.0022, 0.0058)
    ax.set_xticks(xs); ax.set_xticklabels([c[0] for c in cohorts], fontsize=9)
    ax.set_ylabel("within-ASD slope:  global FC per +1 SD RRB\n(adjusted; negative = more hypoconnectivity)")
    ax.set_title("a  More repetitive-behaviour load $\\rightarrow$ more hypoconnectivity?")

    # B: biotype rescues the ABIDE-II replication? all-ASD vs high-RRB tertile
    ax = axs[1]
    labs, allv, hiv = [], [], []
    for name, r in cohorts:
        labs.append(name); allv.append(r["all"]["delta"]); hiv.append(r["tert"]["hiRRB"]["delta"])
    xs = np.arange(len(labs))
    ax.bar(xs - 0.2, allv, 0.4, color="0.6", label="all ASD − ctrl")
    ax.bar(xs + 0.2, hiv, 0.4, color="#D55E00", label="high-RRB ASD − ctrl")
    ax.axhline(0, color="0.4", lw=1)
    ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("adjusted global within-net ΔFC (ASD − ctrl)")
    ax.set_title("b  Does the high-RRB subgroup show the drop\nthat the whole group does not?")
    ax.legend(fontsize=8)

    fig.suptitle("Exp 22 -- sensory/RRB biotype (exploratory, held-out validated on ABIDE-II)",
                 fontsize=12.5, fontweight="bold")
    os.makedirs(FIGDIR, exist_ok=True)
    out = os.path.join(FIGDIR, "exp22_sensory_biotype.png")
    fig.savefig(out, bbox_inches="tight")
    print(f"[exp22] saved {out}")


if __name__ == "__main__":
    main()
