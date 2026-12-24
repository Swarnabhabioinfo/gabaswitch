"""Reading of experiment 70 (DECLARATION_exp70.md): every decision quantity, interval and verdict, from raw outputs.

Frozen with the declaration; its constants are the declaration's. Inputs: results/exp70_declared_tests.json,
results/exp70d_controller_rescoring.json, results/exp70f_foreign_ceilings.json, results/exp70_input_ceiling.json (posted
with the registration) and results/exp70_raw/*.npz. Output: results/exp70_reading.json and, in the declared reading,
a short summary on stdout. Sharpness and identity are computed from saved response matrices with the published formulas
(gabaswitch.metrics), so an independent re-implementation can be compared value by value. Each interval comes from its
own random stream, named after its quantity, so no interval depends on which other quantities were computed.

Modes
  (default)         the declared reading of results/.
  --input-ceiling   writes results/exp70_input_ceiling.json: the decoders applied to the 32 afferents' Bernoulli counts
                    for seeds 1-10 (stimulus only, no network). Run once at the freeze; posted with the registration.
  --code-test DIR   reads DIR instead of results/ and prints only which sections were produced, never a value or a
                    verdict (for code tests on smoke outputs).
"""
from __future__ import annotations

import argparse, hashlib, json, multiprocessing as mp, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

from gabaswitch import metrics as M
from gabaswitch.network import NetworkConfig
from gabaswitch.stimuli import SensoryEnvironment

# ---- declared constants (quoted in DECLARATION_exp70.md) ----
N_BOOT, BOOT_SEED = 10_000, 20261113
SESOI = 0.08                    # smallest effect of interest: 0.08 of typical adult sharpness (one third of 0.236)
F_BAND_A, F_MIN = 2 / 3, 1 / 3  # Band A: F >= 2/3 with lower bound > 1/3; Band B: lower bound > 1/3; Band C: F < 1/3
HOLM_ALPHA = 0.025              # one-sided Holm level for the 20- and 60-week survival claims
K4_F_MAX = 0.5
CLAMP_TOL, CLAMP_SHARE, THETA_CLIP_MAX = 0.25, 0.90, 0.10
GATE_SHARE_MAIN = 2 / 3         # "mainly a gate-dose effect": G >= 2/3 with lower bound > 1/3
K2_MIN = 0.05                   # K2 fires if 1 - r* is below this (point) or its lower bound is <= 0
K3_DELTA_MIN = 0.10             # K3, the functional claim, the placement claim and the controllers' decoding denominator
CHANCE = 1 / 16
DEC_LOW = CHANCE + 0.20         # decoding informative only if typical accuracy >= 1/16 + 0.20 ...
DEC_HIGH_CAP, DEC_HIGH_MARGIN = 0.90, 0.05   # ... and <= min(0.90, input ceiling - 0.05)
DPRIME_RANGE = (0.5, 0.8)       # else: typical adjacent-stimulus d' within 0.5-0.8 of the input d'; else not testable
CV = dict(n_splits=5, n_repeats=3)
FISHER_N_CELLS, FISHER_N_SUBSETS = (25, 50, 100), 20   # secondary; at most 100 cells because each stimulus has 60 trials
INPUT_CEILING_SEEDS = list(range(1, 11))
RESULTS = os.path.join(ROOT, "results")
SENTENCES = {   # key sentences fixed by the declaration (section 7)
    "S1": "In this model a delayed GABA switch leaves a lasting, rate-masked loss of stimulus information even when the "
          "critical period closes at a fixed lag after onset.",
    "S2a": "A delayed GABA switch leaves a lasting map deficit in this model in proportion to how much closure is "
           "locked to age.",
    "S2b": "At matched plasticity, delayed chloride maturation degrades map refinement in this model; closure timing "
           "adds little.",
    "S3": "In this model a delayed GABA switch shifts the critical period without a lasting map deficit unless closure "
          "is locked to age.",
    "S4": "The model's deficit arises from unregulated prenatal activity under a time-compressed homeostat, not from "
          "critical-period timing."}


# ----------------------------------------------------------------------------------------------------------------- #
# statistics
# ----------------------------------------------------------------------------------------------------------------- #
def _pct(b, q):
    b = b[np.isfinite(b)]
    return float(np.percentile(b, q)) if b.size else None


def boot(stat, *cols, key, p_le=None):
    """Paired percentile bootstrap over seeds: stat maps arrays shaped (B, n_seeds) to (B,). The resampling stream is
    default_rng([BOOT_SEED, h(key)]), so each quantity's interval depends only on its own data and name."""
    cols = [np.asarray(c, float) for c in cols]
    n = cols[0].shape[0]
    rng = np.random.default_rng([BOOT_SEED, int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)])
    idx = rng.integers(0, n, size=(N_BOOT, n))
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.asarray(stat(*[c[idx] for c in cols]), float)
        point = float(np.asarray(stat(*[c[None] for c in cols]), float)[0])
    out = {"point": point if np.isfinite(point) else None, "lo": _pct(b, 2.5), "hi": _pct(b, 97.5),
           "lo90": _pct(b, 5), "hi90": _pct(b, 95), "n_seeds": int(n), "n_boot_nonfinite": int(np.sum(~np.isfinite(b)))}
    if p_le is not None:        # one-sided bootstrap p-value for "the quantity is <= p_le"
        out["p_le"], out["p_le_threshold"] = float((1 + np.sum(b <= p_le)) / (N_BOOT + 1)), p_le
    return out


def bca(stat_axis, *cols):
    """BCa 95% interval (scipy), reported as a check on the percentile interval."""
    try:
        r = stats.bootstrap(tuple(np.asarray(c, float) for c in cols), stat_axis, paired=True, vectorized=True,
                            method="BCa", n_resamples=N_BOOT, confidence_level=0.95,
                            random_state=np.random.default_rng([BOOT_SEED, 1]))
        lo, hi = float(r.confidence_interval.low), float(r.confidence_interval.high)
        return [lo if np.isfinite(lo) else None, hi if np.isfinite(hi) else None]
    except Exception as e:      # reported, not hidden
        return f"BCa failed: {type(e).__name__}"


ratio_sums = lambda num, den: num.sum(1) / den.sum(1)
ratio_sums_ax = lambda num, den, axis: num.sum(axis) / den.sum(axis)
loss = lambda a, ref: 1.0 - a.mean(1) / ref.mean(1)             # 1 - mean(arm) / mean(reference)
loss_ax = lambda a, ref, axis: 1.0 - a.mean(axis) / ref.mean(axis)
mean_ = lambda x: x.mean(1)


def present(q):                 # an effect is present if its point is >= the smallest effect and its lower bound > 0
    return bool(q["point"] is not None and q["lo"] is not None and q["point"] >= SESOI and q["lo"] > 0)


def band_of(F) -> str:
    if F["point"] is None or F["lo"] is None:
        return "inconclusive"
    if F["lo"] > F_MIN:
        return "A" if F["point"] >= F_BAND_A else "B"
    return "C" if F["point"] < F_MIN else "inconclusive"


def holm(pvals: dict, alpha=HOLM_ALPHA) -> dict:
    keys = sorted(pvals, key=pvals.get); m = len(keys); out = {}; still = True
    for i, k in enumerate(keys):
        still = still and pvals[k] <= alpha / (m - i)
        out[k] = bool(still)
    return out


# ----------------------------------------------------------------------------------------------------------------- #
# Test 1: closure rule
# ----------------------------------------------------------------------------------------------------------------- #
def test1(S: dict, D: dict) -> dict:
    """S: arm -> adult sharpness per seed (one fixed seed order)."""
    pd, typ, o = D["primary_delay"], S["typ"], {}
    for d in D["delays"]:
        clock = S[f"clock{d}"]
        o[f"F_lag{d}"] = boot(ratio_sums, typ - S[f"lag{d}"], typ - clock, key=f"F_lag{d}", p_le=F_MIN)
        o[f"F_mix{d}"] = boot(ratio_sums, typ - S[f"mix{d}"], typ - clock, key=f"F_mix{d}")
        o[f"D_M{d}"] = boot(loss, S[f"dose{d}"], typ, key=f"D_M{d}")
        o[f"deficit_clock{d}"] = boot(loss, clock, typ, key=f"deficit_clock{d}")
    o["F_cl"] = boot(ratio_sums, S["typ_cl"] - S[f"lag{pd}_cl"], S["typ_cl"] - S[f"clock{pd}_cl"], key="F_cl")
    o["F_mix_cl"] = boot(ratio_sums, S["typ_cl"] - S[f"mix{pd}_cl"], S["typ_cl"] - S[f"clock{pd}_cl"], key="F_mix_cl")
    o["D_M_cl"] = boot(loss, S[f"dose{pd}_cl"], S["typ_cl"], key="D_M_cl")
    o["R"] = boot(loss, S[f"lag{pd}"], typ, key="R")
    for m in D["sensitivity_lag_metrics"]:
        o[f"F_{m}{pd}"] = boot(ratio_sums, typ - S[f"{m}{pd}"], typ - S[f"clock{pd}"], key=f"F_{m}{pd}")
    for a in [x for add in D["additions_enabled"] for x in D["addition_arms"][add]]:   # additions DG kept
        ref = ("clock" + a.split("d")[-1] if a.startswith("mixw") else "clock" + a[7:] if a.startswith("clockDM")
               else "clock" + a[3:] if a.startswith(("lag", "mix")) else None)
        if a not in S or (ref is not None and ref not in S):    # a failed addition arm: reported, never blocks
            o[f"F_{a}"] = {"point": None, "lo": None, "hi": None, "not_available": True}
            continue
        if a.startswith("mixw"):
            o[f"F_{a}"] = boot(ratio_sums, typ - S[a], typ - S["clock" + a.split("d")[-1]], key=f"F_{a}")
        elif a.startswith("clockDM"):
            o[f"deficit_{a}"] = boot(loss, S[a], typ, key=f"deficit_{a}")
            o[f"F_{a}"] = boot(ratio_sums, typ - S[a], typ - S["clock" + a[7:]], key=f"F_{a}")
        elif a.startswith(("lag", "mix")):
            o[f"F_{a}"] = boot(ratio_sums, typ - S[a], typ - S["clock" + a[3:]], key=f"F_{a}")
        elif a.startswith("clock"):
            o[f"deficit_{a}"] = boot(loss, S[a], typ, key=f"deficit_{a}")
    o["bca_check"] = {"F_lag%d" % pd: bca(ratio_sums_ax, typ - S[f"lag{pd}"], typ - S[f"clock{pd}"]),
                      "F_cl": bca(ratio_sums_ax, S["typ_cl"] - S[f"lag{pd}_cl"], S["typ_cl"] - S[f"clock{pd}_cl"]),
                      "D_M%d" % pd: bca(loss_ax, S[f"dose{pd}"], typ), "D_M_cl": bca(loss_ax, S[f"dose{pd}_cl"], S["typ_cl"])}
    return o


def verdicts1(o: dict, clamp_valid: bool, D: dict) -> dict:
    pd = D["primary_delay"]
    F = o[f"F_lag{pd}"]
    Dstar = o["D_M_cl"] if clamp_valid else o[f"D_M{pd}"]
    band = band_of(F)
    v = {"band": band, "D_star": Dstar,
         "D_star_source": ("clamped: dose45_cl against typ_cl" if clamp_valid else
                           "unclamped: dose45 against typ (not shown independent of prenatal dynamics)"),
         "survival_claim": bool(band in ("A", "B") and (not clamp_valid or (o["F_cl"]["lo"] or -1) > F_MIN)),
         "survival_net_of_clamp": bool(clamp_valid and band in ("A", "B") and (o["F_cl"]["lo"] or -1) > F_MIN),
         "K1_fires": bool(band == "C" and Dstar["hi"] is not None and Dstar["hi"] < SESOI),
         "substrate_effect": present(Dstar),
         "substrate_mediated_by_prenatal_activity": bool(clamp_valid and present(o[f"D_M{pd}"]) and not present(o["D_M_cl"])),
         "no_lasting_deficit": bool(o["R"]["lo90"] is not None and o["R"]["lo90"] > -SESOI and o["R"]["hi90"] < SESOI)}
    sec = {f"F_lag{d}": o[f"F_lag{d}"]["p_le"] for d in D["delays"] if d != pd}
    v["secondary_survival_holm"] = holm(sec)
    v["sensitivity_bands"] = {m: band_of(o[f"F_{m}{pd}"]) for m in D["sensitivity_lag_metrics"]}
    v["sensitivity_band_change"] = {m: b != band for m, b in v["sensitivity_bands"].items()}   # goes in the abstract
    bc = o["bca_check"].get(f"F_lag{pd}")
    if isinstance(bc, list) and bc[0] is not None:
        v["band_under_bca"] = band_of({"point": F["point"], "lo": bc[0]})
    return v


# ----------------------------------------------------------------------------------------------------------------- #
# Test 2: prenatal clamp and gate/chloride split
# ----------------------------------------------------------------------------------------------------------------- #
def _nan(x):
    return np.nan if x is None else float(x)


def clamp_check(T: dict, seeds: list, grid: list, D: dict):
    """T[arm][seed]: record. Joint check: E and I plastic-bout rates both within 25% of target."""
    pre = [i for i, a in enumerate(grid) if a < D["clamp_below_pcw"]]
    tE, tI = D["clamp_targets_hz"]
    res = {}
    for arm in D["clamp_check_arms"]:
        rE = np.array([[_nan(T[arm][s]["traj"]["rateE"][i]) for i in pre] for s in seeds])
        rI = np.array([[_nan(T[arm][s]["traj"]["rateI"][i]) for i in pre] for s in seeds])
        clip = np.array([[T[arm][s]["theta_at_clip_traj"][i] for i in pre] for s in seeds])
        with np.errstate(invalid="ignore"):
            within = (np.abs(rE - tE) <= CLAMP_TOL * tE) & (np.abs(rI - tI) <= CLAMP_TOL * tI)   # NaN counts as outside
        by_age = within.mean(0)
        failing = [float(grid[pre[j]]) for j in range(len(pre)) if by_age[j] < CLAMP_SHARE]
        res[arm] = {"share_within": float(within.mean()), "share_within_by_age": by_age.tolist(),
                    "max_theta_clip_fraction": float(clip.max()), "first_age_below_share": failing[0] if failing else None}
    valid = all(v["share_within"] >= CLAMP_SHARE and v["max_theta_clip_fraction"] <= THETA_CLIP_MAX for v in res.values())
    first = [v["first_age_below_share"] for v in res.values() if v["first_age_below_share"] is not None]
    return res, bool(valid), (min(first) if first else None)


def test2(S: dict) -> dict:
    o = {"F_clamp": boot(ratio_sums, S["typ_cl"] - S["clock45_cl"], S["typ"] - S["clock45"], key="F_clamp")}
    for tag, (tt, dd, td, dt) in {"off": ("typ", "clock45", "dose45", "splitDT45"),
                                  "on": ("typ_cl", "clock45_cl", "dose45_cl", "splitDT45_cl")}.items():
        o[f"gate_share_{tag}"] = boot(ratio_sums, S[tt] - S[dt], S[tt] - S[dd], key=f"gate_share_{tag}")
        o[f"chloride_share_{tag}"] = boot(ratio_sums, S[tt] - S[td], S[tt] - S[dd], key=f"chloride_share_{tag}")
        o[f"interaction_{tag}"] = boot(lambda a, b, c: 1.0 - (a.sum(1) + b.sum(1)) / c.sum(1),
                                       S[tt] - S[dt], S[tt] - S[td], S[tt] - S[dd], key=f"interaction_{tag}")
    for arm in ("egaba45", "gcond45"):
        o[f"share_{arm}"] = boot(ratio_sums, S["typ"] - S[arm], S["typ"] - S["clock45"], key=f"share_{arm}")
    o["bca_check"] = {"F_clamp": bca(ratio_sums_ax, S["typ_cl"] - S["clock45_cl"], S["typ"] - S["clock45"])}
    return o


def verdicts2(o: dict, clamp_valid: bool, first_fail) -> dict:
    Fc = o["F_clamp"]
    main_ = lambda q: bool(q["point"] is not None and q["lo"] is not None and q["point"] >= GATE_SHARE_MAIN and q["lo"] > F_MIN)
    return {"clamp_valid": clamp_valid, "first_failing_prenatal_age_pcw": first_fail,
            "K4_fires": (bool(Fc["point"] < K4_F_MAX) if clamp_valid else "not testable"),
            "not_removed_by_clamp": bool(clamp_valid and Fc["lo"] is not None and Fc["lo"] > K4_F_MAX),
            "mainly_gate_dose_off": main_(o["gate_share_off"]),
            "mainly_gate_dose_on": bool(clamp_valid and main_(o["gate_share_on"]))}


# ----------------------------------------------------------------------------------------------------------------- #
# Test 3: identity with ceilings, decoding, controllers, Bono-Clopath
# ----------------------------------------------------------------------------------------------------------------- #
def r_of(a, b) -> float:
    """Identity on the correlation scale: r = 2 x metrics.map_similarity - 1."""
    return 2.0 * M.map_similarity(a, b) - 1.0


def identity_per_seed(raw, D) -> dict:
    P, K = range(1, D["n_standard_probes"] + 1), range(1, D["n_redevelop"] + 1)
    return {"r_probe": r_of(raw["typ__probe1"], raw["typ__probe2"]),
            "r_dev": float(np.mean([r_of(raw[f"typ_rd1__probe{p}"], raw[f"typ_rd2__probe{p}"]) for p in P])),
            "r_del": float(np.mean([r_of(raw[f"clock45_rd1__probe{p}"], raw[f"clock45_rd2__probe{p}"]) for p in P])),
            "r_x": float(np.mean([r_of(raw[f"clock45_rd{k}__probe{p}"], raw[f"typ_rd{j}__probe{p}"])
                                  for k in K for j in K for p in P])),
            "r_crn": float(np.mean([r_of(raw[f"clock45__probe{p}"], raw[f"typ__probe{p}"]) for p in P]))}


def rstar_gap(x, dv, dl):       # 1 - r*, r* = mean r_x / sqrt(mean r_dev x mean r_del)
    prod = dv.mean(1) * dl.mean(1)
    return 1.0 - x.mean(1) / np.where(prod > 0, np.sqrt(np.abs(prod)), np.nan)


def rstar_gap_ax(x, dv, dl, axis):
    prod = dv.mean(axis) * dl.mean(axis)
    return 1.0 - x.mean(axis) / np.where(prod > 0, np.sqrt(np.abs(prod)), np.nan)


def lda():
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")


def decode_cv(X, y, seed) -> float:
    """16-way (or 2-way) identification: shrinkage LDA, stratified 5-fold x 3 cross-validation."""
    return float(cross_val_score(lda(), X, y, cv=RepeatedStratifiedKFold(random_state=seed, **CV)).mean())


def adjacent_dprime(X, y, seed, n_pat=16) -> float:
    """Mean over the 16 adjacent stimulus pairs of d' = 2 Phi^-1(cross-validated proportion correct)."""
    ds = []
    for k in range(n_pat):
        m = (y == k) | (y == (k + 1) % n_pat)
        pc = decode_cv(X[m], y[m], seed)
        n = int(m.sum())
        ds.append(2.0 * stats.norm.ppf(min(max(pc, 0.5 / n), 1.0 - 0.5 / n)))
    return float(np.mean(ds))


def fisher_bc(X, y, n_cells, seed, dtheta_deg, n_pat=16):
    """Secondary: bias-corrected linear Fisher information (Kanitscheider et al. 2015) for adjacent stimulus pairs,
    mean over pairs and FISHER_N_SUBSETS random subsets of active cells, in deg^-2."""
    active = np.where(X.sum(0) > 0)[0]
    if active.size < n_cells:
        return None
    rng, vals = np.random.default_rng([seed, n_cells]), []
    for _ in range(FISHER_N_SUBSETS):
        cells = rng.choice(active, n_cells, replace=False)
        for k in range(n_pat):
            A, B = X[y == k][:, cells], X[y == (k + 1) % n_pat][:, cells]
            T = min(A.shape[0], B.shape[0])
            dmu = B.mean(0) - A.mean(0)
            Sg = 0.5 * (np.cov(A, rowvar=False) + np.cov(B, rowvar=False))
            I = float(dmu @ np.linalg.lstsq(Sg, dmu, rcond=None)[0])
            vals.append((I * (2 * T - n_cells - 3) / (2 * T - 2) - 2 * n_cells / T) / dtheta_deg ** 2)
    return float(np.mean(vals))


def decode_seed(args):
    """All decoding read-outs of one seed (run in a worker)."""
    s, path, arms, long_arms, ctl_path, ctl_names = args
    raw = np.load(path)
    XY = lambda a, w="st50": (raw[f"{a}__{w}_resp"].T.astype(float), raw[f"{a}__{w}_order"].astype(int))
    out = {"acc": {}, "dprime": {}, "fisher": {}, "acc200": {}, "ctl_acc": {}}
    for a in arms:
        X, y = XY(a)
        out["acc"][a] = decode_cv(X, y, s)
        out["dprime"][a] = adjacent_dprime(X, y, s)
        out["fisher"][a] = {str(n): fisher_bc(X, y, n, s, 180.0 / 16) for n in FISHER_N_CELLS}
    for a in long_arms:
        out["acc200"][a] = decode_cv(*XY(a, "st200"), s)
    clf = lda().fit(*XY("typ_rd1"))
    out["transfer_ceiling"] = float(clf.score(*XY("typ_rd2")))
    out["transfer_clock45"] = float(clf.score(*XY("clock45")))
    if ctl_path:
        craw = np.load(ctl_path)
        for n in ctl_names:
            out["ctl_acc"][n] = decode_cv(craw[f"{n}__st50_resp"].T.astype(float), craw[f"{n}__st50_order"].astype(int), s)
    return s, out


def decoding_verdicts(acc, dprime, ic) -> dict:
    """The declared range rule, then delta and K3 (acc, dprime: arm -> per-seed arrays; ic: posted input ceiling)."""
    at = float(np.mean(acc["typ"]))
    hi = min(DEC_HIGH_CAP, ic["accuracy_mean"] - DEC_HIGH_MARGIN)
    rel_d = float(np.mean(dprime["typ"]) / ic["dprime_mean"])
    if DEC_LOW <= at <= hi:
        mode, X, base = "accuracy", acc, CHANCE
    elif DPRIME_RANGE[0] <= rel_d <= DPRIME_RANGE[1]:
        mode, X, base = "dprime", dprime, 0.0
    else:
        return {"mode": "not testable", "typical_accuracy": at, "accuracy_range": [DEC_LOW, hi],
                "typical_dprime_over_input": rel_d, "K3_fires": "not testable", "functional_under_lag": False}
    delta = {a: boot(ratio_sums, X["typ"] - X[a], X["typ"] - base, key=f"delta_{mode}_{a}") for a in X if a != "typ"}
    dc, dl = delta["clock45"], delta["lag45"]
    return {"mode": mode, "typical_accuracy": at, "accuracy_range": [DEC_LOW, hi], "typical_dprime_over_input": rel_d,
            "delta": delta, "K3_fires": bool(dc["point"] < K3_DELTA_MIN or dc["lo"] <= 0),
            "functional_under_lag": bool(dl["point"] >= K3_DELTA_MIN and dl["lo"] > 0),
            "bca_check_delta_clock45": bca(ratio_sums_ax, X["typ"] - X["clock45"], X["typ"] - base)}


def controllers(seeds, craw, acc, arms, feat) -> dict:
    """Held-out re-scoring of the exp50 controllers (craw: seed -> npz; acc: name -> per-seed accuracy)."""
    sh, idn, cdev, crep = {n: [] for n in ["typ_matched", "frozen"] + arms}, {n: [] for n in ["frozen"] + arms}, [], []
    for s in seeds:
        c = craw[s]
        ref = [c[f"typ_matched__probe{k}"] for k in (1, 2, 3)]
        for n in sh:
            sh[n].append(np.mean([M.mean_selectivity(c[f"{n}__probe{k}"], feat) for k in (1, 2, 3)]))
        for n in idn:
            idn[n].append(np.mean([r_of(c[f"{n}__probe{k}"], r) for k in (1, 2, 3) for r in ref]))
        cdev.append(np.mean([r_of(c[f"typ_matched_rd{k}__probe{i}"], r) for k in (1, 2) for i in (1, 2, 3) for r in ref]))
        crep.append(np.mean([r_of(ref[i], ref[j]) for i, j in ((0, 1), (1, 2), (0, 2))]))
    sh = {n: np.array(v) for n, v in sh.items()}; idn = {n: np.array(v) for n, v in idn.items()}
    cdev, crep = np.array(cdev), np.array(crep)
    acc = {n: np.array(v) for n, v in acc.items()}
    den = {"sharpness": boot(ratio_sums, sh["typ_matched"] - sh["frozen"], sh["typ_matched"], key="ctl_den_sharpness"),
           "identity": boot(mean_, cdev - idn["frozen"], key="ctl_den_identity"),
           "decoding": boot(ratio_sums, acc["typ_matched"] - acc["frozen"], acc["typ_matched"] - CHANCE, key="ctl_den_decoding")}
    interp = {"sharpness": (den["sharpness"]["lo"] or -1) >= SESOI, "identity": (den["identity"]["lo"] or -1) >= K2_MIN,
              "decoding": (den["decoding"]["lo"] or -1) >= K3_DELTA_MIN}
    out = {"denominators": den, "interpretable": interp, "ceiling_redevelop_r": boot(mean_, cdev, key="ctl_cdev"),
           "ceiling_reprobe_r": boot(mean_, crep, key="ctl_crep"), "arms": {}}
    for a in arms:
        out["arms"][a] = {
            "sharpness_recovery": boot(ratio_sums, sh[a] - sh["frozen"], sh["typ_matched"] - sh["frozen"], key=f"ctl_sh_{a}"),
            "identity_recovery_redevelop": boot(ratio_sums, idn[a] - idn["frozen"], cdev - idn["frozen"], key=f"ctl_id_{a}"),
            "identity_recovery_reprobe": boot(ratio_sums, idn[a] - idn["frozen"], crep - idn["frozen"], key=f"ctl_idr_{a}"),
            "decoding_recovery": boot(ratio_sums, acc[a] - acc["frozen"], acc["typ_matched"] - acc["frozen"], key=f"ctl_dec_{a}")}
    return out


def bono_clopath(F: dict) -> dict:
    recs = F["records"]
    cdev = np.array([np.mean([r[f"rd{k}_identity_to_typ"] for k in range(1, F["n_redevelop"] + 1)]) for r in recs])
    frz = np.array([r["frz_identity"] for r in recs])
    g = boot(mean_, cdev - frz, key="bc_ceiling_minus_frozen")
    sc_noise = np.array([np.mean([abs(r[f"rd{k}_scalar"] - r["typ_scalar"]) for k in range(1, F["n_redevelop"] + 1)])
                         for r in recs])
    sc_gap = np.array([r["typ_scalar"] - r["frz_scalar"] for r in recs])
    return {"seeds": [r["seed"] for r in recs], "ceiling_identity": boot(mean_, cdev, key="bc_ceiling"),
            "frozen_identity": boot(mean_, frz, key="bc_frozen"), "ceiling_minus_frozen": g,
            "identity_recovery_withdrawn": bool(g["lo"] is None or g["lo"] <= 0),
            "scalar_redevelop_abs_diff": boot(mean_, sc_noise, key="bc_scalar_noise"),
            "scalar_frozen_gap": boot(mean_, sc_gap, key="bc_scalar_gap"),
            "any_network_broke": bool(any(r.get("broke_typical") or r.get("rd1_broke") or r.get("rd2_broke") for r in recs))}


# ----------------------------------------------------------------------------------------------------------------- #
# combined reading (section 7)
# ----------------------------------------------------------------------------------------------------------------- #
def combine(v1, v2, v3, k7_ok, complete) -> dict:
    if not complete:
        return {"scenario": "no verdict", "reason": "a run failed or a declared value is missing; see 'completeness'"}
    if k7_ok is not True:
        return {"scenario": "no verdict", "reason": "reproduction checks (K7) not passed or not run"}
    if v2["K4_fires"] is True:
        sc = "S4"
    elif v1["K1_fires"]:
        sc = "S3"
    elif v1["band"] == "C":
        sc = "S2b" if v1["substrate_effect"] else "S3"
    elif v1["survival_claim"]:
        functional = v3["decoding"]["K3_fires"] is False and v3["decoding"]["functional_under_lag"]
        sc = "S1" if (v1["band"] == "A" and v1["survival_net_of_clamp"] and functional) else "S2a"
    else:
        sc = "S3"
    mods = []
    if v3["K2_fires"] is True:
        mods.append("identity and placement go unmentioned (K2 fired)")
    if v3["decoding"]["K3_fires"] is True:
        mods.append('"sharpness differs; decodable information does not" (K3 fired)')
    if v3["decoding"]["K3_fires"] == "not testable":
        mods.append("no functional claim: decoding not testable")
    if v1["K1_fires"]:
        mods.append('"autism" appears only in the Background (K1 fired)')
    return {"scenario": sc, "key_sentence": SENTENCES[sc], "modifiers": mods}


def bca_agreement(v1, v2, v3, t1, t2, t3, clamp_valid, pd) -> dict:
    """Each interval-based verdict re-evaluated with the BCa bound in place of the percentile bound (True = same)."""
    g = lambda q, i: q[i] if isinstance(q, list) and q[i] is not None else None
    out = {}
    lo, lo_cl = g(t1["bca_check"].get(f"F_lag{pd}"), 0), g(t1["bca_check"].get("F_cl"), 0)
    if lo is not None:
        band_b = band_of({"point": t1[f"F_lag{pd}"]["point"], "lo": lo})
        out["band"] = band_b == v1["band"]
        if lo_cl is not None or not clamp_valid:
            out["survival_claim"] = bool(band_b in ("A", "B") and (not clamp_valid or lo_cl > F_MIN)) == v1["survival_claim"]
    q = t1["bca_check"]["D_M_cl" if clamp_valid else f"D_M{pd}"]
    if g(q, 1) is not None:
        out["K1"] = bool(v1["band"] == "C" and g(q, 1) < SESOI) == v1["K1_fires"]
    if g(q, 0) is not None:
        out["substrate_effect"] = bool(v1["D_star"]["point"] >= SESOI and g(q, 0) > 0) == v1["substrate_effect"]
    if clamp_valid and g(t2["bca_check"]["F_clamp"], 0) is not None:
        out["not_removed_by_clamp"] = bool(g(t2["bca_check"]["F_clamp"], 0) > K4_F_MAX) == v2["not_removed_by_clamp"]
    if v3["K2_fires"] != "not testable" and g(t3["identity"]["bca_check_one_minus_rstar"], 0) is not None:
        lo2 = g(t3["identity"]["bca_check_one_minus_rstar"], 0)
        out["K2"] = bool(lo2 <= 0 or t3["identity"]["one_minus_rstar"]["point"] < K2_MIN) == v3["K2_fires"]
    d = v3["decoding"]
    if d["K3_fires"] != "not testable" and g(d.get("bca_check_delta_clock45"), 0) is not None:
        out["K3"] = bool(d["delta"]["clock45"]["point"] < K3_DELTA_MIN or g(d["bca_check_delta_clock45"], 0) <= 0) == d["K3_fires"]
    out["all_agree"] = all(out.values()) if out else None
    return out


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ----------------------------------------------------------------------------------------------------------------- #
# input ceiling (posted with the registration) and the full reading
# ----------------------------------------------------------------------------------------------------------------- #
def afferent_trials(seed, trials_per_stim=60, frame_ms=50.0):
    """The model's input process for single trials: per-step Bernoulli afferent spikes at the stimulus bump's rates."""
    c = NetworkConfig()
    env = SensoryEnvironment(N_in=c.N_in, n_patterns=c.n_patterns)
    rng = np.random.default_rng([seed, 7070])
    order = rng.permutation(np.repeat(np.arange(env.n_patterns), trials_per_stim))
    p = np.stack([env._bump(env.pattern_centers[k], env.peak_rate) for k in order]) * c.dt / 1000.0
    return rng.binomial(int(round(frame_ms / c.dt)), np.clip(p, 0.0, 1.0)).astype(float), order


def input_ceiling(seeds) -> dict:
    acc, dp = [], []
    for s in seeds:
        X, y = afferent_trials(s)
        acc.append(decode_cv(X, y, s)); dp.append(adjacent_dprime(X, y, s))
    return {"what": "decoders on the 32 afferents' Bernoulli counts, 960 single 50-ms trials per seed",
            "seeds": list(seeds), "accuracy_per_seed": acc, "accuracy_mean": float(np.mean(acc)),
            "dprime_per_seed": dp, "dprime_mean": float(np.mean(dp))}


def read_all(res_dir: str) -> dict:
    R = json.load(open(os.path.join(res_dir, "exp70_declared_tests.json")))
    C = json.load(open(os.path.join(res_dir, "exp70d_controller_rescoring.json")))
    Ff = json.load(open(os.path.join(res_dir, "exp70f_foreign_ceilings.json")))
    ic = json.load(open(os.path.join(res_dir, "exp70_input_ceiling.json")))
    D, seeds, grid = R["declared"], R["seeds"], R["grid_pcw"]
    T = {}
    for r in R["records"]:
        T.setdefault(r["arm"], {})[r["seed"]] = r
    added = {x for add in D["additions_enabled"] for x in D["addition_arms"][add]}
    bad = lambda a, s: (s not in T.get(a, {}) or "failed" in T[a][s]           # an absent record counts as missing
                        or T[a][s]["adult"]["mean_selectivity"] is None)
    missing = [[a, s] for a in R["arms"] if a not in added for s in seeds if bad(a, s)]   # approved design only
    missing_add = [[a, s] for a in R["arms"] if a in added for s in seeds if bad(a, s)]   # reported, never blocks
    usable = [a for a in R["arms"] if not any(bad(a, s) for s in seeds)]
    same_run = (R["beacon_value"] == C["beacon_value"] == Ff["beacon_value"] and C["seeds"] == seeds and
                set(x for x in Ff["seeds"] if x not in D["reproduction_seeds"]) <= set(seeds))
    complete = not missing and not C["n_failed"] and not Ff["n_failed"] and same_run
    out = {"inputs": {"exp70_raw_content_sha256": R["raw_content_sha256"], "beacon_value": R["beacon_value"],
                      "freeze_manifest_sha256": R["freeze_manifest_sha256"], "git_head": R["git_head"]},
           "completeness": {"missing_or_failed_arm_seeds": missing, "additions_not_available": missing_add,
                            "exp70d_failed": C["failed"], "exp70f_failed": Ff["failed"],
                            "outputs_from_one_run": bool(same_run),
                            "sharpness_zero_floor_counts": {a: int(sum(T[a][s]["adult"]["mean_selectivity_n_zero"]
                                                                      for s in seeds if s in T.get(a, {})
                                                                      and "failed" not in T[a][s]))
                                                            for a in R["arms"]}},
           "seeds": seeds, "verdicts": {}}
    if not complete:
        out["verdicts"]["combined"] = combine(None, None, None, None, False)
        return out
    S = {a: np.array([T[a][s]["adult"]["mean_selectivity"] for s in seeds]) for a in usable}
    feat0 = SensoryEnvironment(N_in=NetworkConfig().N_in, n_patterns=NetworkConfig().n_patterns).pattern_centers
    recomputed_ok = True                # the primary read-out, recomputed from the saved developmental probe matrices
    for s in seeds:
        raw0 = np.load(os.path.join(res_dir, "exp70_raw", f"seed{s}.npz"))
        for a in usable:
            v = float(np.mean([M.mean_selectivity(m, feat0) for m in raw0[f"{a}__devprobe_adult"]]))
            recomputed_ok &= v == T[a][s]["adult"]["mean_selectivity"]
    out["completeness"]["sharpness_recomputed_from_saved_matrices_identical"] = bool(recomputed_ok)
    if not recomputed_ok:               # a saved output disagrees with its own record: no verdict until explained
        out["verdicts"]["combined"] = {"scenario": "no verdict",
                                       "reason": "sharpness recomputed from the saved matrices differs from the record"}
        return out
    chk, clamp_valid, first_fail = clamp_check(T, seeds, grid, D)
    out["test1"] = test1(S, D)
    out["test2"] = test2(S); out["test2"]["manipulation_check"] = chk
    v1, v2 = verdicts1(out["test1"], clamp_valid, D), verdicts2(out["test2"], clamp_valid, first_fail)
    raw_path = lambda s: os.path.join(res_dir, "exp70_raw", f"seed{s}.npz")
    ctl_path = lambda s: os.path.join(res_dir, "exp70_raw", f"ctl_seed{s}.npz")
    ids = [identity_per_seed(np.load(raw_path(s)), D) for s in seeds]
    I = {k: np.array([d[k] for d in ids]) for k in ids[0]}
    t3 = {"identity": {k: boot(mean_, v, key=f"id_{k}") for k, v in I.items()}}
    t3["identity"]["one_minus_rstar"] = boot(rstar_gap, I["r_x"], I["r_dev"], I["r_del"], key="one_minus_rstar")
    t3["identity"]["bca_check_one_minus_rstar"] = bca(rstar_gap_ax, I["r_x"], I["r_dev"], I["r_del"])
    ctl_names = ["typ_matched", "frozen"] + C["arms"]
    jobs = [(s, raw_path(s), D["decode_arms"], D["long_decode_arms"], ctl_path(s), ctl_names) for s in seeds]
    with mp.get_context("fork").Pool(min(10, len(seeds))) as pool:
        dec = dict(pool.map(decode_seed, jobs, chunksize=1))
    acc = {a: np.array([dec[s]["acc"][a] for s in seeds]) for a in D["decode_arms"]}
    dpr = {a: np.array([dec[s]["dprime"][a] for s in seeds]) for a in D["decode_arms"]}
    t3["accuracy"] = {a: boot(mean_, v, key=f"acc_{a}") for a, v in acc.items()}
    t3["dprime"] = {a: boot(mean_, v, key=f"dprime_{a}") for a, v in dpr.items()}
    t3["input_ceiling_posted"] = {"accuracy_mean": ic["accuracy_mean"], "dprime_mean": ic["dprime_mean"]}
    dv = decoding_verdicts(acc, dpr, ic)
    tc = np.array([dec[s]["transfer_ceiling"] for s in seeds]); tx = np.array([dec[s]["transfer_clock45"] for s in seeds])
    t3["transfer"] = {"ceiling_typ_rd1_to_typ_rd2": boot(mean_, tc, key="transfer_ceiling"),
                      "typ_rd1_to_clock45": boot(mean_, tx, key="transfer_clock45"),
                      "transfer_cost": boot(ratio_sums, tc - tx, tc - CHANCE, key="transfer_cost")}
    a200 = {a: np.array([dec[s]["acc200"][a] for s in seeds]) for a in D["long_decode_arms"]}
    t3["secondary_200ms"] = {"accuracy": {a: boot(mean_, v, key=f"acc200_{a}") for a, v in a200.items()},
                             "delta_clock45": boot(ratio_sums, a200["typ"] - a200["clock45"], a200["typ"] - CHANCE,
                                                   key="delta200_clock45")}
    t3["secondary_fisher_deg2"] = {a: {n: [dec[s]["fisher"][a][n] for s in seeds] for n in map(str, FISHER_N_CELLS)}
                                   for a in D["decode_arms"]}
    feat = SensoryEnvironment(N_in=NetworkConfig().N_in, n_patterns=NetworkConfig().n_patterns).pattern_centers
    t3["controllers"] = controllers(seeds, {s: np.load(ctl_path(s)) for s in seeds},
                                    {n: [dec[s]["ctl_acc"][n] for s in seeds] for n in ctl_names}, C["arms"], feat)
    t3["bono_clopath"] = bono_clopath(Ff)
    out["test3"] = t3
    g = t3["identity"]["one_minus_rstar"]
    k2 = "not testable" if g["point"] is None or g["lo"] is None else bool(g["lo"] <= 0 or g["point"] < K2_MIN)
    cost = t3["transfer"]["transfer_cost"]
    v3 = {"K2_fires": k2, "measurement_noise_explains_gap": bool(np.mean(I["r_probe"]) <= np.mean(I["r_x"])),
          "decoding": dv,
          "placement_claim": bool(k2 is False and cost["point"] >= K3_DELTA_MIN and cost["lo"] > 0),
          "bono_clopath_identity_recovery_withdrawn": t3["bono_clopath"]["identity_recovery_withdrawn"]}
    out["verdicts"] = {"test1": v1, "test2": v2, "test3": v3,
                       "combined": combine(v1, v2, v3, R["reproduction_checks_passed"], True),
                       "bca_agreement": bca_agreement(v1, v2, v3, out["test1"], out["test2"], t3, clamp_valid,
                                                      D["primary_delay"])}
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--input-ceiling", action="store_true"); g.add_argument("--code-test", metavar="DIR")
    a = ap.parse_args()
    if a.input_ceiling:
        json.dump(clean(input_ceiling(INPUT_CEILING_SEEDS)), open(os.path.join(RESULTS, "exp70_input_ceiling.json"), "w"),
                  indent=1, allow_nan=False)
        print("wrote results/exp70_input_ceiling.json (post it with the registration)")
        return
    res_dir = a.code_test or RESULTS
    if a.code_test and not os.path.exists(os.path.join(res_dir, "exp70_input_ceiling.json")):
        json.dump(clean(input_ceiling([1, 2])), open(os.path.join(res_dir, "exp70_input_ceiling.json"), "w"), indent=1)
    out = clean(read_all(res_dir))
    path = os.path.join(res_dir, "exp70_reading.json")
    json.dump(out, open(path, "w"), indent=1, allow_nan=False)
    if a.code_test:             # names only: a code test never shows a value or a verdict
        print(f"code test: wrote {path}; sections {sorted(out)}; verdict groups {sorted(out['verdicts'])}")
        return
    v = out["verdicts"]
    print("combined:", json.dumps(v["combined"], indent=1))
    if "test1" in v:
        print("Test 1: band", v["test1"]["band"], "| K1 fires:", v["test1"]["K1_fires"], "| survival claim:",
              v["test1"]["survival_claim"], "| substrate effect:", v["test1"]["substrate_effect"])
        print("Test 2: clamp valid:", v["test2"]["clamp_valid"], "| K4 fires:", v["test2"]["K4_fires"])
        print("Test 3: K2 fires:", v["test3"]["K2_fires"], "| K3 fires:", v["test3"]["decoding"]["K3_fires"],
              "| Bono-Clopath identity recovery withdrawn:", v["test3"]["bono_clopath_identity_recovery_withdrawn"])


if __name__ == "__main__":
    main()
