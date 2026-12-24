#!/usr/bin/env python3
"""Reading of experiment 75 (update_2026-12-02/PLAN.md sections 7 to 9): quantities, intervals, calls and bands.

It follows the frozen plan (SHA-256 98478445a971059e10138fe8fdae9f48f6b00d47e9ba290c37921afdba5f7ce9). Every call,
summary interval and classification here is computed automatically from the saved outputs.

Inputs: the per-job files of experiments/exp75_new_runs.py (results/exp75_raw_<set>/<spec>/seed<N>.json and .npz), the
declared records (results/exp70_declared_tests.json), the declared reading (results/exp70_reading.json: the primary
band), the declared secondary reading (results/exp70s_secondary_reading.json: the declared A4, reported first), the
checks (results/exp75_checks_<set>.json: the root of HC3), FIT0 (results/exp75_transcript_fits.json) and, for the
archive comparison, results/exp72a_biophysics_controls.json and results/exp73a_biophysics_controls_r2.json.

Intervals (PLAN.md sections 8.2, 8.3): the percentile interval of key k is analysis/exp70_reading.boot (imported
unchanged; stream default_rng([20261113, h(k)]), 10,000 paired resamples). BCa: scipy.stats.bootstrap(paired=True,
vectorized=True, method='BCa', n_resamples=10000, confidence_level=0.95, rng=default_rng([20261113, h(k + '|BCa')]));
the 90% and the Bonferroni-adjusted intervals come from the same distribution (bootstrap_result=, n_resamples=0).
At n <= 20 BCa governs every call and band (percentile beside; if BCa fails: "percentile (BCa failed)"); at n = 40
(A4c) the declared percentile method governs, with BCa beside.

Modes
  --self-test DIR   the known-answer tests of PLAN.md section 10.5 on synthetic per-seed files in DIR; PASS/FAIL only.
  --set D20         reads D20 (and D40 for A4c); writes results/exp75_reading.json.
  --set F20         reads F20 beside D20; writes results/exp75_reading_F20.json (F20 calls govern; PLAN.md 9.3).
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(ROOT, "update_2026-12-02", "runs", "numba_cache"))
os.environ.setdefault("MPLBACKEND", "Agg")
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "analysis")]

import argparse, glob, hashlib, json, math, time, warnings  # noqa: E401

import numpy as np
from scipy import stats

import exp75_new_runs as E75
from exp70_reading import boot, band_of, N_BOOT, BOOT_SEED  # imported unchanged (declared functions)
from gabaswitch import metrics as M

SESOI = 0.08                    # the declared smallest effect of interest and equivalence margin
K_FAMILY = 8                    # PLAN.md section 9.3: the F20 tests that carry conclusions
DEGRADED_REF_UPPER = 0.92       # PLAN.md section 8.1
LASTING_ETAS = (0.0, 0.0025, 0.005, 0.01)
RES = E75.RES
OUT_D20 = os.path.join(RES, "exp75_reading.json")
OUT_F20 = os.path.join(RES, "exp75_reading_F20.json")
LABEL = {"D20": "the first 20 of the 40 declared networks, after their declared results were known",
         "F20": "20 new networks drawn after the plan was fixed",
         "D40": "all 40 declared networks"}


class ReadError(Exception):
    """A condition that stops the reading (PLAN.md sections 4.6 and 10.5)."""


# ----------------------------------------------------------------------------------------------------------------- #
# statistics
# ----------------------------------------------------------------------------------------------------------------- #
STATS = {   # name -> (percentile statistic on (B, n) arrays, BCa statistic with an axis)
    "loss": (lambda a, r: 1.0 - a.mean(1) / r.mean(1), lambda a, r, axis: 1.0 - a.mean(axis) / r.mean(axis)),
    "rsum": (lambda num, den: num.sum(1) / den.sum(1), lambda num, den, axis: num.sum(axis) / den.sum(axis)),
    "mean": (lambda x: x.mean(1), lambda x, axis: x.mean(axis)),
    "change": (lambda a, r: a.mean(1) / r.mean(1) - 1.0, lambda a, r, axis: a.mean(axis) / r.mean(axis) - 1.0),
}


def h8(key: str) -> int:
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)


def _fin(x):
    return None if x is None or not np.isfinite(x) else float(x)


def bca_intervals(stat_ax, cols, key, adjusted=False, force_fail=False) -> dict:
    """BCa 95% and 90% intervals (and the Bonferroni-adjusted ones) from one bootstrap distribution."""
    try:
        if force_fail:
            raise RuntimeError("BCa forced to fail (known-answer test)")
        data = tuple(np.asarray(c, float) for c in cols)
        kw = dict(paired=True, vectorized=True, method="BCa")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = stats.bootstrap(data, stat_ax, n_resamples=N_BOOT, confidence_level=0.95,
                                  rng=np.random.default_rng([BOOT_SEED, h8(key + "|BCa")]), **kw)
            out = {"lo": float(res.confidence_interval.low), "hi": float(res.confidence_interval.high)}
            levels = [("lo90", "hi90", 0.90)]
            if adjusted:
                levels += [("lo_adj95", "hi_adj95", 1.0 - 0.05 / K_FAMILY), ("lo_adj90", "hi_adj90", 1.0 - 0.10 / K_FAMILY)]
            for a, b, cl in levels:
                r = stats.bootstrap(data, stat_ax, n_resamples=0, confidence_level=cl, bootstrap_result=res,
                                    rng=np.random.default_rng([BOOT_SEED, h8(key + "|BCa")]), **kw)
                out[a], out[b] = float(r.confidence_interval.low), float(r.confidence_interval.high)
        if not all(np.isfinite(v) for v in out.values()):
            raise FloatingPointError("non-finite BCa bound")
        return out
    except Exception as e:  # reported, never hidden
        return {"failed": f"{type(e).__name__}: {e}"}


def call_of(D, lo95, hi95, lo90, hi90) -> dict:
    """PLAN.md section 9.1, in the order remains, removed, partly."""
    if D is None or None in (lo95, hi95, lo90, hi90):
        return {"call": "not available"}
    remains = D >= SESOI and lo95 > 0
    removed = (-SESOI < lo90) and (hi90 < SESOI)
    out = {"call": "remains" if remains else "removed" if removed else "partly"}
    if remains and removed:
        out["flag"] = "point outside its own interval; the order decided"
    notes = []
    if D < 0 and out["call"] == "partly":
        notes.append("(arm sharper than typical)")
    if D <= -SESOI and hi95 < 0:
        notes.append("(arm sharper than typical by at least 0.08)")
    if notes:
        out["note"] = " ".join(notes)
    return out


class Reader:
    def __init__(self):
        self.Q = {}

    def q(self, key: str, stat: str, cols, *, call=False, adjusted=False, governing=None, force_bca_fail=False,
          na_reason=None, meta=None) -> dict:
        if key in self.Q:
            raise ReadError(f"two quantities share the key {key}")
        if na_reason is not None:
            self.Q[key] = {"key": key, "not_available": na_reason, **(meta or {})}
            return self.Q[key]
        cols = [np.asarray(c, float) for c in cols]
        n = cols[0].shape[0]
        if any(c.shape != (n,) for c in cols) or any(not np.all(np.isfinite(c)) for c in cols):
            raise ReadError(f"{key}: per-seed inputs are not aligned or not finite (should have been 'not available')")
        sp, sa = STATS[stat]
        pct = boot(sp, *cols, key=key)
        bca = bca_intervals(sa, cols, key, adjusted=adjusted, force_fail=force_bca_fail)
        gov = governing or ("BCa" if n <= 20 else "percentile")
        if gov == "BCa" and "failed" in bca:
            gov = "percentile (BCa failed)"
        src = bca if gov == "BCa" else {k: pct[k] for k in ("lo", "hi", "lo90", "hi90")}
        rec = {"key": key, "stat": stat, "n_seeds": int(n), "point": pct["point"], "governing": gov,
               "lo": _fin(src["lo"]), "hi": _fin(src["hi"]), "lo90": _fin(src["lo90"]), "hi90": _fin(src["hi90"]),
               "percentile": {k: pct[k] for k in ("lo", "hi", "lo90", "hi90")},
               "percentile_stream": f"default_rng([{BOOT_SEED}, h('{key}')])",
               "bca": bca, "bca_stream": f"default_rng([{BOOT_SEED}, h('{key}|BCa')])",
               "n_boot_nonfinite": pct.get("n_boot_nonfinite"),
               "per_seed_inputs": [[float(x) for x in c] for c in cols]}
        if call:
            rec.update(call_of(rec["point"], rec["lo"], rec["hi"], rec["lo90"], rec["hi90"]))
            alt = call_of(pct["point"], pct["lo"], pct["hi"], pct["lo90"], pct["hi90"])["call"]
            rec["call_percentile"] = alt
            rec["call_differs_under_percentile"] = bool(alt != rec["call"])
            if adjusted and "failed" not in bca:
                rec["call_bonferroni"] = call_of(rec["point"], bca["lo_adj95"], bca["hi_adj95"], bca["lo_adj90"],
                                                 bca["hi_adj90"])["call"]
        if meta:
            rec.update(meta)
        self.Q[key] = rec
        return rec


def ratio_with_rule(R: Reader, key, num, den, den_loss_cols, band_gate=None):
    """A ratio of differences with the rule of PLAN.md section 8.4 (its denominator as a fraction of typical
    sharpness, key <key>|den) and, for F, the declared band with the D_clock gate (section 9.8)."""
    d = R.q(key + "|den", "loss", den_loss_cols)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = R.q(key, "rsum", [num, den])
    q["denominator_lower_bound"] = d["lo"]
    if d["lo"] is None or d["lo"] < SESOI:
        q["interpretation"] = "not interpreted (denominator lower 95% bound below 0.08 of typical sharpness)"
    else:
        q["interpretation"] = "interpreted"
    if band_gate is not None:
        gate_lo = band_gate.get("lo")
        if gate_lo is None or gate_lo < SESOI:
            q["band"] = "uninformative (the matching D_clock lower bound is below 0.08)"
        else:
            q["band"] = band_of({"point": q["point"], "lo": q["lo"]})
            if q["percentile"]["lo"] is not None:
                q["band_percentile"] = band_of({"point": q["point"], "lo": q["percentile"]["lo"]})
    return q


# ----------------------------------------------------------------------------------------------------------------- #
# loading the per-job files
# ----------------------------------------------------------------------------------------------------------------- #
CODE_FILES_PREFIXES = ("experiments/", "gabaswitch/", "analysis/")


def load_spec(root, set_name, spec, seeds, code_stamps: dict):
    """Per-seed job files of one spec, in the set's seed order. Stops on a seed-order or identity mismatch, on a
    content hash mismatch, on N8, and on code stamps that differ between files. Returns (jobs per seed or None,
    problems)."""
    d = os.path.join(root, f"exp75_raw_{set_name}", spec)
    jobs, problems = [], []
    for s in seeds:
        cands = sorted(glob.glob(os.path.join(d, f"seed{s}.json")) + glob.glob(os.path.join(d, f"seed{s}.v*.json")))
        loaded = [(c, json.load(open(c))) for c in cands]
        n_failed = sum(1 for _, j in loaded if j.get("status") != "ok")
        ok = [(c, j) for c, j in loaded if j.get("status") == "ok"]
        if not ok:
            jobs.append(None)
            problems.append(f"{spec} seed {s}: no successful job file ({n_failed} failed)")
            continue
        path, J = ok[-1]
        if int(J["seed"]) != int(s) or J["set"] != set_name or J["spec"] != spec:
            raise ReadError(f"{path}: the file's set, spec or seed differs from the reading's ({set_name}, {spec}, {s})")
        if [int(x) for x in J["stamps"]["seeds"]] != [int(x) for x in seeds]:
            raise ReadError(f"{path}: the job lists the set's seeds in another order")
        for r in J["records"]:
            if int(r.get("seed", -1)) != int(s):
                raise ReadError(f"{path}: a record's seed differs from the file's seed")
        for p, hsh in J["stamps"].get("module_sha256", {}).items():
            if not p.startswith(CODE_FILES_PREFIXES):
                continue
            if code_stamps.setdefault(p, hsh) != hsh:
                raise ReadError(f"{path}: code stamp of {p} differs from another file of the set; per-seed files with "
                                f"different code stamps are never combined (PLAN.md section 4.6)")
        raw = None
        if J.get("raw_file"):
            rp = os.path.join(os.path.dirname(path), J["raw_file"])
            if E75.sha256_file(rp) != J["raw_sha256"]:
                raise ReadError(f"{rp}: content hash differs from the job record")
            raw = np.load(rp)
        for r in J["records"]:
            if "not_available" in r:
                continue
            arm = r["arm"]
            v = float(np.mean([M.mean_selectivity(m, E75.FEAT0) for m in raw[f"{arm}__devprobe_adult"]]))
            if r["adult"]["mean_selectivity"] is None or v != r["adult"]["mean_selectivity"]:
                raise ReadError(f"N8: {path} {arm}: sharpness recomputed from devprobe_adult differs from the record")
            for ph in r.get("adult_phases", []):
                v2 = float(np.mean([M.mean_selectivity(m, E75.FEAT0)
                                    for m in raw[f"{arm}__{E75.eta_tag(ph['eta'])}__probe_last3"]]))
                if ph["adult"]["sel"] is None or v2 != ph["adult"]["sel"]:
                    raise ReadError(f"N8: {path} {arm} eta {ph['eta']}: adult sharpness differs from its matrices")
        J["_path"] = os.path.relpath(path, ROOT) if path.startswith(ROOT) else path
        J["_n_failed_files"] = n_failed
        jobs.append(J)
    return jobs, problems


def arm_values(jobs, seeds, arm, getter):
    """Per-seed values of one arm in seed order, or (None, reason) naming the arm and the seeds that are missing."""
    vals, bad = [], []
    for s, J in zip(seeds, jobs):
        if J is None:
            bad.append(f"seed {s} (job missing or failed)")
            vals.append(np.nan)
            continue
        rr = [r for r in J["records"] if r["arm"] == arm]
        if not rr or "not_available" in rr[0]:
            bad.append(f"seed {s} ({rr[0]['not_available'] if rr else 'arm not run'})")
            vals.append(np.nan)
            continue
        v = getter(rr[0])
        if v is None or not np.isfinite(v):
            bad.append(f"seed {s} (non-finite value)")
            vals.append(np.nan)
            continue
        vals.append(float(v))
    if bad:
        return None, f"arm {arm}: " + "; ".join(bad)
    return np.array(vals, float), None


def counts(jobs, arms):
    out = {}
    for arm in arms:
        recs = [next((r for r in J["records"] if r["arm"] == arm), None) for J in jobs if J is not None]
        out[arm] = {"run": sum(1 for r in recs if r is not None and "not_available" not in r),
                    "failed_files": sum(J["_n_failed_files"] for J in jobs if J is not None),
                    "missing_jobs": sum(1 for J in jobs if J is None),
                    "nan": sum(1 for r in recs if r is not None and "adult" in r and
                               r["adult"].get("mean_selectivity_n_nonfinite", 0) > 0),
                    "zero": sum(1 for r in recs if r is not None and "adult" in r and
                                r["adult"].get("mean_selectivity_n_zero", 0) > 0)}
    return out


# ----------------------------------------------------------------------------------------------------------------- #
# quantities per family
# ----------------------------------------------------------------------------------------------------------------- #
S_DEV = lambda r: r["adult"]["mean_selectivity"]  # noqa: E731
RATE = lambda r: r["adult"]["rateE"]  # noqa: E731
EI = lambda r: r["adult"]["ei_ratio"]  # noqa: E731


def safe(getter):
    """For descriptive read-outs only: a record without the field gives a missing value, not a crash."""
    def g(r):
        try:
            return getter(r)
        except (KeyError, TypeError, IndexError, ZeroDivisionError):
            return None
    return g


def q_or_na(R, key, stat, arrays, reasons, **kw):
    bad = [r for r in reasons if r]
    if bad:
        return R.q(key, stat, None, na_reason="; ".join(bad))
    return R.q(key, stat, arrays, **kw)


def dev_spec(R, set_name, spec, jobs, seeds, typ_core, own_typ=True):
    """D_clock, D_M, R (calls), F_lag (band), C, typ_ratio (flag), S and rate/E-I ratios (descriptive)."""
    k = lambda q: f"exp75|{set_name}|{spec}|{q}"  # noqa: E731
    arms = ("typ", "clock45", "lag45", "dose45") if own_typ else ("clock45", "lag45", "dose45")
    S, why = {}, {}
    for a in arms:
        S[a], why[a] = arm_values(jobs, seeds, a, S_DEV)
    if not own_typ:
        S["typ"], why["typ"] = typ_core["S"]
    out = {"label": LABEL.get(set_name, set_name), "n": counts(jobs, arms)}
    for a in arms:
        q_or_na(R, k(f"S.{a}"), "mean", [S[a]], [why[a]])
    out["D_clock"] = q_or_na(R, k("D_clock"), "loss", [S["clock45"], S["typ"]], [why["clock45"], why["typ"]], call=True)
    out["D_M"] = q_or_na(R, k("D_M"), "loss", [S["dose45"], S["typ"]], [why["dose45"], why["typ"]], call=True)
    out["R"] = q_or_na(R, k("R"), "loss", [S["lag45"], S["typ"]], [why["lag45"], why["typ"]], call=True)
    if not (why["typ"] or why["lag45"] or why["clock45"]):
        out["F_lag"] = ratio_with_rule(R, k("F_lag"), S["typ"] - S["lag45"], S["typ"] - S["clock45"],
                                       [S["clock45"], S["typ"]], band_gate=out["D_clock"])
    else:
        R.q(k("F_lag|den"), "loss", None, na_reason="; ".join(x for x in (why["typ"], why["clock45"]) if x) or "n/a")
        out["F_lag"] = R.q(k("F_lag"), "rsum", None, na_reason="; ".join(
            x for x in (why["typ"], why["lag45"], why["clock45"]) if x))
    if not (why["typ"] or why["dose45"] or why["clock45"]):
        out["C"] = ratio_with_rule(R, k("C"), S["typ"] - S["dose45"], S["typ"] - S["clock45"],
                                   [S["clock45"], S["typ"]])
    else:
        R.q(k("C|den"), "loss", None, na_reason="; ".join(x for x in (why["typ"], why["clock45"]) if x) or "n/a")
        out["C"] = R.q(k("C"), "rsum", None, na_reason="; ".join(
            x for x in (why["typ"], why["dose45"], why["clock45"]) if x))
    if own_typ:
        tr = q_or_na(R, k("typ_ratio"), "rsum", [S["typ"], typ_core["S"][0]], [why["typ"], typ_core["S"][1]])
        if "not_available" not in tr:
            tr["degraded_reference"] = bool(tr["hi"] is not None and tr["hi"] < DEGRADED_REF_UPPER)
        out["typ_ratio"] = tr
    for a in ("clock45", "lag45", "dose45"):
        typ_rate = arm_values(jobs, seeds, "typ", RATE) if own_typ else typ_core["rateE"]
        typ_ei = arm_values(jobs, seeds, "typ", EI) if own_typ else typ_core["ei"]
        ra, wa = arm_values(jobs, seeds, a, RATE)
        ea, we = arm_values(jobs, seeds, a, EI)
        q_or_na(R, k(f"rateE_ratio.{a}"), "rsum", [ra, typ_rate[0]], [wa, typ_rate[1]])
        q_or_na(R, k(f"ei_ratio_ratio.{a}"), "rsum", [ea, typ_ei[0]], [we, typ_ei[1]])
    # descriptive (PLAN.md section 8.1): prenatal rate summaries and the adult share of E->E synapses alive
    for a in arms:
        for name, getter in (("pre_max_rateE", lambda r: r["prenatal"]["max_rateE"]),
                             ("pre_n_silent_ages", lambda r: float(r["prenatal"]["n_silent_ages"])),
                             ("ee_alive_share", lambda r: r["traj"]["ee_alive"][-1] / r["schedule"]["ee_initial"])):
            v, w = arm_values(jobs, seeds, a, safe(getter))
            q_or_na(R, k(f"{name}.{a}"), "mean", [v], [w])
    info = next((J.get("info", {}) for J in jobs if J is not None), {})
    out["schedule"] = info.get("schedule")
    out["files"] = [J["_path"] if J is not None else None for J in jobs]
    return out


def adult_family(R, set_name, jobs, seeds):
    """PLAN.md sections 7.1 and 9.6."""
    out = {"label": LABEL.get(set_name, set_name), "n": counts(jobs, E75.ADULT_ARMS)}
    k = lambda tag, q: f"exp75|{set_name}|adult.{tag}|{q}"  # noqa: E731

    def phase_vals(arm, eta, field="sel"):
        def g(r):
            ph = [p for p in r.get("adult_phases", []) if float(p["eta"]) == float(eta)]
            return ph[0]["adult"][field] if ph else None
        return arm_values(jobs, seeds, arm, g)
    Sdev, wdev = arm_values(jobs, seeds, "typ", S_DEV)
    S0, w0 = phase_vals("typ", 0.0)
    info = next((J.get("info", {}) for J in jobs if J is not None), {})
    xt = info.get("X_typ")
    out["X_typ"] = xt
    out["per_eta"] = {}
    for eta in E75.ETAS:
        tag = E75.eta_tag(eta)
        St, wt = phase_vals("typ", eta)
        Sc, wc = phase_vals("clock45", eta)
        Sd, wd = phase_vals("dose45", eta)
        adj = float(eta) in LASTING_ETAS
        e = {"eta": float(eta), "dose_frac": (None if xt is None else 120.0 * float(eta) / float(xt))}
        for a, (v, w) in (("typ", (St, wt)), ("clock45", (Sc, wc)), ("dose45", (Sd, wd))):
            q_or_na(R, k(tag, f"S.{a}"), "mean", [v], [w])
        e["D_clock"] = q_or_na(R, k(tag, "D_clock"), "loss", [Sc, St], [wc, wt], call=True, adjusted=adj)
        e["D_M"] = q_or_na(R, k(tag, "D_M"), "loss", [Sd, St], [wd, wt], call=True, adjusted=adj)
        e["D0_clock"] = q_or_na(R, k(tag, "D0_clock"), "loss", [Sc, S0], [wc, w0], call=True)
        e["D0_M"] = q_or_na(R, k(tag, "D0_M"), "loss", [Sd, S0], [wd, w0], call=True)
        e["Ddev_clock"] = q_or_na(R, k(tag, "Ddev_clock"), "loss", [Sc, Sdev], [wc, wdev])
        e["Ddev_M"] = q_or_na(R, k(tag, "Ddev_M"), "loss", [Sd, Sdev], [wd, wdev])
        e["typ_change"] = q_or_na(R, k(tag, "typ_change"), "change", [St, S0], [wt, w0])
        for a in ("clock45", "dose45"):
            ra, wra = phase_vals(a, eta, "rateE")
            rt, wrt = phase_vals("typ", eta, "rateE")
            ea, wea = phase_vals(a, eta, "ei_ratio")
            et, wet = phase_vals("typ", eta, "ei_ratio")
            q_or_na(R, k(tag, f"rateE_ratio.{a}"), "rsum", [ra, rt], [wra, wrt])
            q_or_na(R, k(tag, f"ei_ratio_ratio.{a}"), "rsum", [ea, et], [wea, wet])
        out["per_eta"][tag] = {kk: (vv if not isinstance(vv, dict) else {x: vv.get(x) for x in (
            "key", "point", "lo", "hi", "lo90", "hi90", "governing", "call", "call_bonferroni", "note",
            "not_available")}) for kk, vv in e.items()}

    def calls(q):
        return [out["per_eta"][E75.eta_tag(e)][q].get("call") for e in E75.ETAS]

    def smallest_removing(q):
        cs = calls(q)
        for i, e in enumerate(E75.ETAS):
            if all(c == "removed" for c in cs[i:]):
                return float(e)
        return "none"
    out["smallest_removing_gain"] = {"primary": {q: smallest_removing(q) for q in ("D_clock", "D_M")},
                                     "secondary": {q: smallest_removing(q) for q in ("D0_clock", "D0_M")}}
    out["lasting_rule"] = {}
    for q in ("D_clock", "D_M"):
        c_un = [out["per_eta"][E75.eta_tag(e)][q].get("call") for e in LASTING_ETAS]
        c_bf = [out["per_eta"][E75.eta_tag(e)][q].get("call_bonferroni") for e in LASTING_ETAS]
        held_un = all(c == "remains" for c in c_un)
        held_bf = all(c == "remains" for c in c_bf)
        out["lasting_rule"][q] = {"calls_up_to_0.01": c_un, "calls_bonferroni_up_to_0.01": c_bf,
                                  "held_unadjusted": held_un, "held_bonferroni_k8": held_bf,
                                  "wording": ("lasting, while adult plasticity is set to zero" if held_bf else
                                              "held without correction for the eight tests" if held_un else
                                              "not lasting by the rule; give the dose curve instead"),
                                  "governing_set_for_the_paper": "F20 (PLAN.md section 9.6)"}
    # spike thresholds of the uncapped developments (PLAN.md sections 4.7 and 8.2)
    thr = {}
    grid = next((r["grid"] for J in jobs if J is not None for r in J["records"] if "grid" in r), None)
    if grid is not None:
        for a in E75.ADULT_ARMS:
            for i, age in enumerate(grid):
                v, w = arm_values(jobs, seeds, a, lambda r, i=i: r["thr_traj"]["share_below_m50p5"][i])
                key = f"exp75|{set_name}|adult|thr_below_cap.{a}.{age:g}"
                q = q_or_na(R, key, "mean", [v], [w])
                thr[f"{a}.{age:g}"] = {x: q.get(x) for x in ("key", "point", "lo", "hi", "not_available")}
    out["thr_below_cap"] = thr
    out["gate_declared"] = {f"{r['arm']}@{J['seed']}": r.get("gate_declared") for J in jobs if J is not None
                            for r in J["records"] if "gate_declared" in r}
    out["files"] = [J["_path"] if J is not None else None for J in jobs]
    return out


def a4c_family(R, root):
    """PLAN.md section 7.4: the declared A4 first, then the corrected one (declared formulas, new names)."""
    seeds = E75.seed_set("D40")
    jobs, problems = load_spec(root, "D40", "A4c", seeds, {})
    sec = json.load(open(os.path.join(RES, "exp70s_secondary_reading.json")))["A4"]
    primary_band = json.load(open(os.path.join(RES, "exp70_reading.json")))["verdicts"]["test1"]["band"]
    chk = json.load(open(os.path.join(RES, "exp75_checks_D20.json")))
    root_hc3 = chk["schedule_checks"]["A4c"]["d_m_corrected"]
    inp = E75.a4c_input()
    hc4 = True
    for J in jobs:
        if J is None:
            continue
        for r in J["records"]:
            m = r.get("schedule", {})
            hc4 &= (m.get("midpoint_pcw") == inp["midpoint_pcw"] and m.get("slope_per_log2") == inp["slope_per_log2"]
                    and m.get("n0") == float(E75.grounding().nkcc1(500.0)) and m.get("d_m") == root_hc3
                    and m.get("input") == "corrected")
    if not hc4:
        raise ReadError("HC4: an A4c record's midpoint, slope, n0 or delay differs from the plan's values or the HC3 root")
    S, why = {}, {}
    for a in ("H_typ", "H_clock", "H_lag", "H_dose"):
        S[a], why[a] = arm_values(jobs, seeds, a, S_DEV)
    rt, wrt = arm_values(jobs, seeds, "H_typ", RATE)
    rc, wrc = arm_values(jobs, seeds, "H_clock", RATE)
    et, wet = arm_values(jobs, seeds, "H_typ", EI)
    ec, wec = arm_values(jobs, seeds, "H_clock", EI)
    gov = "percentile"
    o = {"declared_A4_first": {"source": "results/exp70s_secondary_reading.json -> A4 (declared; reported first)",
                               **sec},
         "label": "unclamped: not shown independent of prenatal dynamics", "set": "D40", "seeds_n": len(seeds),
         "input": inp, "d_m_corrected": root_hc3, "HC4": hc4, "problems": problems,
         "n": counts(jobs, ("H_typ", "H_clock", "H_lag", "H_dose"))}
    o["A4c_deficit_H"] = q_or_na(R, "A4c_deficit_H", "loss", [S["H_clock"], S["H_typ"]], [why["H_clock"], why["H_typ"]],
                                 governing=gov)
    if not (why["H_typ"] or why["H_lag"] or why["H_clock"]):
        o["A4c_F_H"] = R.q("A4c_F_H", "rsum", [S["H_typ"] - S["H_lag"], S["H_typ"] - S["H_clock"]], governing=gov)
    else:
        o["A4c_F_H"] = R.q("A4c_F_H", "rsum", None, na_reason="an A4c arm is missing")
    o["A4c_D_M_H"] = q_or_na(R, "A4c_D_M_H", "loss", [S["H_dose"], S["H_typ"]], [why["H_dose"], why["H_typ"]],
                             governing=gov)
    o["A4c_rateE_ratio"] = q_or_na(R, "A4c_rateE_ratio", "rsum", [rc, rt], [wrc, wrt], governing=gov)
    o["A4c_ei_ratio_ratio"] = q_or_na(R, "A4c_ei_ratio_ratio", "rsum", [ec, et], [wec, wet], governing=gov)

    def gated(dlo, F, lo_field):
        if dlo is None or dlo < SESOI:
            return "uninformative"
        return band_of({"point": F["point"], "lo": lo_field})
    d, F = o["A4c_deficit_H"], o["A4c_F_H"]
    if "not_available" in d or "not_available" in F:
        o["band_H"], o["band_differs"] = None, None
    else:
        o["band_H"] = gated(d["lo"], F, F["lo"])                       # declared percentile method governs (n = 40)
        bl = d["bca"].get("lo") if "failed" not in d["bca"] else None
        fl = F["bca"].get("lo") if "failed" not in F["bca"] else None
        o["band_H_bca"] = gated(bl, F, fl) if (bl is not None and fl is not None) else "BCa failed"
        o["band_disagreement_percentile_vs_bca"] = bool(o["band_H"] != o["band_H_bca"])
        o["band_differs"] = bool(o["band_H"] != "uninformative" and o["band_H"] != primary_band)
    o["primary_band"] = primary_band
    o["reporting_rule"] = ("declaration line 370: the declared A4 first (exp70s:A4.*), then the corrected one, with a "
                           "dated note; if band_differs, the Abstract's robustness clause gains one clause and the "
                           "deviation table records it; A4 never changes the scenario")
    decl_typ, wdt = typ_core_declared(seeds)
    tr = q_or_na(R, "exp75|D40|A4c|typ_ratio", "rsum", [S["H_typ"], decl_typ], [why["H_typ"], wdt], governing=gov)
    o["typ_ratio_descriptive"] = {x: tr.get(x) for x in ("key", "point", "lo", "hi", "not_available")}
    o["files"] = [J["_path"] if J is not None else None for J in jobs]
    return o


def typ_core_declared(seeds):
    d = json.load(open(os.path.join(RES, "exp70_declared_tests.json")))
    T = {int(r["seed"]): r for r in d["records"] if r["arm"] == "typ"}
    v = [T[s]["adult"]["mean_selectivity"] if s in T else None for s in seeds]
    if any(x is None for x in v):
        return None, "declared typ record missing"
    return np.array(v, float), None


def archive_comparison(spec_out: dict, set_name: str, spec: str) -> dict:
    """PLAN.md section 7.2: the archived NKCC1 levels compared with their archived 20-seed point values (reported,
    not a gate; exp72a and exp73a were never reproduced)."""
    if set_name != "D20":
        return {}
    src = {"nkcc1.flat0.1517": ("exp72a_biophysics_controls.json", ("control_r1d", "flat_NKCC1")),
           "nkcc1.flat0.3704": ("exp73a_biophysics_controls_r2.json", ("r2_nkcc1", "flat_NKCC1_premean")),
           "nkcc1.rising": ("exp73a_biophysics_controls_r2.json", ("r2_nkcc1", "rising_NKCC1_brainspan"))}
    if spec not in src:
        return {}
    f, path = src[spec]
    a = json.load(open(os.path.join(RES, f)))
    for p in path:
        a = a[p]
    diffs = {}
    for arm in ("typ", "clock45", "lag45", "dose45"):
        mine = spec_out.get("S_points", {}).get(arm)
        arch = a["arms"][arm]["selectivity"]["point"]
        diffs[f"S.{arm}"] = None if mine is None else abs(mine - arch)
    for qa, qm in (("deficit_clock45", "D_clock"), ("D_M45", "D_M"), ("R_lag45", "R"), ("F_lag45", "F_lag")):
        mine = spec_out.get(qm, {}).get("point")
        arch = a[qa]["point"]
        diffs[qm] = None if mine is None or arch is None else abs(mine - arch)
    vals = [v for v in diffs.values() if v is not None]
    return {"archive": f"arch|{f}|{'.'.join(path)}", "abs_diff": diffs, "largest_abs_diff": max(vals) if vals else None,
            "note": "reported, not a gate (PLAN.md section 5)"}


# ----------------------------------------------------------------------------------------------------------------- #
# whole readings
# ----------------------------------------------------------------------------------------------------------------- #
DEV_SPECS = [s for s, _ in E75.NK_SPECS] + ["tl.term", "ts.45"] + ["fit." + n for n in E75.FIT1_ORDER]


def read_set(R, root, set_name, seeds):
    code = {}
    out = {"label": LABEL[set_name], "seeds": seeds, "problems": [], "specs": {}}
    jobs, pr = load_spec(root, set_name, "adult", seeds, code)
    out["problems"] += pr
    out["adult"] = adult_family(R, set_name, jobs, seeds)
    typ_core = {"S": arm_values(jobs, seeds, "typ", S_DEV),  # equal to the declared/core typ by the adult gate
                "rateE": arm_values(jobs, seeds, "typ", RATE), "ei": arm_values(jobs, seeds, "typ", EI)}
    out["core_typ_source"] = ("the adult block's typ developments (H.build), which equal the declared records "
                              "(D20) or the exp74 F20 core records (F20) by the gate of PLAN.md section 7.1")
    for spec in DEV_SPECS:
        jobs, pr = load_spec(root, set_name, spec, seeds, code)
        out["problems"] += pr
        if all(J is None for J in jobs):
            out["specs"][spec] = {"not_run": "not run (computing time) or no successful job"}
            continue
        o = dev_spec(R, set_name, spec, jobs, seeds, typ_core, own_typ=(spec != "ts.45"))
        o["S_points"] = {a: R.Q.get(f"exp75|{set_name}|{spec}|S.{a}", {}).get("point")
                         for a in ("typ", "clock45", "lag45", "dose45")}
        o["archive_comparison"] = archive_comparison(o, set_name, spec)
        out["specs"][spec] = {kk: (vv if not isinstance(vv, dict) or "key" not in vv else
                                   {x: vv.get(x) for x in ("key", "point", "lo", "hi", "lo90", "hi90", "governing",
                                                           "call", "call_percentile", "note", "band",
                                                           "band_percentile", "interpretation",
                                                           "denominator_lower_bound", "degraded_reference",
                                                           "not_available")})
                              for kk, vv in o.items()}
    # NKCC1: the range of levels over which each deficit remains (PLAN.md section 9.4)
    lv = []
    for spec, level in E75.NK_SPECS:
        if spec == "nkcc1.rising" or spec not in out["specs"] or "not_run" in out["specs"][spec]:
            continue
        sc = out["specs"][spec].get("schedule") or {}
        lv.append((spec, out["specs"][spec]))
    out["nkcc1_levels_remaining"] = {q: [s for s, o in lv if (o.get(q) or {}).get("call") == "remains"]
                                     for q in ("D_clock", "D_M", "R")}
    out["code_stamps"] = code
    calls = [v for k, v in R.Q.items() if k.startswith(f"exp75|{set_name}|") and "call" in v]
    out["n_calls"] = len(calls)
    out["n_calls_differ_under_percentile"] = sum(1 for v in calls if v.get("call_differs_under_percentile"))
    return out


def exp74_core_gate(seeds, adult_jobs_typ_values, d=None) -> dict:
    """F20: the adult block's typ, clock45 and dose45 developments equal the exp74 F20 core records exactly (a gate
    per seed, applied when both exist; PLAN.md section 7.1)."""
    d = d or os.path.join(RES, "exp74_raw_F20", "core")
    if not os.path.isdir(d):
        return {"applied": False, "reason": f"{os.path.relpath(d, ROOT)} not found"}
    found, res = 0, {}
    for s in seeds:
        # exp74 writes results/exp74_raw_F20/core/seed<N>.json (or seed<N>.<time stamp>_<i>.json beside it); its
        # "records" is a dict keyed by arm label; a failed job carries "failed" and is skipped
        files = sorted(glob.glob(os.path.join(d, f"seed{s}.json")) + glob.glob(os.path.join(d, f"seed{s}.*.json")))
        recs = []
        for f in files:
            try:
                J = json.load(open(f))
            except Exception:
                continue
            if J.get("failed") or int(J.get("seed", -1)) != int(s):
                continue
            rr = J.get("records") or {}
            recs += list(rr.values()) if isinstance(rr, dict) else list(rr)
        for arm in E75.ADULT_ARMS:
            ref = next((r for r in recs if r.get("arm") == arm and int(r.get("seed", -1)) == int(s)
                        and isinstance(r.get("adult"), dict)), None)
            mine = adult_jobs_typ_values.get((arm, s))
            if ref is None or mine is None:
                res[f"{arm}@{s}"] = None
                continue
            found += 1
            res[f"{arm}@{s}"] = bool(ref["adult"].get("mean_selectivity") == mine)
    if found == 0:
        return {"applied": False, "reason": "no exp74 F20 core record with arm, seed and adult values was recognised",
                "per_seed": res}
    return {"applied": True, "n_compared": found, "all_equal": all(v for v in res.values() if v is not None),
            "per_seed": res}


TREE_FIELDS = ("key", "point", "lo", "hi", "lo90", "hi90", "governing", "percentile", "call", "call_percentile",
               "call_bonferroni", "note", "flag", "band", "band_percentile", "interpretation", "denominator_lower_bound",
               "degraded_reference", "n_seeds", "not_available")


def tree_view(Q: dict) -> dict:
    """The same quantities without '|' in their paths (for provenance tags inside markdown tables):
    tree.<set>.<spec>.<quantity>; the fixed A4c names go under tree.D40.A4c."""
    t = {}
    for k, v in Q.items():
        parts = k.split("|")
        if len(parts) == 4:
            _, s, spec, q = parts
        elif k.startswith("A4c_"):
            s, spec, q = "D40", "A4c", k
        else:
            continue
        t.setdefault(s, {}).setdefault(spec, {})[q] = {f: v[f] for f in TREE_FIELDS if f in v}
        if "bca" in v and "failed" not in v["bca"]:
            t[s][spec][q]["bca"] = v["bca"]
    return t


def stamps_reading(sets) -> dict:
    st = E75.plan_gate()
    env = E75.env_gate()
    st.update({"lock_sha256": env["lock_sha256"], "versions": env["versions"], "cpu": env["cpu"],
               "interpreter": sys.executable, "start_utc": E75.utc_now()})
    st.update(E75.git_stamps())
    st["reading_script_sha256"] = E75.sha256_file(os.path.abspath(__file__))
    st["harness_sha256"] = E75.sha256_file(os.path.join(ROOT, "experiments", "exp75_new_runs.py"))
    st["module_sha256"] = E75.module_hashes()
    st["inputs_sha256"] = {f: E75.sha256_file(os.path.join(RES, f)) for f in (
        "exp70_declared_tests.json", "exp70_reading.json", "exp70s_secondary_reading.json", "exp75_transcript_fits.json",
        "exp72a_biophysics_controls.json", "exp73a_biophysics_controls_r2.json") if os.path.exists(os.path.join(RES, f))}
    for s in sets:
        p = os.path.join(RES, f"exp75_checks_{s}.json")
        if os.path.exists(p):
            st["inputs_sha256"][f"exp75_checks_{s}.json"] = E75.sha256_file(p)
    st["sets"] = list(sets)
    st["role"] = E75.ROLE
    return st


def main_read(set_name):
    t0 = time.time()
    E75.start_asserts()
    R = Reader()
    if set_name == "D20":
        out_path = OUT_D20
        if os.path.exists(out_path):
            sys.exit(f"REFUSED: {out_path} exists; never overwritten")
        st = stamps_reading(["D20"])
        chk = json.load(open(os.path.join(RES, "exp75_checks_D20.json")))
        if not chk.get("all_gates_pass"):
            sys.exit("REFUSED: the block 1 checks did not all pass")
        out = {"experiment": "exp75_reading", "stamps": st, "sets": {}}
        out["sets"]["D20"] = read_set(R, RES, "D20", E75.seed_set("D20"))
        out["A4c_D40"] = a4c_family(R, RES)
    else:
        out_path = OUT_F20
        if os.path.exists(out_path):
            sys.exit(f"REFUSED: {out_path} exists; never overwritten")
        st = stamps_reading(["D20", "F20"])
        for s in ("D20", "F20"):
            c = json.load(open(os.path.join(RES, f"exp75_checks_{s}.json")))
            if not c.get("all_gates_pass"):
                sys.exit(f"REFUSED: the block 1 checks of {s} did not all pass")
        out = {"experiment": "exp75_reading_F20", "stamps": st, "sets": {}}
        RD = Reader()                       # D20 recomputed beside F20 (identical script, identical streams)
        out["sets"]["D20"] = read_set(RD, RES, "D20", E75.seed_set("D20"))
        seeds = E75.seed_set("F20")
        out["sets"]["F20"] = read_set(R, RES, "F20", seeds)
        adult_jobs, _ = load_spec(RES, "F20", "adult", seeds, {})
        mine = {(r["arm"], int(J["seed"])): r["adult"]["mean_selectivity"] for J in adult_jobs if J is not None
                for r in J["records"]}
        out["sets"]["F20"]["adult"]["gate_exp74_core"] = exp74_core_gate(seeds, mine)
        side = {}
        for k, v in R.Q.items():
            if "call" not in v or not k.startswith("exp75|F20|"):
                continue
            kd = k.replace("exp75|F20|", "exp75|D20|", 1)
            cd = RD.Q.get(kd, {}).get("call")
            side[k] = {"F20": v["call"], "D20": cd, "differ": bool(cd is not None and cd != v["call"]),
                       "sentence_rule": "On the first 20 declared networks the call was <D20>; on the 20 new networks "
                                        "it was <F20>." + (" The two sets disagree; the conclusion rests on the new "
                                                           "networks." if (cd is not None and cd != v["call"]) else "")}
        out["side_by_side_calls"] = side
        out["D20_quantities"] = RD.Q
    out["keys"] = sorted(R.Q)
    if len(out["keys"]) != len(set(out["keys"])):
        raise ReadError("duplicate keys")
    out["quantities"] = R.Q
    out["tree"] = tree_view(R.Q)
    out["wall_s"] = time.time() - t0
    out["written_utc"] = E75.utc_now()
    out["note"] = ("Calls, bands and rules follow PLAN.md sections 8 and 9 "
                   "mechanically. D20 values are labelled '" + LABEL["D20"] + "'; conclusions about the added-later "
                   "conditions rest on F20 (PLAN.md section 9.3).")
    E75.write_new(out_path, E75.json_bytes(out))
    print(f"wrote {out_path}: {len(R.Q)} quantities; {time.time() - t0:.0f} s")


# ----------------------------------------------------------------------------------------------------------------- #
# known-answer tests (PLAN.md section 10.5) on synthetic per-seed files
# ----------------------------------------------------------------------------------------------------------------- #
def _synth_mats(k_tuned: int, n_cells=400, n_pat=16, n_mats=3):
    """Probe matrices whose sharpness is exactly k_tuned / n_cells: k tuned cells (16 spikes on one stimulus), the
    rest flat (one spike per stimulus)."""
    m = np.ones((n_cells, n_pat), dtype=np.uint16)
    for i in range(k_tuned):
        m[i] = 0
        m[i, i % n_pat] = n_pat
    return np.stack([m] * n_mats)


def _write_synth(root, set_name, spec, seeds, arms_k, adult=False, order=None, mismatch_seed=None, n8_break=None):
    d = os.path.join(root, f"exp75_raw_{set_name}", spec)
    os.makedirs(d, exist_ok=True)
    for idx, s in enumerate(seeds):
        recs, raw = [], {}
        for arm, ks in arms_k.items():
            mats = _synth_mats(int(ks[idx]))
            v = float(np.mean([M.mean_selectivity(m, E75.FEAT0) for m in mats]))
            if n8_break == (arm, s):
                v += 1e-9
            r = {"spec": spec, "arm": arm, "seed": int(s if mismatch_seed != s else s + 1),
                 "adult": {"mean_selectivity": v, "rateE": 8.0 + 0.01 * idx, "ei_ratio": 0.4, "rateI": 15.0,
                           "mean_selectivity_n_nonfinite": 0, "mean_selectivity_n_zero": 0},
                 "grid": [20.0, 500.0], "thr_traj": {"share_below_m50p5": [0.1, 0.2]}}
            raw[f"{arm}__devprobe_adult"] = mats
            if adult:
                r["adult_phases"] = []
                for eta in E75.ETAS:
                    raw[f"{arm}__{E75.eta_tag(eta)}__probe_last3"] = mats
                    r["adult_phases"].append({"eta": eta, "adult": {"sel": v, "rateE": 8.0, "ei_ratio": 0.4}})
            recs.append(r)
        b = E75.npz_bytes(raw)
        J = {"experiment": "synthetic", "set": set_name, "spec": spec, "seed": int(s), "status": "ok",
             "stamps": {"seeds": list(order or seeds), "module_sha256": {"experiments/x.py": "synthetic"}},
             "records": recs, "raw_file": f"seed{s}.npz", "raw_sha256": hashlib.sha256(b).hexdigest(),
             "info": {"X_typ": 8.43}}
        with open(os.path.join(d, f"seed{s}.npz"), "wb") as fh:
            fh.write(b)
        with open(os.path.join(d, f"seed{s}.json"), "w") as fh:
            json.dump(J, fh)


def self_test(root) -> bool:
    rng = np.random.default_rng(12345)
    seeds = list(range(101, 121))
    kt = rng.integers(150, 171, size=20)
    res = {}
    # (1) an arm equal to typ on every seed -> D = 0 and "removed"; (2) a 20% loss with small noise -> "remains";
    # (3) a case built across the margin -> "partly"; clock45 equal to typ in spec B -> zero denominator
    arms = {"typ": kt, "lag45": kt, "clock45": np.round(0.8 * kt + rng.normal(0, 1.0, 20)).astype(int),
            "dose45": np.round(kt * (1 - 0.07 + rng.normal(0, 0.06, 20))).astype(int)}
    _write_synth(root, "T20", "A", seeds, arms)
    _write_synth(root, "T20", "B", seeds, {"typ": kt, "lag45": kt, "clock45": kt, "dose45": kt})
    R = Reader()
    jA, _ = load_spec(root, "T20", "A", seeds, {})
    core = {"S": (np.array(kt, float) / 400.0, None), "rateE": (np.full(20, 8.0), None), "ei": (np.full(20, 0.4), None)}
    oA = dev_spec(R, "T20", "A", jA, seeds, core)
    res["equal_arm_removed"] = oA["R"]["point"] == 0.0 and oA["R"]["call"] == "removed"
    res["loss20_remains"] = oA["D_clock"]["call"] == "remains"
    res["across_margin_partly"] = oA["D_M"]["call"] == "partly"
    jB, _ = load_spec(root, "T20", "B", seeds, {})
    oB = dev_spec(R, "T20", "B", jB, seeds, core)
    res["zero_denominator_not_interpreted"] = oB["F_lag"]["interpretation"].startswith("not interpreted")
    # (5) a forced BCa failure gives the labelled percentile interval
    q = R.q("selftest|forced", "loss", [np.array(arms["clock45"], float), np.array(kt, float)], call=True,
            force_bca_fail=True)
    res["forced_bca_failure_labelled"] = q["governing"] == "percentile (BCa failed)" and q["lo"] == q["percentile"]["lo"]
    # (6) an arm whose seeds are in a different order stops the reading
    _write_synth(root, "T20", "C", seeds, arms, order=list(reversed(seeds)))
    try:
        load_spec(root, "T20", "C", seeds, {})
        res["seed_order_stops"] = False
    except ReadError:
        res["seed_order_stops"] = True
    _write_synth(root, "T20", "C2", seeds, arms, mismatch_seed=seeds[3])
    try:
        load_spec(root, "T20", "C2", seeds, {})
        res["record_seed_mismatch_stops"] = False
    except ReadError:
        res["record_seed_mismatch_stops"] = True
    # (7) two quantities with the same key stop the reading
    try:
        R.q("exp75|T20|A|D_clock", "loss", [np.array(kt, float), np.array(kt, float)])
        res["duplicate_key_stops"] = False
    except ReadError:
        res["duplicate_key_stops"] = True
    # N8 mismatch stops; a missing seed makes the quantity "not available" with the seed named
    _write_synth(root, "T20", "D", seeds, arms, n8_break=("clock45", seeds[5]))
    try:
        load_spec(root, "T20", "D", seeds, {})
        res["n8_mismatch_stops"] = False
    except ReadError:
        res["n8_mismatch_stops"] = True
    _write_synth(root, "T20", "E", seeds, arms)
    os.remove(os.path.join(root, "exp75_raw_T20", "E", f"seed{seeds[7]}.json"))
    jE, prE = load_spec(root, "T20", "E", seeds, {})
    oE = dev_spec(R, "T20", "E", jE, seeds, core)
    res["missing_seed_not_available"] = ("not_available" in oE["D_clock"] and str(seeds[7]) in oE["D_clock"][
        "not_available"])
    # a spec without its own typical arm (as ts.45) takes the core typ
    _write_synth(root, "T20", "F", seeds, {"clock45": arms["clock45"], "lag45": kt, "dose45": kt})
    jF, _ = load_spec(root, "T20", "F", seeds, {})
    oF = dev_spec(R, "T20", "F", jF, seeds, core, own_typ=False)
    res["core_typ_spec"] = (oF["D_clock"]["call"] == "remains" and oF["R"]["call"] == "removed" and
                            "not_available" not in R.Q["exp75|T20|F|rateE_ratio.clock45"])
    # adult family on synthetic files: removed at every gain when arms equal typ
    _write_synth(root, "T20", "adult", seeds, {"typ": kt, "clock45": kt, "dose45": kt}, adult=True)
    jAd, _ = load_spec(root, "T20", "adult", seeds, {})
    oAd = adult_family(R, "T20", jAd, seeds)
    res["adult_equal_removed_at_0"] = oAd["smallest_removing_gain"]["primary"]["D_clock"] == 0.0
    res["adult_lasting_rule_not_held_when_equal"] = not oAd["lasting_rule"]["D_M"]["held_unadjusted"]
    # the Bonferroni-adjusted interval contains the unadjusted one
    q2 = R.q("selftest|adj", "loss", [np.array(arms["clock45"], float), np.array(kt, float)], call=True, adjusted=True)
    res["bonferroni_interval_wider"] = ("failed" not in q2["bca"] and q2["bca"]["lo_adj95"] <= q2["bca"]["lo"] and
                                        q2["bca"]["hi_adj95"] >= q2["bca"]["hi"] and q2["bca"]["lo"] <= q2["bca"]["lo90"])
    # the F20 gate against exp74-style core files (records keyed by arm label; a failed file is skipped)
    cd = os.path.join(root, "exp74_raw_F20", "core")
    os.makedirs(cd, exist_ok=True)
    mine = {}
    for i, s in enumerate(seeds[:3]):
        recs = {a: {"arm": a, "seed": s, "adult": {"mean_selectivity": 0.3 + 0.01 * i + 0.001 * j}}
                for j, a in enumerate(E75.ADULT_ARMS)}
        json.dump({"spec": "core", "seed": s, "records": recs}, open(os.path.join(cd, f"seed{s}.json"), "w"))
        json.dump({"spec": "core", "seed": s, "failed": "synthetic"},
                  open(os.path.join(cd, f"seed{s}.20261203T000000Z_0.json"), "w"))
        for j, a in enumerate(E75.ADULT_ARMS):
            mine[(a, s)] = 0.3 + 0.01 * i + 0.001 * j
    g1 = exp74_core_gate(seeds[:3], mine, d=cd)
    mine[("dose45", seeds[1])] += 1e-12
    g2 = exp74_core_gate(seeds[:3], mine, d=cd)
    res["exp74_gate_equal"] = bool(g1["applied"] and g1["n_compared"] == 9 and g1["all_equal"])
    res["exp74_gate_mismatch_detected"] = bool(g2["applied"] and not g2["all_equal"])
    ok = all(res.values())
    for k, v in res.items():
        print(f"known-answer test {k}: {'PASS' if v else 'FAIL'}")
    print("known-answer tests overall:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", metavar="DIR")
    g.add_argument("--set", choices=("D20", "F20"))
    a = ap.parse_args()
    if a.self_test:
        os.makedirs(a.self_test, exist_ok=True)
        sys.exit(0 if self_test(a.self_test) else 1)
    main_read(a.set)
