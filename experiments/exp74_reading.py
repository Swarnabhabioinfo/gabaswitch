#!/usr/bin/env python3
"""Experiment 74 -- reading of the repaired Part I reruns: quantities, intervals and calls (PLAN.md sections 8 to 10).

Plan: update_2026-12-02/PLAN.md, frozen at T_f = 2026-12-02T14:28:26Z; the script refuses to run unless the SHA-256 of
PLAN.md equals line 1 of update_2026-12-02/PLAN.sha256 (and PLAN_AMENDMENTS.md, if it exists, matches its line).

Inputs: results/exp74_raw_<set>/<spec>/seed<N>.json and .npz (written by experiments/exp74_part1_reruns.py); on D20
and D40 the declared records results/exp70_declared_tests.json (and results/exp70_raw/seed<N>.npz) for the `core` arms.
Output: results/exp74_reading.json (a new, time-stamped name if that file exists; nothing is overwritten).

Automated summary rules:
  * quantities of PLAN.md 8.1; keys <exp>|<set>|<spec>|<quantity> (8.2); every key written next to its interval;
  * BCa governs at n <= 20 (scipy.stats.bootstrap, paired, vectorized, 10,000 resamples, stream
    default_rng([20261113, h(key + '|BCa')]); the 90% and the Bonferroni intervals reuse that distribution); the
    percentile interval (analysis/exp70_reading.boot, stream default_rng([20261113, h(key)])) is printed beside it; at
    n = 40 the declared percentile method governs and BCa is printed beside it (8.3);
  * calls of 9.1, shares not interpreted by 8.4, bands of 9.8, the 'holds' tests of 9.4, the account rule of 9.5 and
    the family of 9.3 (the six tests read here; the two adult-plasticity tests are read by exp75_reading.py);
  * a missing or non-finite per-seed value makes a quantity 'not available' with the arm and seed named (4.6);
  * adult sharpness is recomputed from devprobe_adult and must equal the record exactly (4.7);
  * per-seed files with different code stamps are never combined in one quantity (4.6).
Known-answer tests (10.5) run before any result file is read; the reading stops if one fails.

Usage: python3 experiments/exp74_reading.py --kat            (known-answer tests only)
       python3 experiments/exp74_reading.py --sets D20         (Phase 1; D40 is read for dose15)
       python3 experiments/exp74_reading.py --sets D20,F20     (Phase 2, both sets side by side)
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "analysis")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy import stats

import exp70_reading as R70                      # boot (percentile, declared streams), band_of, clamp_check
from gabaswitch import metrics as M
from gabaswitch.stimuli import SensoryEnvironment

UPD = os.path.join(ROOT, "update_2026-12-02")
PLAN_MD, PLAN_SHA, PLAN_AMD = (os.path.join(UPD, f) for f in ("PLAN.md", "PLAN.sha256", "PLAN_AMENDMENTS.md"))
LOCK = os.path.join(UPD, "runs", "ENV_LOCK.txt")
RESULTS = os.path.join(ROOT, "results")
DECLARED_JSON = os.path.join(RESULTS, "exp70_declared_tests.json")
BOOT_SEED, N_BOOT = 20261113, 10_000
MARGIN = 0.08
FAMILY_K = 8
SET_LABELS = {"D20": "the first 20 of the 40 declared networks, after their declared results were known",
              "F20": "20 new networks drawn after the plan was fixed",
              "D40": "the 40 declared networks"}
FEAT = SensoryEnvironment().pattern_centers
_FORCE_BCA_FAIL = False                          # known-answer test only
RAW_ROOT = RESULTS                               # where exp74_raw_<set> folders are read (a scratch folder in --code-test)
SET_LABELS["SMOKE"] = "code test (test seed, three-age grids)"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def h8(k: str) -> int:
    return int(hashlib.sha256(k.encode("utf-8")).hexdigest()[:8], 16)


def plan_gate() -> dict:
    lines = open(PLAN_SHA).read().splitlines()
    want = lines[0].split()
    if want[1:2] != ["PLAN.md"] or sha256_file(PLAN_MD) != want[0]:
        sys.exit("REFUSED: the SHA-256 of PLAN.md differs from line 1 of PLAN.sha256")
    amd = [ln for ln in lines if ln.startswith("# amendment=")]
    if os.path.exists(PLAN_AMD):
        if not amd or sha256_file(PLAN_AMD) != amd[-1].split("sha256(PLAN_AMENDMENTS.md)=")[-1].strip():
            sys.exit("REFUSED: PLAN_AMENDMENTS.md does not match the last amendment line of PLAN.sha256")
        a = sha256_file(PLAN_AMD)
    else:
        if amd:
            sys.exit("REFUSED: PLAN.sha256 names an amendment but PLAN_AMENDMENTS.md is missing")
        a = "none"
    tf = [ln.split("=", 1)[1] for ln in lines if ln.startswith("# frozen_utc=")]
    return {"plan_sha256": want[0], "plan_frozen_utc": tf[0] if tf else None, "amendments_sha256": a,
            "lock_sha256": sha256_file(LOCK)}


# ----------------------------------------------------------------------------------------------------------------- #
# statistics
# ----------------------------------------------------------------------------------------------------------------- #
class Stop(Exception):
    pass


def mean_ax(x, axis=-1):
    return np.mean(x, axis=axis)


def loss_ax(a, r, axis=-1):
    return 1.0 - np.mean(a, axis=axis) / np.mean(r, axis=axis)


def ratio_sums_ax(num, den, axis=-1):
    return np.sum(num, axis=axis) / np.sum(den, axis=axis)


def ratio_means_ax(a, b, axis=-1):
    return np.mean(a, axis=axis) / np.mean(b, axis=axis)


def red_loss_ax(a1, r1, a2, r2, axis=-1):
    """loss(a1, r1) - loss(a2, r2): the reduction of a deficit from condition 1 (reference) to condition 2."""
    return (1.0 - np.mean(a1, axis=axis) / np.mean(r1, axis=axis)) - (1.0 - np.mean(a2, axis=axis) / np.mean(r2, axis=axis))


def ret_loss_ax(a2, r2, a1, r1, axis=-1):
    """loss(a2, r2) / loss(a1, r1): the share of a deficit retained."""
    return (1.0 - np.mean(a2, axis=axis) / np.mean(r2, axis=axis)) / (1.0 - np.mean(a1, axis=axis) / np.mean(r1, axis=axis))


def gpar_ax(d, p, t, axis=-1):
    return (np.mean(d, axis=axis) - np.mean(p, axis=axis)) / np.mean(t, axis=axis)


def interaction_ax(th, wf, al, axis=-1):
    return 1.0 - np.sum(th, axis=axis) / np.sum(al, axis=axis) - np.sum(wf, axis=axis) / np.sum(al, axis=axis)


def _fin(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def bca_levels(stat_axis, cols, key, levels):
    """BCa intervals at several levels from one bootstrap distribution (PLAN.md 8.2). Returns {level: [lo, hi]} or
    raises on failure (non-finite bound or SciPy error)."""
    if _FORCE_BCA_FAIL:
        raise RuntimeError("forced BCa failure (known-answer test)")
    rng = np.random.default_rng([BOOT_SEED, h8(key + "|BCa")])
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = stats.bootstrap(tuple(cols), stat_axis, paired=True, vectorized=True, method="BCa",
                              n_resamples=N_BOOT, confidence_level=levels[0], rng=rng)
        out[levels[0]] = [float(res.confidence_interval.low), float(res.confidence_interval.high)]
        for lv in levels[1:]:
            try:
                r2 = stats.bootstrap(tuple(cols), stat_axis, paired=True, vectorized=True, method="BCa", n_resamples=0,
                                     confidence_level=lv, bootstrap_result=res,
                                     rng=np.random.default_rng([BOOT_SEED, h8(key + "|BCa")]))
                iv = [float(r2.confidence_interval.low), float(r2.confidence_interval.high)]
                out[lv] = iv if all(math.isfinite(v) for v in iv) else None
            except Exception:
                out[lv] = None
    if not all(math.isfinite(v) for v in out[levels[0]]) or out.get(levels[1]) is None:
        raise RuntimeError("non-finite BCa bound")
    return out


class Registry:
    def __init__(self):
        self.keys = {}

    def add(self, key, value):
        if key in self.keys:
            raise Stop(f"two quantities share the key {key}")
        self.keys[key] = value
        return value


def estimate(key, stat_axis, cols, n_declared=False, bonferroni=False):
    """Point, BCa and percentile intervals for one quantity. Governing interval: BCa at n <= 20, the declared
    percentile method at n = 40 (n_declared=True)."""
    cols = [np.asarray(c, float) for c in cols]
    n = cols[0].shape[0]
    if any(c.shape != (n,) for c in cols):
        raise Stop(f"{key}: columns of different lengths")
    if not all(np.all(np.isfinite(c)) for c in cols):
        return {"key": key, "status": "not available", "why": "non-finite per-seed value", "n": n}
    with np.errstate(invalid="ignore", divide="ignore"):
        point = _fin(stat_axis(*cols, axis=-1))
    pct = R70.boot(lambda *c: stat_axis(*c, axis=1), *cols, key=key)
    q = {"key": key, "status": "ok", "n": n, "point": point,
         "pct95": [pct["lo"], pct["hi"]], "pct90": [pct["lo90"], pct["hi90"]],
         "pct_stream": f"default_rng([{BOOT_SEED}, h('{key}')])", "bca_stream": f"default_rng([{BOOT_SEED}, h('{key}|BCa')])"}
    levels = [0.95, 0.90] + ([1 - 0.05 / FAMILY_K, 1 - 0.10 / FAMILY_K] if bonferroni else [])
    try:
        b = bca_levels(stat_axis, cols, key, levels)
        q["bca95"], q["bca90"] = b[0.95], b[0.90]
        if bonferroni:
            q["bca95_bonf"], q["bca90_bonf"] = b[levels[2]], b[levels[3]]
            if q["bca95_bonf"] is None or q["bca90_bonf"] is None:
                q["bonferroni_note"] = "BCa failed at an adjusted level; the adjusted call is not available"
                q["bca95_bonf"] = q["bca90_bonf"] = None
        bca_ok = True
    except Exception as e:                       # reported, never hidden
        q["bca95"] = q["bca90"] = None
        q["bca_error"] = f"{type(e).__name__}: {e}"[:200]
        bca_ok = False
    if n_declared:
        q["method"] = "declared percentile (n = 40); BCa beside"
        q["gov95"], q["gov90"] = q["pct95"], q["pct90"]
    elif bca_ok:
        q["method"] = "BCa"
        q["gov95"], q["gov90"] = q["bca95"], q["bca90"]
    else:
        q["method"] = "percentile (BCa failed)"
        q["gov95"], q["gov90"] = q["pct95"], q["pct90"]
    if point is None or any(v is None for v in q["gov95"] + q["gov90"]):
        q["status"] = "not available"
        q["why"] = "non-finite point or bound"
    return q


def call_of(D, l95, u95, l90, u90) -> tuple[str, list]:
    """PLAN.md 9.1, evaluated in the order remains, removed, partly."""
    notes = []
    remains = D >= MARGIN and l95 > 0
    removed = -MARGIN < l90 and u90 < MARGIN
    if remains and removed:
        notes.append("point outside its own interval; the order decides")
    c = "remains" if remains else "removed" if removed else "partly"
    if D < 0 and c == "partly":
        notes.append("(arm sharper than typical)")
    if D <= -MARGIN and u95 < 0:
        notes.append("(arm sharper than typical by at least 0.08)")
    return c, notes


def add_call(q):
    if q.get("status") != "ok":
        q["call"] = "not available"
        return q
    q["call"], q["call_notes"] = call_of(q["point"], *q["gov95"], *q["gov90"])
    if q.get("pct95")[0] is not None and q.get("pct90")[0] is not None:
        q["call_percentile"] = call_of(q["point"], *q["pct95"], *q["pct90"])[0]
    if q.get("bca95_bonf") and q.get("bca90_bonf"):
        q["call_bonferroni"] = call_of(q["point"], *q["bca95_bonf"], *q["bca90_bonf"])[0]
    return q


def interpretable(den_q) -> bool:
    """PLAN.md 8.4: a ratio is not interpreted if the lower 95% bound of its denominator, as a fraction of mean typical
    sharpness, is below 0.08."""
    return den_q.get("status") == "ok" and den_q["gov95"][0] >= MARGIN


def band(F, Dclock) -> str:
    """PLAN.md 9.8 (declared rule exp70_reading.band_of on the governing bounds); gated on D_clock's lower bound."""
    if F.get("status") != "ok" or Dclock is None or Dclock.get("status") != "ok":
        return "not available"
    if Dclock["gov95"][0] < MARGIN:
        return "no band (the age-locked deficit's lower bound is below 0.08)"
    return R70.band_of({"point": F["point"], "lo": F["gov95"][0]})


# ----------------------------------------------------------------------------------------------------------------- #
# loading the per-seed records
# ----------------------------------------------------------------------------------------------------------------- #
N9_FIELDS = ("arm", "seed", "adult", "traj", "w_sel_traj", "theta_at_clip_traj", "x")
N9_X = ("grid_pcw", "n_bouts", "adult_rateI", "ee_alive", "ee_initial", "thr", "probe", "prenatal", "cfg", "meta", "N8",
        "TIE")


def content_sha256(items: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(items):
        v = np.ascontiguousarray(items[k])
        h.update(k.encode()); h.update(str(v.dtype).encode()); h.update(str(v.shape).encode()); h.update(v.tobytes())
    return h.hexdigest()


def newest_valid(set_dir, spec, seed, gate):
    d = os.path.join(set_dir, spec)
    stem = f"seed{seed}"
    cands = sorted((c for c in glob.glob(os.path.join(d, stem + "*.json"))
                    if os.path.basename(c)[len(stem):len(stem) + 1] == "."), key=os.path.getmtime)
    for c in reversed(cands):
        try:
            dd = json.load(open(c))
        except Exception:
            continue
        st = dd.get("stamps", {})
        if dd.get("failed") or not dd.get("records"):
            continue
        if any(st.get(k) != gate[k] for k in ("plan_sha256", "amendments_sha256", "lock_sha256")):
            continue
        z = None
        if dd.get("arrays_content_sha256"):
            zp = os.path.join(d, dd["npz_file"])
            if not os.path.exists(zp):
                continue
            z = np.load(zp)
            if content_sha256({k: z[k] for k in z.files}) != dd["arrays_content_sha256"]:
                continue
        dd["_file"] = os.path.relpath(c, ROOT)
        return dd, z
    return None, None


def failed_files(set_dir, spec, seed) -> list:
    d = os.path.join(set_dir, spec)
    out = []
    for c in glob.glob(os.path.join(d, f"seed{seed}.*json")) + glob.glob(os.path.join(d, f"seed{seed}.json")):
        try:
            if json.load(open(c)).get("failed"):
                out.append(os.path.relpath(c, ROOT))
        except Exception:
            out.append(os.path.relpath(c, ROOT) + " (unreadable)")
    return sorted(set(out))


def arm_values(rec, arrays, label) -> dict:
    """Per-seed values of one arm; the sharpness is recomputed from devprobe_adult and must equal the record."""
    s = rec["adult"]["mean_selectivity"]
    if arrays is not None and f"{label}__devprobe_adult" in arrays.files:
        dp = np.asarray(arrays[f"{label}__devprobe_adult"], float)
        s_re = float(np.mean(np.asarray([M.mean_selectivity(R, FEAT) for R in dp], float)))
        if s is None or s_re != s:
            raise Stop(f"{label} seed {rec['seed']}: sharpness recomputed from devprobe_adult differs from the record")
    x = rec.get("x", {})
    ee = x.get("ee_alive", [None])
    return {"S": s, "rateE": rec["adult"]["rateE"], "ei": rec["adult"]["ei_ratio"], "rateI": x.get("adult_rateI"),
            "alive_share": (ee[-1] / x["ee_initial"]) if ee and ee[-1] is not None and x.get("ee_initial") else None,
            "traj": rec["traj"], "theta_at_clip_traj": rec["theta_at_clip_traj"], "thr": x.get("thr"),
            "prenatal": x.get("prenatal"), "settle": x.get("settle"), "n_zero": rec["adult"].get("mean_selectivity_n_zero")}


def load_spec(set_name, spec, seeds, gate) -> dict:
    set_dir = os.path.join(RAW_ROOT, f"exp74_raw_{set_name}")
    out = {"spec": spec, "set": set_name, "seeds": list(seeds), "arms": {}, "missing": [], "failed_files": [],
           "files": {}, "scripts_hashes": set(), "swap": {}, "n4_gate": {}, "raw": {}}
    for s in seeds:
        out["failed_files"] += failed_files(set_dir, spec, s)
        dd, z = newest_valid(set_dir, spec, s, gate)
        if dd is None:
            out["missing"].append(s)
            continue
        out["files"][str(s)] = dd["_file"]
        out["scripts_hashes"].add(hashlib.sha256(json.dumps(dd["stamps"]["scripts"], sort_keys=True).encode()).hexdigest())
        if "swap" in dd:
            out["swap"][s] = dd["swap"]
        if "n4_gate" in dd:
            out["n4_gate"][s] = dd["n4_gate"]
        for lab, rec in dd["records"].items():
            if "bistab" in rec:
                out["raw"].setdefault(lab, {})[s] = rec["bistab"]
                continue
            out["arms"].setdefault(lab, {})[s] = arm_values(rec, z, lab)
    out["scripts_hashes"] = sorted(out["scripts_hashes"])
    out["mixed_code"] = len(out["scripts_hashes"]) > 1
    return out


def load_declared_core(seeds) -> dict:
    """D20/D40 `core`: the declared records (R7), with the sharpness recomputed from results/exp70_raw."""
    d = json.load(open(DECLARED_JSON))
    rec = {(r["arm"], r["seed"]): r for r in d["records"]}
    out = {"spec": "core", "seeds": list(seeds), "arms": {}, "missing": [], "failed_files": [], "files": {},
           "scripts_hashes": ["declared records (results/exp70_declared_tests.json)"], "mixed_code": False, "swap": {},
           "n4_gate": {}, "raw": {}}
    for s in seeds:
        z = np.load(os.path.join(RESULTS, "exp70_raw", f"seed{s}.npz"))
        for a in ("typ", "clock45", "lag45", "mix45", "dose45", "splitDT45", "clock15", "lag15", "clockDM45", "lagLR45"):
            r = rec[(a, s)]
            v = {"S": r["adult"]["mean_selectivity"], "rateE": r["adult"]["rateE"], "ei": r["adult"]["ei_ratio"],
                 "rateI": None, "alive_share": None, "traj": r["traj"], "theta_at_clip_traj": r["theta_at_clip_traj"],
                 "thr": None, "prenatal": None, "settle": None, "n_zero": r["adult"].get("mean_selectivity_n_zero")}
            dp = np.asarray(z[f"{a}__devprobe_adult"], float)
            if float(np.mean([M.mean_selectivity(R, FEAT) for R in dp])) != v["S"]:
                raise Stop(f"declared {a} seed {s}: sharpness recomputed from devprobe_adult differs from the record")
            out["arms"].setdefault(a, {})[s] = v
    return out


def col(spec_data, arm, field="S"):
    """Per-seed column in the set's seed order; None (with the reason) if any value is missing or non-finite."""
    a = spec_data["arms"].get(arm)
    if a is None:
        return None, f"arm {arm} not run"
    seeds = spec_data["seeds"]
    if list(a.keys()) != [s for s in seeds if s in a]:
        raise Stop(f"{spec_data['spec']}:{arm}: seeds in a different order")
    vals = []
    for s in seeds:
        if s not in a:
            return None, f"{arm} seed {s} missing"
        v = _fin(a[s][field])
        if v is None:
            return None, f"{arm} seed {s} non-finite or missing {field}"
        vals.append(v)
    return np.asarray(vals, float), None


# ----------------------------------------------------------------------------------------------------------------- #
# the quantities of PLAN.md 8.1 for one set
# ----------------------------------------------------------------------------------------------------------------- #
SETTLED_COND = {"iso.g25.settled": "iso.g25", "split.g25.settled": "core", "unif.settled": "unif",
                "iso.u60.settled": "iso.u60"}
SWAP_REF = {"swap.g25": "iso.g25", "swap.u60": "iso.u60"}
SPLITS = ("pre_only_clock", "post_only_clock", "pre_only_dose", "post_only_dose", "post_only_lag")
CAPS = ("caps.pre60", "caps.all60", "caps.m585", "caps.m650")
CLAMPS = ("clamp.cap60", "clamp.nocap.r02", "clamp.nocap.r03")
ARCHIVED_SOURCE = {   # PLAN.md 6.1, last column
    "core": "declared arms", "caps.m585": "exp71 control2 C2_cap585_", "caps.m650": "exp71 control2 C2_cap650_",
    "caps.pre60": "exp71 round2 C1_pre_cap60_only_ (lag45 added)", "caps.all60": "exp71 round2 C1_all_cap60_only_ (lag45 added)",
    "n4.cap505": "declared N4 arms rerun to record thresholds", "iso.g25": "exp72a R1-B GRID; exp73a iso GRID",
    "iso.g25.settled": "rebuild of DA-024", "iso.u60": "exp72a R1-B GRID_UNIF; exp73a iso GRID_UNIF (pruning scaled)",
    "iso.u60.settled": "rebuild", "swap.g25": "exp73a iso swaps (repair R1)", "swap.u60": "exp73a (R1, R3)",
    "split.g25": "exp71 control2 C2_split_", "split.g25.settled": "rebuild", "unif": "exp72a R1-A (R3)",
    "unif.settled": "rebuild", "unif.unscaled": "exp72a R1-A as coded", "homeo.theta2x": "exp71 C1_theta2x_",
    "homeo.homeo2x": "exp71 C1_homeo2x_", "homeo.sub1x": "exp71 C1_sub1x_", "homeo.fast2x": "exp71 C1_fast2x_",
    "homeo.fast2x.e72a": "exp72a R1-C noSTP_fast2x (second code path)", "homeo.fast2x.e73a": "exp73a noSTP_20bout_fast2x",
    "clamp.cap60": "exp71 control1 C1_clamp_", "clamp.nocap.r02": "exp71 round2 C1_clamp_nocap_",
    "clamp.nocap.r03": "new one-factor control (R6)", "clamp.bistab": "exp71 _bistability_diag",
    "stp.eeff": "exp72a R1-C STP_ee_ff_fast2x", "stp.ee": "exp72a R1-C STP_ee_only_fast2x",
    "stp.eeie": "exp73a STP_ee_ie_fast2x", "stp.eeffie": "exp73a STP_ee_ff_ie_fast2x",
    "pcp.g25": "exp71 control3 and round2", "pcp.p60": "exp71 round2 C3_postCP_dense_ (R3)",
    "pcp.p60.stdp05": "exp71 round3 (R3)", "early24": "exp71 control3 C3_earlyS_", "dose15": "exp71 control3 dose15"}


def read_set(set_name, seeds, gate, reg: Registry, specs_present) -> dict:
    data = {}
    if set_name in ("D20", "D40"):
        data["core"] = load_declared_core(seeds)
    for sp in specs_present:
        if sp == "core" and set_name in ("D20", "D40"):
            continue
        if sp == "dose15" and set_name == "D40":
            data[sp] = load_spec("D40", "dose15", seeds, gate)
            continue
        if sp == "dose15" and set_name == "D20":
            d40 = load_spec("D40", "dose15", seeds_of("D40"), gate)
            d = dict(d40)
            d["seeds"] = list(seeds)
            d["arms"] = {a: {s: v[s] for s in seeds if s in v} for a, v in d40["arms"].items()}
            d["missing"] = [s for s in d40["missing"] if s in seeds]
            data[sp] = d
            continue
        data[sp] = load_spec(set_name, sp, seeds[:4] if sp == "clamp.bistab" else seeds, gate)
    out = {"label": SET_LABELS[set_name], "seeds": list(seeds), "specs": {}}
    P = lambda sp, q: f"exp74|{set_name}|{sp}|{q}"

    def Q(sp, qname, stat, cols_spec, called=False, ratio_den=None, bonf=False, code_specs=()):
        """cols_spec: list of (spec, arm, field) or callables; returns the registered quantity."""
        key = P(sp, qname)
        cols, why = [], None
        used = set()
        for cs in cols_spec:
            s_, a_, f_ = cs
            if s_ not in data:
                why = f"{s_} not available"
                break
            if data[s_].get("mixed_code"):
                why = f"{s_}: per-seed files with different code stamps"
                break
            c, w = col(data[s_], a_, f_)
            if c is None:
                why = w
                break
            cols.append(c)
            used.add(s_)
        hashes = {h for s_ in used for h in data[s_]["scripts_hashes"] if not h.startswith("declared")}
        if why is None and len(hashes) > 1:
            why = "inputs from per-seed files with different code stamps"
        if why is not None:
            q = {"key": key, "status": "not available", "why": why}
        else:
            q = estimate(key, stat, cols, n_declared=(set_name == "D40"), bonferroni=bonf)
        if called:
            add_call(q)
        reg.add(key, q)
        return q

    def DIFF(sp_a, arm_a, sp_b, arm_b, field="S"):
        """A per-seed difference column (b - a) is formed inside the statistic; here only the specs are named."""
        return (sp_a, arm_a, field), (sp_b, arm_b, field)

    for sp in specs_present:
        if sp not in data or (set_name == "D40" and sp != "dose15"):
            continue
        d = data[sp]
        arms = list(d["arms"].keys())
        res = {"archived_source": ARCHIVED_SOURCE.get(sp, ""), "n_planned": len(d["seeds"]),
               "missing_seeds": d["missing"], "failed_files": d["failed_files"], "files": d["files"],
               "scripts_hashes": d["scripts_hashes"], "q": {}}
        q = res["q"]
        if sp == "clamp.bistab":
            raw = d["raw"].get("clock45", {})
            if raw and not d["missing"]:
                ages = list(next(iter(raw.values())).keys())
                res["descriptive"] = {a: {"E_gaba": next(iter(raw.values()))[a]["E_gaba"],
                                          "mean_tail_min_hz": float(np.mean([raw[s][a]["tail_min"] for s in raw])),
                                          "mean_tail_max_hz": float(np.mean([raw[s][a]["tail_max"] for s in raw])),
                                          "mean_share_within_25pct": float(np.mean([raw[s][a]["share_within_25pct"]
                                                                                    for s in raw]))} for a in ages}
            out["specs"][sp] = res
            continue
        # n per arm: run, failed, NaN, zero
        res["n"] = {a: {"run": len(v), "zero_sharpness_ages": int(sum((x.get("n_zero") or 0) for x in v.values())),
                        "nonfinite": int(sum(1 for x in v.values() if _fin(x["S"]) is None))} for a, v in d["arms"].items()}
        # mean sharpness per arm
        for a in arms:
            q[f"S.{a}"] = Q(sp, f"S.{a}", mean_ax, [(sp, a, "S")])
        # the condition's reference
        if sp in SWAP_REF:
            tref = (SWAP_REF[sp], "typ")
        elif sp in SETTLED_COND:
            tref = (sp, "typ_settled")
        elif "typ" in arms:
            tref = (sp, "typ")
        else:
            tref = ("core", "typ")
        cond = SETTLED_COND.get(sp, sp)
        if sp != "core" and tref[0] != "core" and "core" in data and sp not in SWAP_REF:
            q["typ_ratio"] = Q(sp, "typ_ratio", ratio_means_ax, [tref + ("S",), ("core", "typ", "S")])
            q["typ_ratio"]["degraded_reference"] = (q["typ_ratio"].get("status") == "ok" and
                                                    q["typ_ratio"]["gov95"][1] < 0.92)
        T = tref + ("S",)
        # deficits of the delay arms (called), other-delay deficits (descriptive)
        names = {"clock45": "D_clock", "dose45": "D_M", "lag45": "R", "clock45_cap": "D_clock", "dose45_cap": "D_M",
                 "lag45_cap": "R"}
        for a, qn in names.items():
            if a in arms and sp not in SWAP_REF:
                q[qn] = Q(sp, qn, loss_ax, [(sp, a, "S"), T], called=True, bonf=sp in ("iso.g25", "caps.pre60"))
        for a, qn in (("clock20", "D_clock20"), ("clock60", "D_clock60"), ("lag20", "R_lag20"), ("lag60", "R_lag60"),
                      ("lagLR45", "R_lagLR45"), ("mix45", "R_mix45"), ("clockDM45", "T_DM")):
            if a in arms:
                q[qn] = Q(sp, qn, loss_ax, [(sp, a, "S"), T])
        if sp == "core":
            if "clock15" in arms:
                q["D15"] = Q(sp, "D15", loss_ax, [(sp, "clock15", "S"), T], called=True)
            if "lag15" in arms and "clock15" in arms:
                q["F_lag15"] = ratio_q(Q, sp, "F_lag15", (sp, "lag15"), (sp, "clock15"), T, q)
        if sp == "dose15":
            q["D_M15"] = Q(sp, "D_M15", loss_ax, [(sp, "dose15", "S"), ("core", "typ", "S")], called=True)
            q["D15"] = Q(sp, "D15", loss_ax, [("core", "clock15", "S"), ("core", "typ", "S")], called=True)
            q["chloride_share_15"] = ratio_q(Q, sp, "chloride_share_15", (sp, "dose15"), ("core", "clock15"),
                                             ("core", "typ", "S"), q)
            res["note"] = ("D15 is recomputed from the declared clock15 and typ records beside D_M15; the declared value "
                           "stays as declared")
        # F-type ratios (lag, lagLR, mix, 20, 60) with the 8.4 rule and the band
        clock_for = {"lag45": "clock45", "lagLR45": "clock45", "mix45": "clock45", "lag20": "clock20", "lag60": "clock60",
                     "clockDM45": "clock45", "dose45": "clock45", "splitDT45": "clock45"}
        fname = {"lag45": "F_lag", "lagLR45": "F_lagLR", "mix45": "F_mix", "lag20": "F_lag20", "lag60": "F_lag60",
                 "clockDM45": "F_DM", "dose45": "C", "splitDT45": "G"}
        for a, fn in fname.items():
            ck = clock_for[a]
            if a in arms and ck in arms and sp not in SWAP_REF:
                qq = ratio_q(Q, sp, fn, (sp, a), (sp, ck), T, q)
                q[fn] = qq
                if fn.startswith("F_"):
                    dk = {"clock45": q.get("D_clock"), "clock20": q.get("D_clock20"), "clock60": q.get("D_clock60")}[ck]
                    qq["band"] = band(qq, dk) if qq.get("interpreted") else "not interpreted"
        # split arms (as coded and settled)
        for a in arms:
            base = a[:-len("_settled")] if a.endswith("_settled") else a
            if base not in SPLITS or sp in SWAP_REF:
                continue
            if sp in SETTLED_COND:
                c = SETTLED_COND[sp]
                for refname, ref in (("@typ_settled", (sp, "typ_settled")), ("@typ", (c, "typ"))):
                    qq = Q(sp, f"D_split.{base}{refname}", loss_ax, [(sp, a, "S"), ref + ("S",)], called=True,
                           bonf=(sp == "iso.g25.settled" and base == "post_only_dose" and refname == "@typ_settled"))
                    q[f"D_split.{base}{refname}"] = qq
                    for share, full in (("share_clk", "clock45"), ("share_dm", "dose45")):
                        q[f"{share}.{base}{refname}"] = ratio_q(Q, sp, f"{share}.{base}{refname}", (sp, a), (c, full),
                                                               (c, "typ", "S"), q, num_ref=ref)
            else:
                c = sp if "typ" in arms else "core"
                q[f"D_split.{base}"] = Q(sp, f"D_split.{base}", loss_ax, [(sp, a, "S"), (c, "typ", "S")], called=True)
                for share, full in (("share_clk", "clock45"), ("share_dm", "dose45")):
                    if full in data[c]["arms"]:
                        q[f"{share}.{base}"] = ratio_q(Q, sp, f"{share}.{base}", (sp, a), (c, full), (c, "typ", "S"), q)
        if sp in SETTLED_COND:
            c = SETTLED_COND[sp]
            q["S_ratio.typ_settled@typ"] = Q(sp, "S_ratio.typ_settled@typ", ratio_means_ax,
                                             [(sp, "typ_settled", "S"), (c, "typ", "S")])
            coded_spec = {"iso.g25.settled": "iso.g25", "split.g25.settled": "split.g25", "unif.settled": "unif",
                          "iso.u60.settled": "iso.u60"}[sp]
            res["settle_summary"] = settle_summary(d, data.get(coded_spec), coded_spec, data.get(c), c)
        if sp == "iso.g25.settled" and "dose45_settled" in arms and "post_only_dose_settled" in arms:
            q["G_par"] = Q(sp, "G_par", gpar_ax, [(sp, "dose45_settled", "S"), (sp, "post_only_dose_settled", "S"),
                                                  (sp, "typ_settled", "S")], called=True, bonf=True)
        # caps
        if sp in CAPS + ("n4.cap505",):
            ck = "clock45_cap" if sp == "n4.cap505" else "clock45"
            dk = "dose45_cap" if sp == "n4.cap505" else "dose45"
            tcap = ("core", "typ") if sp == "n4.cap505" else (sp, "typ")
            den = Q(sp, "C_cap|den", lambda t, c, axis=-1: ratio_sums_ax(t - c, t, axis=axis),
                    [("core", "typ", "S"), ("core", "clock45", "S")])
            q["C_cap|den"] = den
            if sp != "n4.cap505":
                q["C_cap_m"] = Q(sp, "C_cap_m", lambda tc, cc, t, c, axis=-1: ratio_sums_ax(tc - cc, t - c, axis=axis),
                                 [(sp, "typ", "S"), (sp, ck, "S"), ("core", "typ", "S"), ("core", "clock45", "S")])
            q["C_cap_u"] = Q(sp, "C_cap_u", lambda t, cc, c, axis=-1: ratio_sums_ax(t - cc, t - c, axis=axis),
                             [("core", "typ", "S"), (sp, ck, "S"), ("core", "clock45", "S")])
            for kk in ("C_cap_m", "C_cap_u"):
                if kk in q:
                    q[kk]["den_key"] = den["key"]
                    q[kk]["interpreted"] = interpretable(den)
            for nm, a_cap, a_core in (("D_M", dk, "dose45"), ("D_clock", ck, "clock45")):
                q[f"red.{nm}"] = Q(sp, f"red.{nm}", red_loss_ax, [("core", a_core, "S"), ("core", "typ", "S"),
                                                                  (sp, a_cap, "S"), tcap + ("S",)],
                                   bonf=(sp == "caps.pre60"))
                q[f"ret.{nm}"] = Q(sp, f"ret.{nm}", ret_loss_ax, [(sp, a_cap, "S"), tcap + ("S",), ("core", a_core, "S"),
                                                                  ("core", "typ", "S")])
            res["label"] = ("prenatal-only cap at -60 mV (below 46 pcw)" if sp == "caps.pre60" else
                            "declared N4 arms (cap at -50.5 mV)" if sp == "n4.cap505" else "cap at all ages")
            if sp == "n4.cap505":
                res["thresholds"] = threshold_table(d)
                res["n4_gate_per_seed"] = {str(s): all(v["ok"] for k, v in g.items() if k != "_input_sha256")
                                           for s, g in d["n4_gate"].items()}
        # unstructured input: reductions against core (G25) or against unif (U60, reported beside)
        if sp in ("iso.g25", "iso.u60"):
            ref = "core" if sp == "iso.g25" else "unif"
            for nm, a in (("D_M", "dose45"), ("D_clock", "clock45")):
                q[f"red.{nm}"] = Q(sp, f"red.{nm}", red_loss_ax, [(ref, a, "S"), (ref, "typ", "S"), (sp, a, "S"),
                                                                  (sp, "typ", "S")], bonf=(sp == "iso.g25"))
            if sp == "iso.u60":
                res["note"] = "reductions against unif (same grid and pruning scale), reported beside, not in a verdict"
        # damped clamps
        if sp in CLAMPS:
            q["F_clamp"] = Q(sp, "F_clamp", lambda tc, cc, t, c, axis=-1: ratio_sums_ax(tc - cc, t - c, axis=axis),
                             [(sp, "typ", "S"), (sp, "clock45", "S"), ("core", "typ", "S"), ("core", "clock45", "S")])
            q["F_clamp|den"] = Q(sp, "F_clamp|den", lambda t, c, axis=-1: ratio_sums_ax(t - c, t, axis=axis),
                                 [("core", "typ", "S"), ("core", "clock45", "S")])
            q["F_clamp"]["den_key"] = q["F_clamp|den"]["key"]
            q["F_clamp"]["interpreted"] = interpretable(q["F_clamp|den"])
            res["clamp"] = clamp_validity(d)
            if not res["clamp"]["valid"]:
                for k, v in q.items():
                    if k.startswith(("D_", "R", "F_", "G", "C")) and isinstance(v, dict):
                        v["clamp_invalid"] = "clamp invalid: not interpreted"
                        if "call" in v:
                            v["call_if_valid"] = v.pop("call")
                            v["call"] = "clamp invalid: not interpreted"
        # swaps
        if sp in SWAP_REF:
            iso = SWAP_REF[sp]
            modes = [m for m in ("Wff", "theta", "all", "rec", "Wff_rec") if f"swap_{m}" in arms]
            for m in modes:
                q[f"rescue_typ.{m}"] = ratio_q(Q, sp, f"rescue_typ.{m}", (sp, f"swap_{m}"), None, None, q,
                                               custom=[(sp, f"swap_{m}", "S"), (sp, "swap_none", "S"), (iso, "typ", "S")],
                                               kind="rescue")
                q[f"share_donor.{m}"] = ratio_q(Q, sp, f"share_donor.{m}", (sp, f"swap_{m}"), None, None, q,
                                                custom=[(sp, f"swap_{m}", "S"), (sp, "swap_none", "S"),
                                                        (sp, "swap_all", "S"), (iso, "typ", "S")], kind="donor")
            if "swap_theta" in arms and "swap_Wff" in arms:
                q["interaction"] = Q(sp, "interaction",
                                     lambda th, wf, al, no, axis=-1: interaction_ax(th - no, wf - no, al - no, axis=axis),
                                     [(sp, "swap_theta", "S"), (sp, "swap_Wff", "S"), (sp, "swap_all", "S"),
                                      (sp, "swap_none", "S")])
            res["swap_checks"] = {str(s): {k: (v["ok"] if isinstance(v, dict) else v) for k, v in e.items()
                                           if k in ("N1", "N2", "N3_rec_identical")} for s, e in d["swap"].items()}
            res["at_checkpoint"] = swap_checkpoint_means(d)
            res["note"] = ("a diagnosis of the splice transient only; never decides the account verdict "
                           "(PLAN.md 9.5)")
        # descriptive: rate and E/I ratios against the reference, alive share, prenatal summaries
        for a in arms:
            if (sp, a) == tref:
                continue
            for fld, nm in (("rateE", "rateE_ratio"), ("ei", "ei_ratio_ratio")):
                q[f"{nm}.{a}"] = Q(sp, f"{nm}.{a}", ratio_sums_ax, [(sp, a, fld), tref + (fld,)])
        if "typ" in arms and data[sp]["arms"]["typ"] and _fin(next(iter(data[sp]["arms"]["typ"].values()))["alive_share"]) is not None:
            q["alive_share.typ"] = Q(sp, "alive_share.typ", mean_ax, [(sp, "typ", "alive_share")])
        res["prenatal"] = prenatal_summary(d)
        out["specs"][sp] = res
    # PLAN.md 9.4, 9.5 and 9.3 on this set
    out["holds"] = holds_tests(out, set_name)
    out["account"] = account_verdict(out)
    out["call_counts"] = call_counts(out)
    return out


def ratio_q(Q, sp, name, num_arm, clk_arm, typ_col, q, num_ref=None, custom=None, kind=None):
    """A ratio of differences with its denominator quantity (key '<name>|den') and the rule of PLAN.md 8.4."""
    if custom is not None and kind == "rescue":
        m, n, t = custom
        qq = Q(sp, name, lambda a, b, c, axis=-1: ratio_sums_ax(a - b, c - b, axis=axis), [m, n, t])
        den = Q(sp, name + "|den", lambda b, c, axis=-1: ratio_sums_ax(c - b, c, axis=axis), [n, t])
    elif custom is not None and kind == "donor":
        m, n, al, t = custom
        qq = Q(sp, name, lambda a, b, c, axis=-1: ratio_sums_ax(a - b, c - b, axis=axis), [m, n, al])
        den = Q(sp, name + "|den", lambda b, c, tt, axis=-1: ratio_sums_ax(c - b, tt, axis=axis), [n, al, t])
    else:
        ref = (num_ref or (typ_col[0], typ_col[1])) + ("S",)
        qq = Q(sp, name, lambda r, a, t, c, axis=-1: ratio_sums_ax(r - a, t - c, axis=axis),
               [ref, num_arm + ("S",), typ_col, clk_arm + ("S",)])
        den = Q(sp, name + "|den", lambda t, c, axis=-1: ratio_sums_ax(t - c, t, axis=axis), [typ_col, clk_arm + ("S",)])
    qq["den_key"] = den["key"]
    qq["interpreted"] = interpretable(den)
    if not qq["interpreted"]:
        qq["interpretation"] = "not interpreted (denominator's lower 95% bound below 0.08 of typical sharpness)"
    q[name + "|den"] = den
    return qq


def threshold_table(d) -> dict:
    """Spike thresholds of the excitatory cells (V_th + theta) at the end of each age, mean over seeds per arm."""
    out = {}
    for a, v in d["arms"].items():
        if not v:
            continue
        ages = next(iter(v.values()))["traj"]["pcw"]
        t = {}
        for k in ("thr_below_505", "thr_at_floor", "thr_mean", "thr_p10", "thr_p50", "thr_p90"):
            arr = np.array([v[s]["thr"][k] for s in v], float)
            t[k] = {str(ages[i]): float(np.mean(arr[:, i])) for i in range(arr.shape[1])}
        out[a] = t
    return out


def settle_summary(d, coded, cname, cond_typ=None, tname=None) -> dict:
    """PLAN.md R2 'Reported (whether the settling settled)'; the as-coded arm of the same condition beside it."""
    out = {}
    for a, v in d["arms"].items():
        st = [x["settle"] for x in v.values() if x.get("settle")]
        if not st:
            continue
        lastE = np.array([s_["rates_EI"][-1][0] for s_ in st])
        lastI = np.array([s_["rates_EI"][-1][1] for s_ in st])
        firstE = np.array([s_["rates_EI"][0][0] for s_ in st])
        ok = (np.abs(lastE - 8.0) <= 2.0) & (np.abs(lastI - 15.0) <= 3.75)
        ages = next(iter(v.values()))["traj"]["pcw"]
        i_sp = int(np.where(np.asarray(ages) >= 46.0)[0][0])
        post = np.array([x["traj"]["rateE"][i_sp:i_sp + 2] for x in v.values()], float)
        base = a[:-len("_settled")]
        src, srcname = (coded, cname) if (coded is not None and base in coded["arms"]) else (cond_typ, tname)
        cvals = None
        if src is not None and base in src["arms"]:
            cv = src["arms"][base]
            cvals = np.array([x["traj"]["rateE"][i_sp:i_sp + 2] for x in cv.values()], float)
        out[a] = {"share_last_bout_within_25pct": float(ok.mean()), "mean_first_bout_rateE": float(firstE.mean()),
                  "mean_last_bout_rateE": float(lastE.mean()), "mean_last_bout_rateI": float(lastI.mean()),
                  "N5_N6_all": bool(all(s_["N5_W_ff_unchanged"] and s_["N6_rng_unchanged"] for s_ in st)),
                  "rateE_first_two_plastic_ages_after_splice": post.mean(0).tolist(),
                  "as_coded_rateE_same_ages": (cvals.mean(0).tolist() if cvals is not None else None),
                  "as_coded_from": srcname if cvals is not None else None}
    return out


def clamp_validity(d) -> dict:
    """PLAN.md 8.1 'Validity (declaration section 5)', computed by analysis/exp70_reading.clamp_check."""
    D = {"clamp_below_pcw": 46.0, "clamp_targets_hz": [8.0, 15.0], "clamp_check_arms": ["clock45", "lag45", "dose45"]}
    T = {a: {s: {"traj": v[s]["traj"], "theta_at_clip_traj": v[s]["theta_at_clip_traj"]} for s in v}
         for a, v in d["arms"].items()}
    seeds = [s for s in d["seeds"] if all(s in T[a] for a in D["clamp_check_arms"] if a in T)]
    grid = next(iter(next(iter(T.values())).values()))["traj"]["pcw"]
    res, valid, first = R70.clamp_check(T, seeds, grid, D)
    all_arms = {}
    for a in T:
        if a in res:
            continue
        r1, _, _ = R70.clamp_check(T, seeds, grid, dict(D, clamp_check_arms=[a]))
        all_arms[a] = r1[a]
    return {"valid": bool(valid and len(seeds) == len(d["seeds"])), "per_arm": res, "other_arms": all_arms,
            "first_age_below_share": first, "n_seeds": len(seeds),
            "rule": "declaration section 5: >= 90% of prenatal seed-ages within 25% of 8 and 15 Hz in clock45, lag45, "
                    "dose45, and <= 10% of cells at a threshold bound at every clamped seed-age"}


def swap_checkpoint_means(d) -> dict:
    out = {}
    for s, e in d["swap"].items():
        for role, v in e.get("at_checkpoint", {}).items():
            for k, x in v.items():
                out.setdefault(role, {}).setdefault(k, []).append(x)
        for role, x in e.get("rateE_at_checkpoint", {}).items():
            out.setdefault(role, {}).setdefault("rateE", []).append(x)
    return {r: {k: float(np.mean(v)) for k, v in kv.items()} for r, kv in out.items()}


def prenatal_summary(d) -> dict:
    out = {}
    for a, v in d["arms"].items():
        pr = [x["prenatal"] for x in v.values() if x.get("prenatal") and x["prenatal"].get("ages")]
        if not pr:
            continue
        out[a] = {"ages": pr[0]["ages"], "mean_rateE": np.mean([p["rateE"] for p in pr], axis=0).tolist(),
                  "mean_rateI": np.mean([p["rateI"] for p in pr], axis=0).tolist(),
                  "mean_max_rateE": float(np.mean([p["max_rateE"] for p in pr])),
                  "mean_n_silent": float(np.mean([p["n_silent"] for p in pr]))}
    return out


def _call(q, bonf=False):
    if q is None or q.get("status") != "ok":
        return "not available"
    return q.get("call_bonferroni" if bonf else "call", "not available")


def _lb_pos(q, bonf=False):
    if q is None or q.get("status") != "ok":
        return None
    iv = q.get("bca95_bonf") if bonf else q.get("gov95")
    if bonf and iv is None:
        return None
    return bool(iv[0] > 0)


def holds_tests(out, set_name) -> dict:
    """PLAN.md 9.4 for the unstructured input and the prenatal-only cap; unadjusted and Bonferroni-adjusted (9.3)."""
    S = out["specs"]
    res = {}

    def one(name, ok_fn):
        r = {}
        for bonf in (False, True):
            try:
                r["bonferroni" if bonf else "unadjusted"] = ok_fn(bonf)
            except Exception as e:
                r["bonferroni" if bonf else "unadjusted"] = f"not available ({type(e).__name__})"
        u, b = r["unadjusted"], r["bonferroni"]
        r["verdict"] = ("holds" if (u is True and b is True) else
                        "held without correction for the eight tests" if (u is True and b is not True) else
                        "not held" if u is False else "not available")
        res[name] = r

    iso = S.get("iso.g25", {}).get("q", {})
    pre = S.get("caps.pre60", {}).get("q", {})

    def removed_and_reduced(dq, rq, bf):
        c, lb = _call(dq, bf), _lb_pos(rq, bf)
        if c == "not available" or lb is None:
            raise KeyError("not available")
        return c == "removed" and lb

    def not_remains_and_reduced(dq, rq, bf):
        c, lb = _call(dq, bf), _lb_pos(rq, bf)
        if c == "not available" or lb is None:
            raise KeyError("not available")
        return c != "remains" and lb

    def remains(dq, bf):
        c = _call(dq, bf)
        if c == "not available":
            raise KeyError("not available")
        return c == "remains"

    one("unstructured_input.matched", lambda bf: removed_and_reduced(iso.get("D_M"), iso.get("red.D_M"), bf))
    one("unstructured_input.age_locked", lambda bf: removed_and_reduced(iso.get("D_clock"), iso.get("red.D_clock"), bf))
    one("prenatal_only_cap.matched", lambda bf: not_remains_and_reduced(pre.get("D_M"), pre.get("red.D_M"), bf))
    one("prenatal_only_cap.age_locked", lambda bf: remains(pre.get("D_clock"), bf))
    res["_rule"] = ("PLAN.md 9.4; the F20 verdict carries the conclusion (9.3); on D20 the result is labelled "
                    "'the first 20 of the 40 declared networks, after their declared results were known'")
    res["_set"] = set_name
    return res


def account_verdict(out) -> dict:
    """PLAN.md 9.5, from the settled post-only deficit (iso.g25.settled, against typ_settled) and G_par."""
    q = out["specs"].get("iso.g25.settled", {}).get("q", {})
    a, g = q.get("D_split.post_only_dose@typ_settled"), q.get("G_par")
    r = {}
    for bonf in (False, True):
        ca, cg = _call(a, bonf), _call(g, bonf)
        if "not available" in (ca, cg):
            v = "not available"
        elif ca == "removed" or cg == "removed":
            v = "not supported"
        elif ca == "remains" and cg == "remains":
            v = "paradox persists; mechanism not tested"
        else:
            v = "unresolved"
        r["bonferroni" if bonf else "unadjusted"] = {"settled_post_only_deficit": ca, "G_par": cg, "verdict": v}
    r["_rule"] = "PLAN.md 9.5; 'supported' is not an outcome of this rule; the swaps never decide it"
    return r


def call_counts(out) -> dict:
    n, diff, by = 0, 0, {}
    for sp, r in out["specs"].items():
        for k, q in r.get("q", {}).items():
            if isinstance(q, dict) and "call" in q and q["call"] not in ("not available",):
                n += 1
                by[q["call"]] = by.get(q["call"], 0) + 1
                if q.get("call_percentile") and q["call_percentile"] != q["call"]:
                    diff += 1
    return {"n_calls": n, "by_call": by, "n_differ_under_percentile": diff}


def seeds_of(set_name) -> list:
    decl = [int(s) for s in json.load(open(DECLARED_JSON))["seeds"]]
    if set_name == "D20":
        return decl[:20]
    if set_name == "D40":
        return decl
    if set_name == "SMOKE":
        return [2 ** 32 - 1]
    import exp74_fresh_seeds as FS
    ok, mine, P = FS.check_record(os.path.join(RESULTS, "exp75_fresh_seeds.json"))
    if not ok:
        raise Stop("the F20 seeds in results/exp75_fresh_seeds.json do not equal the seeds derived from its beacon value")
    return mine


SPECS = ["core", "iso.g25", "iso.g25.settled", "caps.pre60", "caps.all60", "caps.m585", "caps.m650", "n4.cap505",
         "split.g25", "split.g25.settled", "swap.g25", "dose15", "pcp.g25", "early24", "homeo.theta2x", "homeo.homeo2x",
         "homeo.sub1x", "homeo.fast2x", "homeo.fast2x.e72a", "homeo.fast2x.e73a", "clamp.cap60", "clamp.nocap.r02",
         "clamp.nocap.r03", "clamp.bistab", "stp.eeff", "stp.ee", "stp.eeie", "stp.eeffie", "iso.u60", "iso.u60.settled",
         "swap.u60", "unif", "unif.settled", "unif.unscaled", "pcp.p60", "pcp.p60.stdp05"]


def specs_present(set_name) -> list:
    root = os.path.join(RAW_ROOT, f"exp74_raw_{set_name}")
    out = []
    for sp in SPECS:
        if sp == "core":
            if set_name in ("D20", "D40") or os.path.isdir(os.path.join(root, sp)):
                out.append(sp)
        elif sp == "dose15" and set_name in ("D20", "D40"):
            if os.path.isdir(os.path.join(RESULTS, "exp74_raw_D40", sp)):
                out.append(sp)
        elif set_name == "D40":
            continue
        elif os.path.isdir(os.path.join(root, sp)):
            out.append(sp)
    return out


# ----------------------------------------------------------------------------------------------------------------- #
# known-answer tests (PLAN.md 10.5), on synthetic per-seed data; no result file is read
# ----------------------------------------------------------------------------------------------------------------- #
def kat() -> dict:
    global _FORCE_BCA_FAIL
    rng = np.random.default_rng(12345)
    typ = 0.5 + 0.01 * rng.standard_normal(20)
    out = {}
    q = add_call(estimate("kat|equal", loss_ax, [typ.copy(), typ]))
    out["equal_arm_D0_removed"] = bool(q["point"] == 0.0 and q["call"] == "removed")
    arm = 0.8 * typ + 0.002 * rng.standard_normal(20)
    q = add_call(estimate("kat|loss20", loss_ax, [arm, typ]))
    out["loss20_remains"] = bool(q["call"] == "remains" and abs(q["point"] - 0.2) < 0.01)
    d = 0.06 + 0.10 * np.where(np.arange(20) % 2 == 0, 1.0, -1.0)
    arm2 = typ * (1.0 - d)
    q = add_call(estimate("kat|margin", loss_ax, [arm2, typ]))
    out["across_margin_partly"] = bool(q["call"] == "partly")
    den_q = estimate("kat|den", lambda t, c, axis=-1: ratio_sums_ax(t - c, t, axis=axis), [typ, typ.copy()])
    out["zero_denominator_not_interpreted"] = bool(not interpretable(den_q))
    _FORCE_BCA_FAIL = True
    try:
        q = add_call(estimate("kat|forced", loss_ax, [arm, typ]))
    finally:
        _FORCE_BCA_FAIL = False
    out["forced_bca_failure_labelled_percentile"] = bool(q["method"] == "percentile (BCa failed)" and
                                                         q["gov95"] == q["pct95"] and q["call"] == "remains")
    seeds = list(range(100, 120))
    sd = {"spec": "kat", "seeds": seeds, "arms": {"typ": {s: {"S": float(v)} for s, v in zip(seeds, typ)},
                                                  "clock45": {s: {"S": float(v)} for s, v in
                                                              zip(list(reversed(seeds)), arm[::-1])}}}
    try:
        col(sd, "clock45")
        out["seed_order_stops"] = False
    except Stop:
        out["seed_order_stops"] = True
    reg = Registry()
    reg.add("k", 1)
    try:
        reg.add("k", 2)
        out["duplicate_key_stops"] = False
    except Stop:
        out["duplicate_key_stops"] = True
    # the Fisher table of PLAN.md 10.5 is read by experiments/exp75_tables.py (summary tables), not by this script
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kat", action="store_true", help="known-answer tests only")
    ap.add_argument("--sets", default="D20", help="D20 or D20,F20")
    ap.add_argument("--code-test", metavar="DIR", help="read the smoke outputs in DIR (scratch); print section names only")
    a = ap.parse_args()
    k = kat()
    ok = all(k.values())
    for name, v in k.items():
        print(f"known-answer test {name}: {'PASS' if v else 'FAIL'}")
    print(f"known-answer tests: {'PASS' if ok else 'FAIL'}; script SHA-256 {sha256_file(os.path.abspath(__file__))}")
    if not ok:
        sys.exit("STOPPED: a known-answer test failed; no result file was read")
    if a.kat:
        return
    if a.code_test:
        global RAW_ROOT
        RAW_ROOT = os.path.abspath(a.code_test)
        gate = {"plan_sha256": "code-test", "amendments_sha256": "code-test", "lock_sha256": "code-test"}
        reg = Registry()
        try:
            res = read_set("SMOKE", [2 ** 32 - 1], gate, reg, specs_present("SMOKE"))
        except Stop as e:
            sys.exit(f"STOPPED: {e}")
        n_ok = sum(1 for k, q in reg.keys.items() if isinstance(q, dict) and q.get("status") == "ok")
        print(f"code test: {len(res['specs'])} specs read; {len(reg.keys)} keys ({n_ok} with a value); sections: "
              f"{sorted(res.keys())}; holds tests: {sorted(k for k in res['holds'] if not k.startswith('_'))}; "
              f"account: {'present' if res.get('account') else 'missing'}. No values printed.")
        with open(os.path.join(RAW_ROOT, "exp74_reading_codetest.json"), "w") as fh:
            json.dump(_san({"sets": {"SMOKE": res}, "keys": sorted(reg.keys)}), fh, allow_nan=False)
        return
    gate = plan_gate()
    t0 = time.time()
    reg = Registry()
    sets = [s.strip() for s in a.sets.split(",") if s.strip()]
    if "D20" in sets and "D40" not in sets:
        sets.append("D40")                       # dose15 on the 40 declared networks (PLAN.md 6.1, 8.3)
    out = {"experiment": "exp74_reading", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "stamps": dict(gate, reading_script_sha256=sha256_file(os.path.abspath(__file__)),
                          reading_script="experiments/exp74_reading.py"),
           "known_answer_tests": k, "sets": {},
           "rules": {"call": "PLAN.md 9.1 (remains: D >= 0.08 and lower 95% > 0; removed: 90% interval inside +-0.08; "
                             "partly otherwise)", "intervals": "PLAN.md 8.3", "not_interpreted": "PLAN.md 8.4",
                     "bands": "PLAN.md 9.8", "holds": "PLAN.md 9.4", "account": "PLAN.md 9.5",
                     "family": "PLAN.md 9.3 (k = 8; this script reads six of the eight tests)",
                     "red": "red.<deficit> = deficit under the reference condition minus deficit under this condition "
                            "(PLAN.md 9.4; positive when this condition reduces the deficit)",
                     "ret": "ret.<deficit> = deficit under this condition divided by the deficit under the reference"}}
    try:
        for s in sets:
            seeds = seeds_of(s)
            out["sets"][s] = read_set(s, seeds, gate, reg, specs_present(s))
        out["keys"] = sorted(reg.keys)
    except Stop as e:
        sys.exit(f"STOPPED: {e}")
    out["wall_s"] = time.time() - t0
    name = "exp74_reading.json" if sets == ["D20", "D40"] else f"exp74_reading_{'_'.join(sets)}.json"
    path = os.path.join(RESULTS, name)
    data = json.dumps(_san(out), allow_nan=False, indent=1).encode()
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
    target = path
    i = 0
    while True:
        try:
            os.link(tmp, target)
            break
        except FileExistsError:
            target = f"{path[:-5]}.{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{i}.json"
            i += 1
    os.unlink(tmp)
    print(f"wrote {os.path.relpath(target, ROOT)} ({len(reg.keys)} keys) in {out['wall_s']:.0f} s")


def _san(o):
    if isinstance(o, dict):
        return {str(k): _san(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_san(v) for v in o]
    if isinstance(o, np.ndarray):
        return _san(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return _fin(o)
    return o


if __name__ == "__main__":
    main()
