#!/usr/bin/env python3
"""Experiment 75 tables: summary tables for follow-up analyses.

It follows the frozen plan update_2026-12-02/PLAN.md (SHA-256 98478445a971059e10138fe8fdae9f48f6b00d47e9ba290c37921afdba5f7ce9,
frozen at 2026-12-02T14:28:26Z). Where this file and PLAN.md differ, PLAN.md governs and the difference is reported.
No network is simulated. Every value is copied from a results file (with its source key) or computed from stored
per-seed values with the statistics of experiments/exp74_reading.py, imported unchanged.

Parts (PLAN.md section 10)
  one_table  10.1  every Part I specification run from the declaration onward (exp70 to exp75): declared rows first,
                   then the rows added later, with the sets D40, D20 and F20 side by side; the key quantity of each
                   family; checks; archived values with their flaw; the counts of calls; the four summary lists.
  fisher     10.2  the declared secondary read-out (linear Fisher information): losses 1 - sum(arm)/sum(typ) with the
                   declared percentile interval (n = 40) and BCa beside it, mean levels, seeds below typical, nulls.
  battery    10.3  the decoding stress battery in full, from stored per-seed values: delta with its BCa interval, a
                   two-sided paired t test, P raw, Holm-adjusted and Bonferroni-adjusted over the family m; counts.
  archived   10.4  BCa and t intervals of archived 10-seed quantities that the paper re-reports (exp45, exp50, exp53).
  derived          values the text needs that no reading wrote: the share of spike thresholds below the declared
                   N4 cap (BCa, from the per-seed files of n4.cap505), the removed share of E->E synapses, copies of
                   the 'holds' tests, the account verdict and the adult-dose rules with their sources.
  p_values   10.4  the index of every P value in the updated texts and the test that gives it.

Modes (run with single-threaded BLAS/OpenMP thread caps)
  --kat                  known-answer tests only (PLAN.md 10.5); prints PASS/FAIL.
  --sets D20             Phase 1: reads results/exp74_reading.json and results/exp75_reading.json; writes
                         results/exp75_tables.json. F20 cells say "[PENDING: fresh seeds]".
  --sets D20,F20         Phase 2: also reads results/exp74_reading_D20_F20_D40.json (or --exp74-f20 PATH) and
                         results/exp75_reading_F20.json (or --exp75-f20 PATH); writes results/exp75_tables_D20_F20.json.
  --markdown FILE        writes update_2026-12-02/tables/<basename of FILE>.md, the paper's tables with provenance tags
                         under --prefix (default exp75t). Never overwrites.
Every output is a new file. If the name exists, a time-stamped name is used beside it.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "analysis")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy import stats

import exp74_reading as R74          # frozen statistics of the update round: estimate, add_call, interpretable, Registry
import exp70_reading as R70          # declared bootstrap and band rule

UPD = os.path.join(ROOT, "update_2026-12-02")
RES = os.path.join(ROOT, "results")
TABLES_DIR = os.path.join(UPD, "tables")
LOCK = os.path.join(UPD, "runs", "ENV_LOCK.txt")
DECISION_MD = os.path.join(ROOT, "decision_2026-12-02", "DECISION.md")
INTERPRETER = sys.executable
LOCK_KEYS = ("numpy", "scipy", "numba", "llvmlite", "scikit-learn", "pandas")
ROLE = "exp75_tables"
MARGIN = R74.MARGIN
PENDING_F20 = "[PENDING: fresh seeds]"
LABEL = {"D20": R74.SET_LABELS["D20"], "F20": R74.SET_LABELS["F20"], "D40": R74.SET_LABELS["D40"]}

FILES = {   # prefix -> results file (the prefixes of provenance_map.json)
    "exp70": "exp70_declared_tests.json", "exp70read": "exp70_reading.json", "exp70s": "exp70s_secondary_reading.json",
    "exp70x": "exp70x_additions.json", "exp71": "exp71_revision_controls.json",
    "exp72a": "exp72a_biophysics_controls.json", "exp72b": "exp72b_control_decoding.json",
    "exp72c": "exp72c_adult_stdp_and_ceilings.json", "exp73a": "exp73a_biophysics_controls_r2.json",
    "exp45": "exp45_multiseed_bank.json", "exp50": "exp50_observability.json", "exp53": "exp53_information_ladder.json",
    "exp74v": "exp74_part1_reruns_D20.json", "exp74r": "exp74_reading.json", "exp75r": "exp75_reading.json",
    "exp75fits": "exp75_transcript_fits.json", "exp75chk": "exp75_checks_D20.json"}
_CACHE: dict = {}
INPUTS: dict = {}


# ----------------------------------------------------------------------------------------------------------------- #
# files, stamps and gates
# ----------------------------------------------------------------------------------------------------------------- #
def sha256_file(path) -> str:
    return R74.sha256_file(path)


def load(prefix_or_path: str):
    path = prefix_or_path if os.path.isabs(prefix_or_path) else os.path.join(RES, FILES[prefix_or_path])
    if path not in _CACHE:
        with open(path) as fh:
            _CACHE[path] = json.load(fh)
        INPUTS[os.path.relpath(path, ROOT)] = sha256_file(path)
    return _CACHE[path]


def resolve(obj, path: str):
    """Dotted path with longest-match keys (spec names contain dots) and integer list indices."""
    parts = path.split(".") if path else []
    i = 0
    while i < len(parts):
        if isinstance(obj, list):
            obj = obj[int(parts[i])]
            i += 1
            continue
        if not isinstance(obj, dict):
            raise KeyError(path)
        for j in range(len(parts), i, -1):
            k = ".".join(parts[i:j])
            if k in obj:
                obj = obj[k]
                i = j
                break
        else:
            raise KeyError(f"{path} (at {'.'.join(parts[i:])})")
    return obj


def ptr(pointer: str):
    """'prefix:path' -> value."""
    pre, path = pointer.split(":", 1)
    return resolve(load(pre), path)


def ptr_or_none(pointer: str):
    try:
        return ptr(pointer)
    except (KeyError, IndexError, ValueError):
        return None


def write_new(path: str, data: bytes) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(data)
    target, i = path, 0
    while True:
        try:
            os.link(tmp, target)
            break
        except FileExistsError:
            stem, ext = os.path.splitext(path)
            target = f"{stem}.{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{i}{ext}"
            i += 1
    os.unlink(tmp)
    return target


def env_gate() -> dict:
    """PLAN.md 4.2: the locked interpreter and library versions; single-threaded libraries."""
    if os.path.realpath(sys.executable) != os.path.realpath(INTERPRETER):
        sys.exit(f"REFUSED: interpreter {sys.executable} is not {INTERPRETER}")
    lock = {}
    for ln in open(LOCK).read().splitlines():
        if ln.startswith("pip_freeze:"):
            break
        if "=" in ln and not ln.startswith("#"):
            k, v = ln.split("=", 1)
            lock[k.strip()] = v.strip()
    from importlib import metadata
    now = {k: metadata.version(k) for k in LOCK_KEYS}
    bad = [k for k in LOCK_KEYS if lock.get(k) != now[k]]
    if bad:
        sys.exit(f"REFUSED: versions differ from ENV_LOCK.txt: {bad}")
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        if os.environ.get(v) != "1":
            sys.exit(f"REFUSED: {v} must be 1")
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        sys.exit("REFUSED: PYTHONDONTWRITEBYTECODE must be 1")
    return {"versions": dict(now, python=sys.version.split()[0]), "interpreter": sys.executable}


def git_stamps() -> dict:
    def g(*a):
        return subprocess.run(["git", "--no-optional-locks", *a], cwd=ROOT, capture_output=True).stdout
    return {"git_head": g("rev-parse", "HEAD").decode().strip(),
            "git_diff_head_sha256": hashlib.sha256(g("diff", "HEAD")).hexdigest(),
            "git_status_porcelain_sha256": hashlib.sha256(g("status", "--porcelain=v1",
                                                            "--untracked-files=all")).hexdigest()}


def declared_seeds() -> list:
    s = [int(x) for x in load("exp70")["seeds"]]
    if len(s) != 40 or len(set(s)) != 40:
        raise R74.Stop("the declared seed list is not 40 distinct seeds")
    return s


def fresh_seeds() -> list:
    rec = load(os.path.join(RES, "exp75_fresh_seeds.json"))
    if not rec.get("checks_passed"):
        raise R74.Stop("the fresh-seed record does not show its checks passed")
    s = [int(x) for x in rec["seeds"]]
    if len(s) != 20 or len(set(s)) != 20 or set(s) & set(declared_seeds()) or set(s) & set(range(1, 11)):
        raise R74.Stop("the fresh seeds break the rule of PLAN.md 3.3")
    return s


def check_order(got, want, what):
    """A per-seed list must be in the declared order; any other order stops the reading (PLAN.md 10.5)."""
    if [int(x) for x in got] != [int(x) for x in want]:
        raise R74.Stop(f"{what}: seeds not in the declared order")


def safe(s: str) -> str:
    return s.replace("@", "_at_").replace("|", "_").replace(".", "_").replace("-", "m").replace(" ", "_")


# ----------------------------------------------------------------------------------------------------------------- #
# flattening the readings (one shape for every cell of the one table)
# ----------------------------------------------------------------------------------------------------------------- #
def flat74(q, src: str) -> dict:
    o = {"source": src}
    if not isinstance(q, dict):
        o["status"] = "not run"
        return o
    o.update(key=q.get("key"), status=q.get("status"), n=q.get("n"))
    if q.get("status") == "ok":
        g95, g90 = q.get("gov95") or [None, None], q.get("gov90") or [None, None]
        p95, b95 = q.get("pct95") or [None, None], q.get("bca95") or [None, None]
        o.update(point=q.get("point"), lo=g95[0], hi=g95[1], lo90=g90[0], hi90=g90[1], method=q.get("method"),
                 pct_lo=p95[0], pct_hi=p95[1], bca_lo=b95[0], bca_hi=b95[1])
        if q.get("bca95_bonf"):
            o["lo_bonf"], o["hi_bonf"] = q["bca95_bonf"]
        if q.get("bca90_bonf"):
            o["lo90_bonf"], o["hi90_bonf"] = q["bca90_bonf"]
    for f in ("call", "call_percentile", "call_bonferroni", "band", "interpreted", "interpretation", "clamp_invalid",
              "call_if_valid", "degraded_reference", "bonferroni_note", "why"):
        if f in q:
            o[f] = q[f]
    if q.get("call_notes"):
        o["notes"] = "; ".join(q["call_notes"])
    return o


def flat75(q, src: str) -> dict:
    o = {"source": src}
    if not isinstance(q, dict):
        o["status"] = "not run"
        return o
    o.update(key=q.get("key"), n=q.get("n_seeds"))
    if q.get("not_available") is not None or q.get("point") is None:
        o.update(status="not available", why=q.get("not_available"))
        return o
    p, b = q.get("percentile") or {}, q.get("bca") or {}
    o.update(status="ok", point=q["point"], lo=q.get("lo"), hi=q.get("hi"), lo90=q.get("lo90"), hi90=q.get("hi90"),
             method=q.get("governing"), pct_lo=p.get("lo"), pct_hi=p.get("hi"), bca_lo=b.get("lo"), bca_hi=b.get("hi"))
    if "lo_adj95" in b:
        o.update(lo_bonf=b.get("lo_adj95"), hi_bonf=b.get("hi_adj95"), lo90_bonf=b.get("lo_adj90"),
                 hi90_bonf=b.get("hi_adj90"))
    for f in ("call", "call_percentile", "call_bonferroni", "band", "band_percentile", "interpretation",
              "denominator_lower_bound", "degraded_reference", "flag"):
        if f in q:
            o[f] = q[f]
    if q.get("note"):
        o["notes"] = q["note"]
    return o


def flat_decl(pointer: str) -> dict:
    v = ptr_or_none(pointer)
    o = {"source": pointer}
    if not isinstance(v, dict) or v.get("point") is None:
        o["status"] = "not available"
        return o
    o.update(status="ok", point=v["point"], lo=v.get("lo"), hi=v.get("hi"), lo90=v.get("lo90"), hi90=v.get("hi90"),
             n=v.get("n_seeds"), method="declared percentile (n = 40)")
    return o


# ----------------------------------------------------------------------------------------------------------------- #
# known-answer tests (PLAN.md 10.5)
# ----------------------------------------------------------------------------------------------------------------- #
FISHER_EXPECTED = {   # DECISION.md lines 133 and 399 (decision of 2 December 2026, section 12)
    "clock45_25": "0.169 [0.151, 0.187]", "clock45_50": "0.125 [0.103, 0.147]",
    "dose45_25": "0.137 [0.117, 0.156]", "dose45_50": "0.108 [0.088, 0.128]",
    "mix45_25": "0.079 [0.063, 0.095]", "mix45_50": "0.052 [0.032, 0.072]"}
FISHER_BELOW_EXPECTED = {"clock45_25": (40, "40 of 40 seeds at 25 cells"), "clock45_50": (38, "38 of 40 at 50 cells")}


def holm(p: list) -> list:
    """Holm step-down adjusted P values (monotone, capped at 1)."""
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    adj, run = [0.0] * m, 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


def kat() -> dict:
    rng = np.random.default_rng(12345)
    typ = 0.5 + 0.01 * rng.standard_normal(20)
    out = {}
    q = R74.add_call(R74.estimate("kat|equal", R74.loss_ax, [typ.copy(), typ]))
    out["equal_arm_D0_removed"] = bool(q["point"] == 0.0 and q["call"] == "removed")
    arm = 0.8 * typ + 0.002 * rng.standard_normal(20)
    q = R74.add_call(R74.estimate("kat|loss20", R74.loss_ax, [arm, typ]))
    out["loss20_remains"] = bool(q["call"] == "remains" and abs(q["point"] - 0.2) < 0.01)
    d = 0.06 + 0.10 * np.where(np.arange(20) % 2 == 0, 1.0, -1.0)
    q = R74.add_call(R74.estimate("kat|margin", R74.loss_ax, [typ * (1.0 - d), typ]))
    out["across_margin_partly"] = bool(q["call"] == "partly")
    den = R74.estimate("kat|den", lambda t, c, axis=-1: R74.ratio_sums_ax(t - c, t, axis=axis), [typ, typ.copy()])
    out["zero_denominator_not_interpreted"] = bool(not R74.interpretable(den))
    R74._FORCE_BCA_FAIL = True
    try:
        q = R74.add_call(R74.estimate("kat|forced", R74.loss_ax, [arm, typ]))
    finally:
        R74._FORCE_BCA_FAIL = False
    out["forced_bca_failure_labelled_percentile"] = bool(q["method"] == "percentile (BCa failed)"
                                                         and q["gov95"] == q["pct95"] and q["call"] == "remains")
    seeds = list(range(100, 120))
    try:
        check_order(list(reversed(seeds)), seeds, "kat")
        out["seed_order_stops"] = False
    except R74.Stop:
        out["seed_order_stops"] = True
    reg = R74.Registry()
    reg.add("k", 1)
    try:
        reg.add("k", 2)
        out["duplicate_key_stops"] = False
    except R74.Stop:
        out["duplicate_key_stops"] = True
    hp = holm([0.01, 0.04, 0.03])
    out["holm_known_example"] = bool(np.allclose(hp, [0.03, 0.06, 0.06]))
    dl = battery_delta([typ, typ.copy()], 1 / 16)
    out["battery_equal_arm_delta0"] = bool(dl == 0.0)
    out.update(fisher_kat())
    return out


def fisher_kat() -> dict:
    """The Fisher table must reproduce the decision's values from the stored per-seed data (PLAN.md 10.2, 10.5)."""
    txt = open(DECISION_MD).read()
    f = fisher_table(reg=None)
    res = {}
    for name, want in FISHER_EXPECTED.items():
        q = f["loss"][name]
        got = f"{q['point']:.3f} [{q['lo']:.3f}, {q['hi']:.3f}]"
        res[f"fisher_{name}_reproduces"] = bool(got == want and want in txt)
    for name, (n, phrase) in FISHER_BELOW_EXPECTED.items():
        res[f"fisher_{name}_below_typ_{n}"] = bool(f["loss"][name]["n_below_typ"] == n and phrase in txt)
    return res


# ----------------------------------------------------------------------------------------------------------------- #
# 10.2 the declared Fisher read-out
# ----------------------------------------------------------------------------------------------------------------- #
FISHER_ARMS = ("typ", "clock45", "lag45", "mix45", "dose45", "typ_rd1", "typ_rd2")
FISHER_N = ("25", "50", "100")


def fisher_table(reg) -> dict:
    src = load("exp70read")["test3"]["secondary_fisher_deg2"]
    out = {"label": "declared secondary read-out (no decision rule)",
           "source": "exp70read:test3.secondary_fisher_deg2 (40 per-seed values per arm and group size, deg^-2, "
                     "in the declared seed order)",
           "rule": "loss = 1 - sum_s F(arm) / sum_s F(typ); declared 95% paired percentile bootstrap, 10,000 "
                   "resamples, stream default_rng([20261113, h(name)]); BCa beside it (PLAN.md 10.2)",
           "note": "each arm's 25-, 50- and 100-cell groups are drawn from its own active cells (fisher_bc in "
                   "analysis/exp70_reading.py), so the groups differ between arms, as for the 16-cell decoding pools "
                   "(DA-031)",
           "loss": {}, "mean": {}, "n_null": {}}
    for n in FISHER_N:
        for a in FISHER_ARMS:
            v = src[a][n]
            out["n_null"][f"{a}_{n}"] = int(sum(1 for x in v if x is None))
    out["n_null_total"] = int(sum(out["n_null"].values()))
    for n in FISHER_N:
        t = src["typ"][n]
        for a in FISHER_ARMS:
            v = src[a][n]
            if any(x is None for x in v) or any(x is None for x in t):
                out["mean"][f"{a}_{n}"] = {"status": "not available", "why": "null per-seed value"}
                continue
            key_m = f"fisher_mean_{a}_{n}"
            qm = R74.estimate(key_m, R74.mean_ax, [np.asarray(v, float)], n_declared=True)
            out["mean"][f"{a}_{n}"] = flat74(qm, "exp70read:test3.secondary_fisher_deg2")
            if reg is not None:
                reg.add(key_m, 1)
            if a == "typ":
                continue
            key = f"fisher_loss_{a}_{n}"
            q = R74.estimate(key, R74.loss_ax, [np.asarray(v, float), np.asarray(t, float)], n_declared=True)
            fq = flat74(q, "exp70read:test3.secondary_fisher_deg2")
            fq["n_below_typ"] = int(sum(1 for x, y in zip(v, t) if x < y))
            fq["n_seeds"] = len(v)
            out["loss"][f"{a}_{n}"] = fq
            if reg is not None:
                reg.add(key, 1)
    return out


# ----------------------------------------------------------------------------------------------------------------- #
# 10.3 the decoding stress battery
# ----------------------------------------------------------------------------------------------------------------- #
BATTERY_ARMS = ("clock45", "lag45", "dose45")
DA031 = ("the 16-cell pools used different random cells in the typical and delayed arms (DA-031); this cannot be "
         "repaired without a rerun")


def battery_delta(cols, chance):
    t, a = (np.asarray(c, float) for c in cols)
    if chance is None:
        return float(np.sum(t - a) / np.sum(t))
    return float(np.sum(t - a) / np.sum(t - chance))


def _metric_list_exp71(block):
    m = ["acc_50ms_55hz"] + [f"subsample_50ms_55hz_n{k}" for k in (16, 32, 64, 128)]
    if block == "std":
        m += ["acc_50ms_110hz", "acc_100ms_55hz", "acc_200ms_20hz", "acc_contrast_55to25", "acc_2way_adjacent_55hz"]
    else:
        m += ["acc_50ms_110hz"]
        m = [x for x in m if not x.startswith("subsample")]
    return m


def _value(rec_arm: dict, metric: str):
    if metric.startswith("subsample_50ms_55hz_n"):
        return rec_arm["subsample_50ms_55hz"][metric.rsplit("_n", 1)[1]]
    if metric.startswith("fisher_50ms_55hz_n"):
        return rec_arm["fisher_50ms_55hz"][metric.rsplit("_n", 1)[1]]
    return rec_arm[metric]


def _kind(metric: str):
    if metric.startswith("dprime"):
        return "dprime", None
    if metric.startswith("fisher"):
        return "fisher", None
    if "2way" in metric:
        return "accuracy", 0.5
    return "accuracy", 1 / 16


def battery(reg) -> dict:
    seeds20 = declared_seeds()[:20]
    e71 = load("exp71")["control5"]
    check_order(e71["seeds"], seeds20, "exp71 control5.seeds")
    check_order([r["seed"] for r in e71["per_seed"]], seeds20, "exp71 control5.per_seed")
    e72 = load("exp72b")
    check_order(e72["seeds"], seeds20, "exp72b seeds")
    fam, excluded = [], []
    # exp71: std (three arms), Nin64 (three arms), smallE (clock45 only)
    for block in ("std", "Nin64", "smallE"):
        metrics = _metric_list_exp71(block) if block != "smallE" else ["acc_50ms_55hz", "acc_50ms_110hz"]
        arms = BATTERY_ARMS if block != "smallE" else ("clock45",)
        if block == "std":
            dup = all(r["std"][a]["subsample_50ms_55hz"]["400"] == r["std"][a]["acc_50ms_55hz"]
                      for r in e71["per_seed"] for a in ("typ",) + BATTERY_ARMS)
            excluded.append({"file": "exp71", "condition": "std", "metric": "subsample_50ms_55hz_n400",
                             "duplicate_of": "acc_50ms_55hz", "identical_on_every_seed_and_arm": bool(dup)})
        for met in metrics:
            for a in arms:
                t = [_value(r[block]["typ"], met) for r in e71["per_seed"]]
                v = [_value(r[block][a], met) for r in e71["per_seed"]]
                fam.append(("exp71", block, met, a, t, v, f"exp71:control5.per_seed[i].{block}.<arm>.{met}"))
    # exp72b: conditions; per_seed sorted by seed, reordered to the declared order
    for cname, c in e72["conditions"].items():
        recs = {int(r["seed"]): r for r in c["per_seed"]}
        if sorted(recs) != sorted(seeds20):
            raise R74.Stop(f"exp72b {cname}: the seed set differs from the declared first 20")
        ordered = [recs[s] for s in seeds20]
        sub = sorted(ordered[0]["arms"]["typ"]["subsample_50ms_55hz"], key=int)
        fis = sorted(ordered[0]["arms"]["typ"]["fisher_50ms_55hz"], key=int)
        full_n = str(c["cfg"]["N_E"])
        metrics = ["acc_50ms_55hz"]
        for k in sub:
            if k == full_n:
                dup = all(r["arms"][a]["subsample_50ms_55hz"][k] == r["arms"][a]["acc_50ms_55hz"]
                          for r in ordered for a in ("typ",) + BATTERY_ARMS)
                excluded.append({"file": "exp72b", "condition": cname, "metric": f"subsample_50ms_55hz_n{k}",
                                 "duplicate_of": "acc_50ms_55hz", "identical_on_every_seed_and_arm": bool(dup)})
                continue
            metrics.append(f"subsample_50ms_55hz_n{k}")
        metrics += ["acc_50ms_25hz", "acc_2way_adjacent_55hz", "dprime_50ms_55hz", "dprime_50ms_25hz"]
        metrics += [f"fisher_50ms_55hz_n{k}" for k in fis]
        metrics += ["acc_200ms_20hz"] if "acc_200ms_20hz" in ordered[0]["arms"]["typ"] else ["acc_50ms_110hz"]
        for met in metrics:
            for a in BATTERY_ARMS:
                t = [_value(r["arms"]["typ"], met) for r in ordered]
                v = [_value(r["arms"][a], met) for r in ordered]
                fam.append(("exp72b", cname, met, a, t, v,
                            f"exp72b:conditions.{cname}.per_seed[i].arms.<arm>.{met}"))
    rows, pr = {}, []
    for (fname, cond, met, a, t, v, src) in fam:
        kind, chance = _kind(met)
        key = f"dec|{fname}|{cond}|{met}|{a}"
        if any(x is None for x in t + v):
            raise R74.Stop(f"{key}: a null per-seed value")
        t, v = np.asarray(t, float), np.asarray(v, float)
        if chance is None:
            stat = lambda tt, aa, axis=-1: np.sum(tt - aa, axis=axis) / np.sum(tt, axis=axis)  # noqa: E731
        else:
            stat = (lambda ch: (lambda tt, aa, axis=-1: np.sum(tt - aa, axis=axis) / np.sum(tt - ch, axis=axis)))(chance)
        q = R74.estimate(key, stat, [t, v])
        reg.add(key, 1)
        tt = stats.ttest_rel(t, v)
        rid = safe(f"{fname}|{cond}|{met}|{a}")
        rows[rid] = dict(flat74(q, src), file=fname, condition=cond, metric=met, arm=a, kind=kind, chance=chance,
                         t=float(tt.statistic), df=len(t) - 1, p_raw=float(tt.pvalue),
                         mean_typ=float(np.mean(t)), mean_arm=float(np.mean(v)))
        pr.append(rid)
    m = len(rows)
    ph = holm([rows[r]["p_raw"] for r in pr])
    for r, h in zip(pr, ph):
        rows[r]["p_holm"] = h
        rows[r]["p_bonf"] = min(1.0, rows[r]["p_raw"] * m)
    n_unc = sum(1 for r in rows.values() if r["point"] >= 0.10 and r["lo"] > 0)
    n_holm = sum(1 for r in rows.values() if r["point"] >= 0.10 and r["p_holm"] < 0.05)
    flags = battery_flags(e71, e72, seeds20)
    for r in rows.values():
        r["range_rule"] = flags.get(f"{r['file']}|{r['condition']}|{r['metric']}", {}).get("flag", "no declared "
                                                                                         "range rule")
    decl = load("exp70read")
    return {"family_rule": "every combination of condition, metric, stimulus setting, pool size and arm (clock45, "
                           "lag45, dose45 against typ) with per-seed values for both (PLAN.md 10.3)",
            "m": m, "excluded_duplicates": excluded,
            "loss_rule": "accuracy: sum(typ - arm) / sum(typ - chance), chance 1/16 (1/2 for two-way); d' and Fisher: "
                         "sum(typ - arm) / sum(typ)",
            "test": "two-sided paired t test on the per-seed differences (df = n - 1); P raw, Holm step-down and "
                    "Bonferroni over the family m",
            "counts": {"delta_ge_0.10_bca_lower_above_0_no_correction": n_unc,
                       "delta_ge_0.10_holm_p_below_0.05_with_correction": n_holm, "of_m": m},
            "note_DA031": DA031,
            "declared_first": {"pointers": ["exp70read:test3.accuracy", "exp70read:test3.dprime",
                                            "exp70read:verdicts.test3.decoding"],
                               "mode": decl["verdicts"]["test3"]["decoding"]["mode"],
                               "delta": {a: flat_decl(f"exp70read:verdicts.test3.decoding.delta.{a}")
                                         for a in ("clock45", "lag45", "mix45", "dose45")
                                         if ptr_or_none(f"exp70read:verdicts.test3.decoding.delta.{a}")},
                               "label": "declared outcome (40 seeds); not part of the family"},
            "range_flags": flags, "rows": rows, "order": pr}


def battery_flags(e71, e72, seeds20) -> dict:
    """The declared range rule (analysis/exp70_reading.py): accuracy informative if typical accuracy lies in
    [chance + 0.20, min(0.90, input ceiling - 0.05)]; d' if typical d' / input d' lies in 0.5-0.8. Fisher: no rule."""
    out = {}

    def acc_flag(typ_mean, ceil, chance, ceil_src):
        if ceil is None:
            return {"flag": "range rule not applied (no stored input ceiling)", "typical": typ_mean}
        lo, hi = chance + 0.20, min(R70.DEC_HIGH_CAP, ceil - R70.DEC_HIGH_MARGIN)
        ok = lo <= typ_mean <= hi
        return {"flag": "informative by the declared range rule" if ok else "uninformative by the declared range rule",
                "typical": typ_mean, "range": [lo, hi], "ceiling": ceil, "ceiling_source": ceil_src}

    ps = e71["per_seed"]
    mean = lambda xs: float(np.mean(np.asarray(xs, float)))  # noqa: E731
    posted = ptr("exp70read:test3.input_ceiling_posted.accuracy_mean")
    c110 = mean([r["input_ceiling_110hz_50ms"] for r in ps])
    c20 = mean([r["input_ceiling_20hz_200ms"] for r in ps])
    n64_55, n64_110 = mean([r["Nin64_input_55hz"] for r in ps]), mean([r["Nin64_input_110hz"] for r in ps])
    ceil71 = {("std", "acc_50ms_55hz"): (posted, "exp70read:test3.input_ceiling_posted.accuracy_mean (seeds 1-10)"),
              ("std", "acc_50ms_110hz"): (c110, "exp71:control5.per_seed[i].input_ceiling_110hz_50ms"),
              ("std", "acc_200ms_20hz"): (c20, "exp71:control5.per_seed[i].input_ceiling_20hz_200ms"),
              ("Nin64", "acc_50ms_55hz"): (n64_55, "exp71:control5.per_seed[i].Nin64_input_55hz"),
              ("Nin64", "acc_50ms_110hz"): (n64_110, "exp71:control5.per_seed[i].Nin64_input_110hz")}
    for block in ("std", "Nin64", "smallE"):
        metrics = _metric_list_exp71(block) if block != "smallE" else ["acc_50ms_55hz", "acc_50ms_110hz"]
        for met in metrics:
            kind, chance = _kind(met)
            tm = mean([_value(r[block]["typ"], met) for r in ps])
            base = "acc_50ms_55hz" if met.startswith("subsample") else met
            c, csrc = ceil71.get((block, base), (None, None))
            f = acc_flag(tm, c, chance, csrc)
            if met.startswith("subsample") and c is not None:
                f["note"] = "pool-size accuracy judged against the full input ceiling"
            if block == "smallE":
                f = {"flag": "range rule not applied (no stored input ceiling for this network)", "typical": tm}
            out[f"exp71|{block}|{met}"] = f
    for cname, c in e72["conditions"].items():
        recs = {int(r["seed"]): r for r in c["per_seed"]}
        ordered = [recs[s] for s in seeds20]
        ce = lambda k: mean([r["ceilings"][k] for r in ordered]) if k in ordered[0]["ceilings"] else None  # noqa
        arms0 = ordered[0]["arms"]["typ"]
        mets = ["acc_50ms_55hz", "acc_50ms_25hz", "acc_2way_adjacent_55hz", "dprime_50ms_55hz", "dprime_50ms_25hz"]
        mets += [f"subsample_50ms_55hz_n{k}" for k in arms0["subsample_50ms_55hz"] if k != str(c["cfg"]["N_E"])]
        mets += [f"fisher_50ms_55hz_n{k}" for k in arms0["fisher_50ms_55hz"]]
        mets += ["acc_200ms_20hz"] if "acc_200ms_20hz" in arms0 else ["acc_50ms_110hz"]
        for met in mets:
            kind, chance = _kind(met)
            tm = mean([_value(r["arms"]["typ"], met) for r in ordered])
            if kind == "fisher":
                out[f"exp72b|{cname}|{met}"] = {"flag": "no declared range rule (Fisher information)", "typical": tm}
                continue
            if kind == "dprime":
                setting = met.replace("dprime_", "")
                ci = ce(f"input_dprime_{setting}")
                if ci is None:
                    out[f"exp72b|{cname}|{met}"] = {"flag": "range rule not applied (no stored input d')", "typical": tm}
                    continue
                r = tm / ci
                ok = R70.DPRIME_RANGE[0] <= r <= R70.DPRIME_RANGE[1]
                out[f"exp72b|{cname}|{met}"] = {"flag": "informative by the declared range rule" if ok else
                                                "uninformative by the declared range rule", "typical": tm,
                                                "ratio_to_input": r, "range": list(R70.DPRIME_RANGE),
                                                "ceiling_source": f"exp72b:conditions.{cname}.per_seed[i].ceilings."
                                                                  f"input_dprime_{setting}"}
                continue
            if "2way" in met:
                out[f"exp72b|{cname}|{met}"] = {"flag": "range rule not applied (no stored input ceiling)",
                                                "typical": tm}
                continue
            setting = "50ms_55hz" if met.startswith("subsample") else met.replace("acc_", "")
            cv = ce(f"input_acc_{setting}")
            f = acc_flag(tm, cv, chance, f"exp72b:conditions.{cname}.per_seed[i].ceilings.input_acc_{setting}")
            if met.startswith("subsample") and cv is not None:
                f["note"] = "pool-size accuracy judged against the full input ceiling"
            out[f"exp72b|{cname}|{met}"] = f
    return out


# ----------------------------------------------------------------------------------------------------------------- #
# 10.4 archived 10-seed quantities re-reported in the paper: BCa and t intervals from their per-seed values
# ----------------------------------------------------------------------------------------------------------------- #
def t_interval(x):
    x = np.asarray(x, float)
    n = x.size
    m, sd = float(np.mean(x)), float(np.std(x, ddof=1))
    h = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    return {"mean": m, "sd": sd, "n": n, "t_lo": m - h, "t_hi": m + h, "df": n - 1}


def archived(reg) -> dict:
    out = {"rule": "BCa (scipy.stats.bootstrap, 10,000 resamples, stream default_rng([20261113, h(key + '|BCa')])) "
                   "and the t interval mean +- t(0.975, n - 1) s.d./sqrt(n), from the stored per-seed values; the "
                   "archived summary must be reproduced exactly (PLAN.md 10.4)", "items": {}}

    def add(name, key, x, archived_ptr, archived_val):
        x = np.asarray(x, float)
        q = R74.estimate(key, R74.mean_ax, [x])
        reg.add(key, 1)
        ti = t_interval(x)
        same = archived_val is not None and abs(ti["mean"] - float(archived_val)) <= 1e-12 * max(1, abs(ti["mean"]))
        out["items"][name] = dict(flat74(q, archived_ptr), **ti, archived_value=archived_val,
                                  reproduces_archived_mean=bool(same))
        if not same:
            raise R74.Stop(f"{key}: the per-seed mean does not reproduce the archived value")

    e45 = load("exp45")
    ps = e45["adult_per_seed"]
    sds = [str(s) for s in e45["headline"]["bank_seeds"]]
    for metric in ("mean_selectivity", "rateE", "ei_ratio"):
        typ = [ps[s]["0"][metric] for s in sds]
        dl = [ps[s]["45"][metric] for s in sds]
        hl = e45["headline"][metric]
        add(f"exp45_{metric}_ratio", f"arch|exp45|headline.{metric}.bank_ratio_mean",
            [d / t for d, t in zip(dl, typ)], f"exp45:headline.{metric}.bank_ratio_mean", hl["bank_ratio_mean"])
        add(f"exp45_{metric}_typical", f"arch|exp45|headline.{metric}.bank_typical_adult_mean", typ,
            f"exp45:headline.{metric}.bank_typical_adult_mean", hl["bank_typical_adult_mean"])
        add(f"exp45_{metric}_delayed", f"arch|exp45|headline.{metric}.bank_delayed_adult_mean", dl,
            f"exp45:headline.{metric}.bank_delayed_adult_mean", hl["bank_delayed_adult_mean"])
    po = load("exp50")["summary"]["prune_off"]
    for arm in sorted(po["recovery_sel_per_seed"]):
        for kind, label in (("sel", "sharpness"), ("sim", "identity")):
            add(f"exp50_{label}_{arm}", f"arch|exp50|summary.prune_off.recovery_{kind}_mean.{arm}",
                po[f"recovery_{kind}_per_seed"][arm], f"exp50:summary.prune_off.recovery_{kind}_mean.{arm}",
                po[f"recovery_{kind}_mean"][arm])
    e53 = load("exp53")
    for rung in ("none", "scalar", "0", "1", "2", "4", "8", "16"):
        x = [r["arms"][rung]["recovery_identity"] for r in e53["per_seed"]]
        add(f"exp53_identity_{rung}", f"arch|exp53|summary.{rung}.identity_recovery_mean", x,
            f"exp53:summary.{rung}.identity_recovery_mean", e53["summary"][rung]["identity_recovery_mean"])
    return out


# ----------------------------------------------------------------------------------------------------------------- #
# derived values: spike thresholds below the declared N4 cap (BCa from the per-seed files)
# ----------------------------------------------------------------------------------------------------------------- #
N4_ARMS = ("clock45_cap", "lag45_cap", "dose45_cap")
N4_AGES = ("20.0", "23.8", "28.3", "45.8")


def thresholds(set_name, seeds, gate, reg) -> dict:
    d = os.path.join(RES, f"exp74_raw_{set_name}")
    vals = {a: {g: [] for g in N4_AGES} for a in N4_ARMS}
    files = []
    for s in seeds:
        rec, _ = R74.newest_valid(d, "n4.cap505", s, gate)
        if rec is None:
            return {"status": "not available", "why": f"no valid n4.cap505 file for seed {s}"}
        files.append(rec["_file"])
        INPUTS[rec["_file"]] = sha256_file(os.path.join(ROOT, rec["_file"]))
        if set_name == "D20" and not all(v.get("ok") for k, v in rec.get("n4_gate", {}).items()
                                         if not k.startswith("_")):
            raise R74.Stop(f"n4.cap505 seed {s}: the gate against the exp70x record did not pass")
        for a in N4_ARMS:
            x = rec["records"][a]["x"]
            ages = [f"{float(g):.1f}" for g in x["grid_pcw"]]
            for g in N4_AGES:
                vals[a][g].append(x["thr"]["thr_below_505"][ages.index(g)])
    out = {"label": LABEL[set_name], "rule": "share of excitatory cells whose spike threshold (V_th + theta) lies "
                                             "below -50.5 mV at the end of each age; mean over seeds with its BCa "
                                             "interval (key exp74|<set>|n4.cap505|thr_below_cap.<arm>.<age>)",
           "files": files, "q": {}}
    for a in N4_ARMS:
        for g in N4_AGES:
            key = f"exp74|{set_name}|n4.cap505|thr_below_cap.{a}.{g}"
            q = R74.estimate(key, R74.mean_ax, [np.asarray(vals[a][g], float)])
            reg.add(key, 1)
            out["q"][f"{a}_{safe(g)}"] = flat74(q, f"results/exp74_raw_{set_name}/n4.cap505 (records.{a}.x.thr."
                                                   f"thr_below_505 at {g} pcw)")
    return out


# ----------------------------------------------------------------------------------------------------------------- #
# 10.1 the one table
# ----------------------------------------------------------------------------------------------------------------- #
DECLARED_ROWS = [
    # id, plain name, quantities {column: pointer}, band pointer, D20 source (exp, spec, {column: quantity})
    ("decl.test1.d45", "Test 1, KCC2 delayed 45 weeks (declared primary)",
     {"D_clock": "exp70read:test1.deficit_clock45", "D_M": "exp70read:test1.D_M45", "R": "exp70read:test1.R",
      "F_lag": "exp70read:test1.F_lag45", "key:F_DM": "exp70s:A2.F_DM"}, "exp70read:verdicts.test1.band",
     ("exp74", "core", {"D_clock": "D_clock", "D_M": "D_M", "R": "R", "F_lag": "F_lag", "key:F_DM": "F_DM"})),
    ("decl.test1.d20", "Test 1, KCC2 delayed 20 weeks",
     {"D_clock": "exp70read:test1.deficit_clock20", "D_M": "exp70read:test1.D_M20", "F_lag": "exp70read:test1.F_lag20"},
     None, None),
    ("decl.test1.d60", "Test 1, KCC2 delayed 60 weeks",
     {"D_clock": "exp70read:test1.deficit_clock60", "D_M": "exp70read:test1.D_M60", "F_lag": "exp70read:test1.F_lag60"},
     None, None),
    ("decl.A2.d15", "A2, KCC2 delayed 15 weeks",
     {"D_clock": "exp70s:A2.D15", "R": "exp70s:A2.R15", "F_lag": "exp70s:A2.F15_lag", "key:F15_mix": "exp70s:A2.F15_mix"},
     "exp70s:A2.band15_lag", ("exp74", "core", {"D_clock": "D15", "F_lag": "F_lag15"})),
    ("decl.A2.clockDM45", "A2, age-locked arm matched in summed plasticity (clockDM45)",
     {"key:T_DM": "exp70s:A2.T_DM", "key:F_DM": "exp70s:A2.F_DM"}, None,
     ("exp74", "core", {"key:T_DM": "T_DM", "key:F_DM": "F_DM"})),
    ("decl.A1.mixw", "A1, mixed closure rule (weights 0.25 and 0.75)",
     {"key:w_star45": "exp70s:A1.w_star45", "key:F_mixw25d45": "exp70read:test1.F_mixw25d45",
      "key:F_mixw75d45": "exp70read:test1.F_mixw75d45"}, None, ("exp74", "core", {"key:F_mix": "F_mix"})),
    ("decl.sens.lagLR45", "Sensitivity, lag by onset ratio (lagLR45)", {"F_lag": "exp70read:test1.F_lagLR45"},
     "exp70s:sensitivity.lagLR45.band", ("exp74", "core", {"F_lag": "F_lagLR", "R": "R_lagLR45"})),
    ("decl.sens.lagKM45", "Sensitivity, lag by KCC2 midpoint (lagKM45)", {"F_lag": "exp70read:test1.F_lagKM45"},
     "exp70s:sensitivity.lagKM45.band", None),
    ("decl.test2.split", "Test 2, gate and chloride split (splitDT45)",
     {"key:gate_share_off": "exp70read:test2.gate_share_off", "key:chloride_share_off": "exp70read:test2.chloride_share_off",
      "key:interaction_off": "exp70read:test2.interaction_off"}, None,
     ("exp74", "core", {"key:G": "G", "key:C": "C"})),
    ("decl.test2.clamp", "Test 2, damped prenatal clamp (declared; failed its manipulation check)",
     {"key:F_clamp": "exp70read:test2.F_clamp", "key:gate_share_on": "exp70read:test2.gate_share_on",
      "key:chloride_share_on": "exp70read:test2.chloride_share_on"}, None, None),
    ("decl.test2.single", "Test 2, E_GABA or GABA conductance delayed alone",
     {"key:share_egaba45": "exp70read:test2.share_egaba45", "key:share_gcond45": "exp70read:test2.share_gcond45"},
     None, None),
    ("decl.N3", "N3, clamp strength halved and doubled", {}, None, None),
    ("decl.N4", "N4, immature GABA capped at -50.5 mV; rerun to record spike thresholds (n4.cap505)",
     {"key:C_cap": "exp70s:N4.C_cap", "key:F_cap": "exp70s:N4.F_cap", "D_M": "exp70s:N4.D_M_cap"}, None,
     ("exp74", "n4.cap505", {"D_clock": "D_clock", "D_M": "D_M", "R": "R", "key:C_cap_u": "C_cap_u"})),
    ("decl.A3", "A3, KCC2 lowered by the postnatal bulk-tissue amount (exploratory)", {"key:L": "exp70s:A3.L"},
     None, None),
    ("decl.A4", "A4, single-nucleus KCC2 timing (secondary); A4c, the same arms with the corrected input",
     {"D_clock": "exp70s:A4.deficit_H", "D_M": "exp70s:A4.D_M_H", "F_lag": "exp70s:A4.F_H"}, "exp70s:A4.band_H",
     ("exp75", "A4c", {"D_clock": "A4c_deficit_H", "D_M": "A4c_D_M_H", "F_lag": "A4c_F_H"})),
    ("decl.A6.V1a", "A6 V1a, model variant", {"D_clock": "exp70s:A6.V1a.deficit", "D_M": "exp70s:A6.V1a.D_M",
                                              "F_lag": "exp70s:A6.V1a.F"}, "exp70s:A6.V1a.band", None),
    ("decl.A6.V1b", "A6 V1b, model variant", {"D_clock": "exp70s:A6.V1b.deficit", "D_M": "exp70s:A6.V1b.D_M",
                                              "F_lag": "exp70s:A6.V1b.F"}, "exp70s:A6.V1b.band", None),
    ("decl.A6.V2", "A6 V2, model variant", {"D_clock": "exp70s:A6.V2.deficit", "D_M": "exp70s:A6.V2.D_M",
                                            "F_lag": "exp70s:A6.V2.F"}, "exp70s:A6.V2.band", None),
    ("decl.A6.V3", "A6 V3, model variant", {"D_clock": "exp70s:A6.V3.deficit", "D_M": "exp70s:A6.V3.D_M",
                                            "F_lag": "exp70s:A6.V3.F"}, "exp70s:A6.V3.band", None),
    ("decl.A6.V4", "A6 V4, model variant", {"D_clock": "exp70s:A6.V4.deficit", "D_M": "exp70s:A6.V4.D_M",
                                            "F_lag": "exp70s:A6.V4.F"}, "exp70s:A6.V4.band", None),
    ("decl.N5", "N5, the same ratios from the adult feedforward weights",
     {"D_clock": "exp70s:N5.deficit_w", "D_M": "exp70s:N5.D_M_w", "F_lag": "exp70s:N5.F_w"}, "exp70s:N5.band_w", None),
    ("decl.test3", "Test 3, function of the adult maps (decoding; re-developed typical networks)",
     {"key:decoding_delta_clock45": "exp70read:verdicts.test3.decoding.delta.clock45"}, None, None),
]

# rows added later: (spec, plain name, archived (prefix, path, {column: field}), flaw)
_A = {"D_clock": "deficit_clock45", "D_M": "D_M45", "R": "R_lag45", "F_lag": "F_lag45"}
ADDED74 = [
    ("iso.g25", "Unstructured (stimulus-free) prenatal input, standard grid",
     ("exp72a", "control_r1b.GRID.summary", dict(_A, key="deficit_post_only_dose")), "splice transient at 46 pcw in "
     "the split arms (R2); the split arms are rerun as coded"),
    ("iso.g25.settled", "The same, splice settled (40 settling bouts at gain 0)", None, None),
    ("iso.u60", "Unstructured prenatal input, uniform 4-week grid, pruning scaled",
     ("exp72a", "control_r1b.GRID_UNIF_norm.summary", dict(_A, key="deficit_post_only_dose")),
     "pruning not scaled (R3); splice transient (R2)"),
    ("iso.u60.settled", "The same, splice settled", None, None),
    ("swap.g25", "State swap at 46 pcw, unstructured input, standard grid (diagnosis of the splice)",
     ("exp73a", "r2_iso_diagnostic.GRID.swaps", {"key": "swap_theta.rescued_share_vs_post_only_dose"}),
     "pruning mask (rec_alive) not restored at the swap (R1)"),
    ("swap.u60", "State swap, uniform grid, pruning scaled",
     ("exp73a", "r2_iso_diagnostic.GRID_UNIF_norm.swaps", {"key": "swap_theta.rescued_share_vs_post_only_dose"}),
     "pruning mask not restored (R1); pruning not scaled (R3)"),
    ("split.g25", "Temporal splits at 46 pcw, structured input, as coded",
     ("exp71", "control2.temporal_splits", {"key": "post_only_dose.deficit_vs_typ"}), "splice transient at 46 pcw "
     "(R2); rerun as coded"),
    ("split.g25.settled", "Temporal splits, splice settled", None, None),
    ("unif", "Uniform 4-week grid, structured input, pruning scaled",
     ("exp72a", "control_r1a.summary", dict(_A, key="deficit_post_only_dose")), "pruning not scaled (R3)"),
    ("unif.settled", "Its three split arms, settled", None, None),
    ("unif.unscaled", "Uniform grid with pruning as coded (measures R3; first 20 declared networks only)",
     ("exp72a", "control_r1a.summary", dict(_A)), "pruning not scaled (R3); this row keeps the flaw on purpose"),
    ("caps.pre60", "E_GABA capped at -60 mV before 46 pcw only",
     ("exp71", "round2.control1_decomp.C1_pre_cap60_only", {"D_clock": "deficit_clock45", "D_M": "D_M45",
                                                            "key": "C_cap_matched_typ"}), None),
    ("caps.all60", "E_GABA capped at -60 mV at all ages",
     ("exp71", "round2.control1_decomp.C1_all_cap60_only", {"D_clock": "deficit_clock45", "D_M": "D_M45",
                                                            "key": "C_cap_matched_typ"}), None),
    ("caps.m585", "E_GABA capped at -58.5 mV at all ages",
     ("exp71", "control2.caps.C2_cap585", dict(_A, key="C_cap_matched_typ")), None),
    ("caps.m650", "E_GABA capped at -65 mV at all ages",
     ("exp71", "control2.caps.C2_cap650", dict(_A, key="C_cap_matched_typ")), None),
    ("homeo.theta2x", "Threshold homeostat twice as fast", ("exp71", "control1.control_1a.C1_theta2x", dict(_A)), None),
    ("homeo.homeo2x", "Synaptic scaling twice as fast", ("exp71", "control1.control_1a.C1_homeo2x", dict(_A)), None),
    ("homeo.sub1x", "20 bouts per age at 0.25 gain, homeostats at a quarter step",
     ("exp71", "control1.control_1a.C1_sub1x", dict(_A)), "described as coded (DA-021)"),
    ("homeo.fast2x", "20 bouts per age at 0.25 gain, homeostats at half step",
     ("exp71", "control1.control_1a.C1_fast2x", dict(_A)), "described as coded (DA-021)"),
    ("homeo.fast2x.e72a", "The same 20-bout baseline through the second code path (exp72a)",
     ("exp72a", "control_r1c.noSTP_fast2x_osc_bench", dict(_A)), None),
    ("clamp.cap60", "Damped prenatal clamp with a -60 mV cap at all ages",
     ("exp71", "control1.control_1b", dict(_A, key="F_clamp")), None),
    ("clamp.nocap.r02", "Damped clamp, no cap, damping rate 0.02",
     ("exp71", "round2.control1_decomp.C1_clamp_nocap", dict(_A, key="F_clamp")),
     "two settings changed at once (R6)"),
    ("clamp.nocap.r03", "Damped clamp, no cap, damping rate 0.03 (one-factor control, new)", None, None),
    ("clamp.bistab", "Slow-threshold diagnostic of the uncapped prenatal network, clock45 (descriptive)",
     ("exp71", "control1.control_1b.uncapped_bistability_slow_theta", {}), None),
    ("stp.eeff", "Short-term depression on E->E and afferent->E synapses",
     ("exp72a", "control_r1c.variants.STP_ee_ff_fast2x", dict(_A)), None),
    ("stp.ee", "Short-term depression on E->E synapses only",
     ("exp72a", "control_r1c.variants.STP_ee_only_fast2x", dict(_A)), None),
    ("stp.eeie", "Short-term depression on E->E and inhibitory synapses",
     ("exp73a", "r2_stp_inh.variants.STP_ee_ie_fast2x", dict(_A)), None),
    ("stp.eeffie", "Short-term depression on E->E, afferent and inhibitory synapses",
     ("exp73a", "r2_stp_inh.variants.STP_ee_ff_ie_fast2x", dict(_A)), None),
    ("pcp.g25", "Postnatal critical period (opening late, brake at 135 pcw), standard grid",
     ("exp71", "control3.C3_postnatal_CP", dict(_A)), None),
    ("pcp.p60", "The same on the dense grid, pruning scaled",
     ("exp71", "round2.control3_dissection.C3_postCP_dense", dict(_A, key="F_lagLR45")), "pruning not scaled (R3)"),
    ("pcp.p60.stdp05", "The same with STDP at half step, pruning scaled",
     ("exp71", "round3.C3_postCP_dense_stdp05x", dict(_A, key="F_lagLR45")), "pruning not scaled (R3)"),
    ("early24", "Sensory onset at 24 pcw", ("exp71", "control3.C3_early_sensory", dict(_A)), None),
    ("dose15", "15-week delay at matched plasticity (dose15)",
     ("exp71", "control3.dose15_40seeds", {"D_clock": "deficit_clock15", "D_M": "D_M15", "F_lag": "F15_lag",
                                           "key": "D_M15"}), None),
]
KEYQ74 = {"caps.pre60": ["C_cap_m", "ret.D_M", "red.D_M"], "caps.all60": ["C_cap_m", "ret.D_M"],
          "caps.m585": ["C_cap_m", "ret.D_M"], "caps.m650": ["C_cap_m", "ret.D_M"],
          "iso.g25": ["D_split.post_only_dose", "red.D_M", "red.D_clock"],
          "iso.u60": ["D_split.post_only_dose", "red.D_M", "red.D_clock"],
          "split.g25": ["D_split.post_only_dose"], "unif": ["D_split.post_only_dose"],
          "iso.g25.settled": ["D_split.post_only_dose@typ_settled", "G_par"],
          "iso.u60.settled": ["D_split.post_only_dose@typ_settled"],
          "split.g25.settled": ["D_split.post_only_dose@typ_settled"],
          "unif.settled": ["D_split.post_only_dose@typ_settled"],
          "swap.g25": ["share_donor.theta"], "swap.u60": ["share_donor.theta"],
          "clamp.cap60": ["F_clamp"], "clamp.nocap.r02": ["F_clamp"], "clamp.nocap.r03": ["F_clamp"],
          "clamp.bistab": [], "unif.unscaled": ["alive_share.typ"],
          "pcp.g25": ["F_lagLR"], "pcp.p60": ["F_lagLR"], "pcp.p60.stdp05": ["F_lagLR"], "early24": [],
          "dose15": ["D_M15"]}
for _s in ("homeo.theta2x", "homeo.homeo2x", "homeo.sub1x", "homeo.fast2x", "homeo.fast2x.e72a", "stp.eeff", "stp.ee",
           "stp.eeie", "stp.eeffie"):
    KEYQ74[_s] = ["rateE_ratio.clock45"]
ETA_TAGS = ("eta0", "eta0.0025", "eta0.005", "eta0.01", "eta0.02", "eta0.05", "eta0.1")
NK_SPECS = ("nkcc1.flat0.05", "nkcc1.flat0.10", "nkcc1.flat0.1517", "nkcc1.flat0.20", "nkcc1.flat0.25",
            "nkcc1.flat0.30", "nkcc1.flat0.3704", "nkcc1.flat0.45", "nkcc1.rising")
NK_ARCH = {"nkcc1.flat0.1517": ("exp72a", "control_r1d.flat_NKCC1"), "nkcc1.flat0.3704": ("exp73a",
           "r2_nkcc1.flat_NKCC1_premean"), "nkcc1.rising": ("exp73a", "r2_nkcc1.rising_NKCC1_brainspan")}
FIT_SPECS = ("fit.boot_lo", "fit.boot_hi", "fit.all_ages", "fit.cut60", "fit.cut100", "fit.cut150", "fit.cut1000",
             "fit.smooth1", "fit.smooth3", "fit.smooth7", "fit.neocortex", "fit.no12979", "fit.birth38")
PROMPT_FILES = {"exp71": "experiments/exp71_revision_controls.py", "exp72a": "experiments/exp72a_biophysics_controls.py",
                "exp72b": "experiments/exp72b_control_decoding.py",
                "exp72c": "experiments/exp72c_adult_stdp_and_ceilings.py",
                "exp73a": "experiments/exp73a_biophysics_controls_r2.py"}


def prompt_as_files_show(prefix: str) -> dict:
    import ast
    p = os.path.join(ROOT, PROMPT_FILES[prefix])
    doc = ast.get_docstring(ast.parse(open(p).read())) or ""
    return {"file": PROMPT_FILES[prefix], "file_sha256": sha256_file(p), "docstring_head": doc.splitlines()[:3],
            "results_file_written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                      time.gmtime(os.path.getmtime(os.path.join(RES, FILES[prefix])))),
            "date_rule": "the stored results file's modification time; the first run may be earlier; no run log of "
                         "the archived runs exists (PLAN.md 10.1)"}


def n_summary74(spec_rec) -> dict:
    n = spec_rec.get("n") or {}
    runs = [v.get("run") for v in n.values() if isinstance(v, dict)]
    return {"n_per_arm_min": min(runs) if runs else None, "n_planned": spec_rec.get("n_planned"),
            "failed": len(spec_rec.get("failed_files") or []), "missing": len(spec_rec.get("missing_seeds") or []),
            "nan": sum(v.get("nonfinite", 0) for v in n.values() if isinstance(v, dict)),
            "zero": sum(v.get("zero_sharpness_ages", 0) for v in n.values() if isinstance(v, dict)),
            "zero_rule": "count of arm-seed adult sharpness values of 0 (zero_sharpness_ages)"}


def n_summary75(n: dict) -> dict:
    runs = [v.get("run") for v in n.values() if isinstance(v, dict)]
    return {"n_per_arm_min": min(runs) if runs else None,
            "failed": sum(v.get("failed_files", 0) for v in n.values() if isinstance(v, dict)),
            "missing": sum(v.get("missing_jobs", 0) for v in n.values() if isinstance(v, dict)),
            "nan": sum(v.get("nan", 0) for v in n.values() if isinstance(v, dict)),
            "zero": sum(v.get("zero", 0) for v in n.values() if isinstance(v, dict))}


def archived_cells(arch) -> dict:
    if not arch:
        return {}
    pre, path, fields = arch
    out = {"pointer": f"{pre}:{path}"}
    if "key" in fields:
        out["key_name"] = fields["key"]
    for col, fld in fields.items():
        v = ptr_or_none(f"{pre}:{path}.{fld}")
        if isinstance(v, dict) and "deficit_vs_typ" in v and "point" not in v:
            v = v["deficit_vs_typ"]
        if isinstance(v, dict) and v.get("point") is not None:
            out[col] = {"point": v["point"], "lo": v.get("lo"), "hi": v.get("hi"), "n": v.get("n_seeds"),
                        "source": f"{pre}:{path}.{fld}"}
    return out


SHARE_PREFIXES = ("share_clk.", "share_dm.", "share_donor.", "rescue_typ.", "ret.", "red.", "C_cap_m", "C_cap_u",
                  "G_par", "interaction", "F_clamp", "chloride_share")
SPLIT_ARM = {"pre_only_clock": "prenatal-only delay, age-locked brake",
             "post_only_clock": "postnatal-only delay, age-locked brake",
             "pre_only_dose": "prenatal-only delay, typical gain",
             "post_only_dose": "postnatal-only delay, typical gain",
             "post_only_lag": "postnatal-only delay, onset-locked brake"}
SWAP_PART = {"Wff": "the feedforward weights", "theta": "the spike thresholds", "all": "the whole state",
             "rec": "the recurrent weights", "Wff_rec": "the feedforward and recurrent weights"}


def is_share(qn: str) -> bool:
    return not qn.endswith("|den") and (qn in ("C", "G") or qn.startswith(SHARE_PREFIXES))


def share_label(qn: str) -> str:
    """Plain words for a share or rescue quantity of experiments/exp74_reading.py (definitions there, PLAN.md 9.4)."""
    base, _, ref = qn.partition("@")
    tail = {"typ_settled": " (against the settled typical network)",
            "typ": " (against the typical network as coded)"}.get(ref, "")
    head, _, arm = base.partition(".")
    if head == "share_clk":
        return f"loss of the {SPLIT_ARM.get(arm, arm)} arm over the loss of the age-locked arm (clock45){tail}"
    if head == "share_dm":
        return f"loss of the {SPLIT_ARM.get(arm, arm)} arm over the loss of the typical-gain arm (dose45){tail}"
    if head == "rescue_typ":
        return f"share of the postnatal-only loss rescued by swapping in {SWAP_PART.get(arm, arm)} of a typical network"
    if head == "share_donor":
        return f"share of the whole-state swap's rescue carried by {SWAP_PART.get(arm, arm)}"
    if head == "red":
        return f"reduction of {arm} against the reference condition (reference minus this condition)"
    if head == "ret":
        return f"share of {arm} retained (this condition over the reference condition)"
    return {"C": "chloride share: loss of the typical-gain arm over the loss of the age-locked arm",
            "G": "gate share: loss of the gate-delayed arm (splitDT45) over the loss of the age-locked arm",
            "C_cap_m": "capped age-locked loss over the uncapped loss, each against its own typical network",
            "C_cap_u": "capped age-locked loss over the uncapped loss, both against the uncapped typical network",
            "G_par": "G_par of PLAN.md 9.5 (settled networks)",
            "interaction": "interaction of the threshold and feedforward-weight swaps",
            "F_clamp": "age-locked loss under the clamp over the loss without it",
            "chloride_share_15": "chloride share at the 15-week delay"}.get(qn, qn)


def rescue_shares(sets, r74, r74f) -> dict:
    """Every share and rescue quantity of the exp74 reading, with its governing interval (summary tables)."""
    out = {"rule": "every quantity of experiments/exp74_reading.py whose name starts with " + ", ".join(SHARE_PREFIXES)
                   + ", or is C or G; denominators ('|den') omitted; intervals as in PLAN.md 8.3",
           "sets": {}, "order": {}}
    for s in ["D40"] + list(sets):
        src = r74 if s in ("D20", "D40") else r74f
        pre = "exp74r" if s in ("D20", "D40") else "exp74r2"
        specs = (src or {}).get("sets", {}).get(s, {}).get("specs", {})
        d, order = {}, []
        for spec, rec in specs.items():
            qd = rec.get("q", {})
            names = [qn for qn in qd if is_share(qn)]
            if not names:
                continue
            d[safe(spec)] = {"spec": spec, "q": {safe(qn): dict(flat74(qd[qn], f"{pre}:sets.{s}.specs.{spec}.q.{qn}"),
                                                                 quantity=qn, label=share_label(qn))
                                                    for qn in names}}
            order.append(safe(spec))
        out["sets"][s], out["order"][s] = d, order
    return out


def one_table(sets, r74, r75, r74f, r75f, thr) -> dict:
    """r74/r75: Phase 1 readings (D20, D40); r74f/r75f: Phase 2 readings (F20) or None."""
    rows, order = {}, []
    t75 = r75["tree"]
    s75 = r75["sets"]["D20"]

    def cell74(set_name, spec, Q):
        src = r74 if set_name in ("D20", "D40") else r74f
        if src is None:
            return {"status": "pending", "text": PENDING_F20}
        sp = src["sets"].get(set_name, {}).get("specs", {}).get(spec)
        if sp is None:
            return {"status": "not run"}
        pre = "exp74r" if src is r74 else "exp74r2"
        return flat74(sp.get("q", {}).get(Q), f"{pre}:sets.{set_name}.specs.{spec}.q.{Q}")

    def cell75(set_name, spec, Q):
        if set_name == "D40":
            return flat75(t75.get("D40", {}).get(spec, {}).get(Q), f"exp75r:tree.D40.{spec}.{Q}")
        if set_name == "D20":
            return flat75(t75.get("D20", {}).get(spec, {}).get(Q), f"exp75r:tree.D20.{spec}.{Q}")
        if r75f is None:
            return {"status": "pending", "text": PENDING_F20}
        return flat75(r75f["tree"].get("F20", {}).get(spec, {}).get(Q), f"exp75rf:tree.F20.{spec}.{Q}")

    def put(rid, row):
        if rid in rows:
            raise R74.Stop(f"two rows share the id {rid}")
        rows[rid] = row
        order.append(rid)

    # declared rows first
    for rid0, name, qs, band_ptr, d20 in DECLARED_ROWS:
        row = {"spec": rid0, "name": name, "status": "declared", "sets": {"D40": {}},
               "set_labels": {"D40": LABEL["D40"]}}
        for col, p in qs.items():
            row["sets"]["D40"][safe(col.replace("key:", "key_"))] = flat_decl(p)
        if band_ptr:
            row["sets"]["D40"]["band"] = {"value": ptr_or_none(band_ptr), "source": band_ptr}
        if rid0 == "decl.N3":
            for k in ("K05", "K2"):
                kk = ptr_or_none(f"exp70s:N3.{k}") or {}
                row["sets"]["D40"][f"key_{k}_clamp_valid"] = {"value": kk.get("clamp_valid"),
                                                             "source": f"exp70s:N3.{k}.clamp_valid"}
                if isinstance(kk.get("F_clamp"), dict):
                    row["sets"]["D40"][f"key_{k}_F_clamp"] = flat_decl(f"exp70s:N3.{k}.F_clamp")
        if rid0 == "decl.test2.clamp":
            row["sets"]["D40"]["key_clamp_valid"] = {"value": ptr_or_none("exp70s:primary.clamp_valid"),
                                                     "source": "exp70s:primary.clamp_valid"}
        row["n"] = {"D40": {"n_per_arm_min": 40, "failed": len(ptr("exp70read:completeness.missing_or_failed_arm_seeds")),
                            "zero": 0 if all(v == 0 for v in ptr("exp70read:completeness.sharpness_zero_floor_counts")
                                             .values()) else None,
                            "source": "exp70read:completeness"}}
        row["checks"] = {"declared_checks": "Supplementary Table S2 (K7 reproduction, completeness, BCa agreement)"}
        if d20:
            exp, spec, cols = d20
            for s in [x for x in ("D20", "F20") if x in sets or x == "F20"]:
                if exp == "exp75":
                    if s != "D20":
                        continue
                    row["sets"]["D40c"] = {safe(c.replace("key:", "key_")): cell75("D40", "A4c", q)
                                           for c, q in cols.items()}
                    a = r75["A4c_D40"]
                    row["sets"]["D40c"]["band"] = {"value": a.get("primary_band"), "band_bca": a.get("band_H_bca"),
                                                   "band_differs": a.get("band_differs"),
                                                   "source": "exp75r:A4c_D40.primary_band"}
                    row["sets"]["D40c"]["key_d_m"] = {"value": a.get("d_m_corrected"),
                                                      "source": "exp75r:A4c_D40.d_m_corrected"}
                    row["set_labels"]["D40c"] = ("the 40 declared networks, rerun with the corrected input after the "
                                                 "declared run (added later)")
                    row["n"]["D40c"] = n_summary75(a.get("n", {}))
                    continue
                if s not in sets and s == "F20":
                    row["sets"]["F20"] = {safe(c.replace("key:", "key_")): {"status": "pending", "text": PENDING_F20}
                                          for c in cols}
                    continue
                row["sets"][s] = {safe(c.replace("key:", "key_")): cell74(s, spec, q) for c, q in cols.items()}
                src = r74 if s == "D20" else r74f
                row["n"][s] = n_summary74(src["sets"][s]["specs"].get(spec, {}))
                row["set_labels"][s] = LABEL[s]
            if spec == "n4.cap505":
                row["thresholds"] = {s: thr.get(s) for s in thr}
                row["flaw"] = "the declared -50.5 mV cap sat above the adapted spike threshold of some cells (main text)"
                row["checks"]["n4_gate"] = ptr_or_none("exp74v:checks.n4_gate")
            if spec == "core":
                row["checks"]["N10_REPRO_code_path"] = ptr_or_none("exp74v:block1_gates.summary")
        if rid0 == "decl.A4":
            row["flaw"] = "input from the uncorrected single-nucleus fit (28.5234 pcw); A4c uses the corrected fit"
        put(safe(rid0), row)

    # rows added later: exp74
    pr71 = {k: prompt_as_files_show(k) for k in PROMPT_FILES}
    for spec, name, arch, flaw in ADDED74:
        row = {"spec": spec, "name": name, "status": "added later", "sets": {}, "set_labels": {}, "n": {}}
        row["first_run"] = (pr71[arch[0]] if arch and arch[0] in pr71 else
                            {"date": "2 December 2026 (this update; PLAN.md section 6)", "prompt": "follow-up reruns (exp74)"})
        if arch:
            row["first_run"] = dict(row["first_run"], prompt_rule="the question the script header states; who raised "
                                    "it is for the authors (no journal review of this paper is on record; RT-10)")
        cols = ["typ_ratio", "D_clock", "D_M", "R", "F_lag"] + KEYQ74.get(spec, [])
        if spec == "dose15":
            cols = ["D_M15", "D15", "chloride_share_15"]
        for s in ("D40", "D20", "F20"):
            if s == "D40" and spec != "dose15":
                continue
            if s == "F20" and "F20" not in sets:
                row["sets"]["F20"] = {safe(q): {"status": "pending", "text": PENDING_F20} for q in cols}
                row["set_labels"]["F20"] = LABEL["F20"]
                continue
            src = r74 if s in ("D20", "D40") else r74f
            sp = src["sets"].get(s, {}).get("specs", {}).get(spec)
            if sp is None:
                row["sets"][s] = {"status": "not run"}
                continue
            row["sets"][s] = {safe(q): cell74(s, spec, q) for q in cols}
            row["display"] = {safe(q): q for q in cols}
            row["n"][s] = n_summary74(sp)
            row["set_labels"][s] = LABEL[s]
            if spec in ("clamp.cap60", "clamp.nocap.r02", "clamp.nocap.r03"):
                cl = sp.get("clamp") or {}
                row["sets"][s]["clamp_valid"] = {"value": cl.get("valid"), "first_age_below_share":
                                                 cl.get("first_age_below_share"),
                                                 "source": f"exp74r:sets.{s}.specs.{spec}.clamp.valid"}
            if spec == "clamp.bistab":
                row["sets"][s]["descriptive"] = {"source": f"exp74r:sets.{s}.specs.{spec}.descriptive",
                                                 "note": "descriptive, as archived; no call"}
        ac = ptr_or_none(f"exp74v:archive_comparison.{spec}")
        if spec == "iso.g25":
            ac = {"exp72a": ptr_or_none("exp74v:archive_comparison.iso.g25(exp72a)"),
                  "exp73a": ptr_or_none("exp74v:archive_comparison.iso.g25(exp73a)")}
        if spec == "pcp.g25":
            ac = {"round2": ptr_or_none("exp74v:archive_comparison.pcp.g25(round2)"),
                  "control3": ptr_or_none("exp74v:archive_comparison.pcp.g25(control3)")}
        if spec == "homeo.fast2x.e72a":
            ac = ptr_or_none("exp74v:archive_comparison.homeo.fast2x.e72a(vs noSTP_fast2x)")
        summ = ptr_or_none("exp74v:summary") or {}
        nall = bool(summ) and all(v is True for k, v in summ.items() if k.endswith(("_all_pass", "_all"))) and \
            all(v == 0 for k, v in summ.items() if k.endswith("_failures")) and not summ.get("missing")
        row["checks"] = {"archive_comparison": ac, "N_checks_all_pass": nall, "N_checks_summary": summ,
                         "swap_checks": ptr_or_none(f"exp74r:sets.D20.specs.{spec}.swap_checks")
                         if spec.startswith("swap") else None}
        row["archived"] = archived_cells(arch)
        row["flaw"] = flaw
        put(safe(spec), row)

    # rows added later: exp75
    for tag in ETA_TAGS:
        spec = f"adult.{tag}"
        eta = tag[3:]
        row = {"spec": spec, "name": f"Adult plasticity at gain {eta} for 120 adult epochs (typ, clock45, dose45)",
               "status": "added later", "first_run": {"date": "2 December 2026 (this update; PLAN.md section 7.1)",
                                                      "prompt": "adult-plasticity persistence analysis"},
               "sets": {}, "set_labels": {}, "n": {}}
        cols = ["D_clock", "D_M", "D0_clock", "D0_M", "Ddev_clock", "Ddev_M", "typ_change"]
        row["sets"]["D20"] = {safe(q): cell75("D20", spec, q) for q in cols}
        row["sets"]["F20"] = {safe(q): cell75("F20", spec, q) for q in cols}
        row["n"]["D20"] = n_summary75(s75["adult"]["n"])
        row["set_labels"].update(D20=LABEL["D20"], F20=LABEL["F20"])
        if tag in ("eta0.05", "eta0.1"):
            k = "0.05" if tag == "eta0.05" else "0.10"
            row["archived"] = {"pointer": f"exp72c:adult_ongoing_stdp.summary.del_eta{k}",
                               "note": "seeds 1-10; a different read-out (recovery against the typical network at the "
                                       "same gain); not comparable term for term"}
        row["checks"] = {"gate_declared": all(v for v in (s75["adult"].get("gate_declared") or {}).values()),
                         "exp75_checks_all_pass": ptr_or_none("exp75chk:all_gates_pass")}
        put(safe(spec), row)
    for spec in NK_SPECS:
        sp = s75["specs"].get(spec, {})
        row = {"spec": spec, "name": ("NKCC1 flat at " + spec.split("flat", 1)[1]) if "flat" in spec else
               "NKCC1 rising, BrainSpan formula", "status": "added later",
               "first_run": {"date": "2 December 2026 (this update; PLAN.md section 7.2)",
                             "prompt": "NKCC1 sensitivity sweep"},
               "sets": {"D20": {safe(q): cell75("D20", spec, q) for q in ("typ_ratio", "D_clock", "D_M", "R",
                                                                           "F_lag")},
                        "F20": {safe(q): cell75("F20", spec, q) for q in ("typ_ratio", "D_clock", "D_M", "R",
                                                                           "F_lag")}},
               "set_labels": {"D20": LABEL["D20"], "F20": LABEL["F20"]}, "n": {"D20": n_summary75(sp.get("n", {}))}}
        sc = sp.get("schedule") or {}
        row["sets"]["D20"]["key_onset_shift_wk"] = {"value": sc.get("onset_shift_wk"),
                                                    "source": f"exp75r:sets.D20.specs.{spec}.schedule.onset_shift_wk"}
        row["checks"] = {"exp75_checks_all_pass": ptr_or_none("exp75chk:all_gates_pass")}
        if spec in NK_ARCH:
            pre, path = NK_ARCH[spec]
            row["archived"] = archived_cells((pre, path, dict(_A)))
            row["checks"]["archive_comparison"] = sp.get("archive_comparison")
        put(safe(spec), row)
    fits = load("exp75fits")
    for spec in FIT_SPECS:
        sp = s75["specs"].get(spec, {})
        name = spec.split(".", 1)[1]
        row = {"spec": spec, "name": f"Transcript fit '{name}' (KCC2 and NKCC1 schedule refitted)",
               "status": "added later", "first_run": {"date": "2 December 2026 (this update; PLAN.md section 7.3)",
                                                      "prompt": "chloride transcript-fit sensitivity"},
               "sets": {"D20": {safe(q): cell75("D20", spec, q) for q in ("typ_ratio", "D_clock", "D_M", "R", "F_lag")},
                        "F20": {safe(q): cell75("F20", spec, q) for q in ("typ_ratio", "D_clock", "D_M", "R", "F_lag")}},
               "set_labels": {"D20": LABEL["D20"], "F20": LABEL["F20"]}, "n": {"D20": n_summary75(sp.get("n", {}))}}
        if name in ("boot_lo", "boot_hi"):
            iv = fits["donor_bootstrap"]["interval_ok"]["kcc2_midpoint_pcw"]
            mid = iv["lo"] if name == "boot_lo" else iv["hi"]
            msrc = f"exp75fits:donor_bootstrap.interval_ok.kcc2_midpoint_pcw.{'lo' if name == 'boot_lo' else 'hi'}"
        else:
            mid = fits["fits"][name]["params"]["kcc2_midpoint_pcw"]
            msrc = f"exp75fits:fits.{name}.params.kcc2_midpoint_pcw"
        row["sets"]["D20"]["key_kcc2_midpoint_pcw"] = {"value": mid, "source": msrc}
        row["checks"] = {"exp75_checks_all_pass": ptr_or_none("exp75chk:all_gates_pass")}
        row["sets"]["D20"]["key_onset_shift_wk"] = {"value": (sp.get("schedule") or {}).get("onset_shift_wk"),
                                                    "source": f"exp75r:sets.D20.specs.{spec}.schedule.onset_shift_wk"}
        put(safe(spec), row)
    row = {"spec": "fit.linear", "name": "Transcript fit on linear age (table only; not simulated, PLAN.md 7.3)",
           "status": "added later", "first_run": {"date": "2 December 2026", "prompt": "chloride transcript-fit sensitivity"},
           "sets": {"FIT0": {"key_kcc2_midpoint_pcw": {"value": fits["fits"]["linear"]["fit"]["kcc2"]["midpoint_pcw"],
                                                       "source": "exp75fits:fits.linear.fit.kcc2.midpoint_pcw",
                                                       "note": "logistic in linear age (table only)"}}},
           "set_labels": {}, "n": {}}
    put("fit_linear", row)
    for spec, name in (("tl.term", "Transporter function lags the transcripts so the typical switch falls at term"),
                       ("ts.45", "Pure 45-week time shift of the typical KCC2 curve (no stretch)")):
        sp = s75["specs"].get(spec, {})
        qs = ("typ_ratio", "D_clock", "D_M", "R", "F_lag") if spec == "tl.term" else ("D_clock", "D_M", "R", "F_lag")
        row = {"spec": spec, "name": name, "status": "added later",
               "first_run": {"date": "2 December 2026 (this update; PLAN.md section 7.5)",
                             "prompt": "translation-lag and schedule checks"},
               "sets": {"D20": {safe(q): cell75("D20", spec, q) for q in qs},
                        "F20": {safe(q): cell75("F20", spec, q) for q in qs}},
               "set_labels": {"D20": LABEL["D20"], "F20": LABEL["F20"]}, "n": {"D20": n_summary75(sp.get("n", {}))}}
        row["sets"]["D20"]["key_onset_shift_wk"] = {"value": (sp.get("schedule") or {}).get("onset_shift_wk"),
                                                    "source": f"exp75r:sets.D20.specs.{spec}.schedule.onset_shift_wk"}
        row["checks"] = {"exp75_checks_all_pass": ptr_or_none("exp75chk:all_gates_pass")}
        put(safe(spec), row)
    return {"title": "Every Part I specification run from the declaration onward (exp70 to exp75)",
            "entry_rule": "every Part I specification that was run in exp70, exp70x and exp71 to exp75 enters, whatever "
                          "its result; declared rows first; rows added later carry the date of their results file and "
                          "their prompt as the files show it; an archived specification that was rerun keeps one row, "
                          "with its archived value and its flaw (PLAN.md 10.1). Part II runs (run 2, run 3, exp71 "
                          "Controls 4 and 5, exp72b, exp72c Part 1, exp73b) are outside this table; the decoding "
                          "battery is in its own table. The table is not called complete beyond this scope.",
            "n_specs": len(order), "order": order, "rows": rows}


def summary_lists(table, set_name) -> dict:
    """PLAN.md 10.1: built from F20 calls; in Phase 1 the same lists on D20, labelled."""
    out = {"set": set_name, "label": LABEL.get(set_name), "D_clock_not_remains": [], "D_M_not_remains": [],
           "R_not_removed": [], "degraded_reference": []}
    for rid in table["order"]:
        row = table["rows"][rid]
        if row["status"] == "declared":
            continue
        c = row["sets"].get(set_name) or {}
        for col, lst, bad in (("D_clock", "D_clock_not_remains", "remains"), ("D_M", "D_M_not_remains", "remains")):
            q = c.get(col)
            if isinstance(q, dict) and q.get("status") == "ok" and q.get("call") and q.get("call") != bad:
                out[lst].append({"row": rid, "spec": row["spec"], "call": q["call"]})
        q = c.get("R")
        if isinstance(q, dict) and q.get("status") == "ok" and q.get("call") and q.get("call") != "removed":
            out["R_not_removed"].append({"row": rid, "spec": row["spec"], "call": q["call"]})
        q = c.get("typ_ratio")
        if isinstance(q, dict) and q.get("degraded_reference"):
            out["degraded_reference"].append({"row": rid, "spec": row["spec"]})
    return out


def differ_list(table) -> list:
    out = []
    for rid in table["order"]:
        row = table["rows"][rid]
        d, f = row["sets"].get("D20") or {}, row["sets"].get("F20") or {}
        for col, q in d.items():
            qf = f.get(col)
            if isinstance(q, dict) and isinstance(qf, dict) and q.get("call") and qf.get("call") \
                    and q["call"] != qf["call"]:
                out.append({"row": rid, "spec": row["spec"], "quantity": col, "D20": q["call"], "F20": qf["call"]})
    return out


def call_counts(table, set_name) -> dict:
    by = {}
    for rid in table["order"]:
        for col, q in (table["rows"][rid]["sets"].get(set_name) or {}).items():
            if isinstance(q, dict) and q.get("call"):
                by[q["call"]] = by.get(q["call"], 0) + 1
    return {"n_calls_in_this_table": sum(by.values()), "by_call": by}


# ----------------------------------------------------------------------------------------------------------------- #
# derived and copied rules; the P-value index
# ----------------------------------------------------------------------------------------------------------------- #
def rules_copy(r74, r75, set_name, pre74, pre75) -> dict:
    s74, s75 = r74["sets"][set_name], r75["sets"][set_name]
    out = {"label": LABEL[set_name]}
    out["holds"] = {safe(k): dict(v, source=f"{pre74}:sets.{set_name}.holds.{k}") for k, v in s74["holds"].items()
                    if not k.startswith("_")}
    out["account"] = dict(s74["account"], source=f"{pre74}:sets.{set_name}.account")
    out["exp74_call_counts"] = dict(s74["call_counts"], source=f"{pre74}:sets.{set_name}.call_counts")
    ad = s75["adult"]
    out["adult_smallest_removing_gain"] = dict(ad["smallest_removing_gain"],
                                               source=f"{pre75}:sets.{set_name}.adult.smallest_removing_gain")
    out["adult_lasting_rule"] = {q: dict(v, source=f"{pre75}:sets.{set_name}.adult.lasting_rule.{q}")
                                 for q, v in ad["lasting_rule"].items()}
    out["nkcc1_levels_remaining"] = dict(s75["nkcc1_levels_remaining"],
                                         source=f"{pre75}:sets.{set_name}.nkcc1_levels_remaining")
    out["exp75_n_calls"] = s75.get("n_calls")
    out["exp75_n_calls_differ_under_percentile"] = s75.get("n_calls_differ_under_percentile")
    # the removed share of E->E synapses in the typical network: 1 - alive share (an affine map; BCa bounds map over)
    alive = {}
    for spec in ("iso.g25", "caps.pre60", "early24", "unif", "unif.unscaled", "iso.u60", "pcp.p60"):
        q = (s74["specs"].get(spec, {}).get("q", {}) or {}).get("alive_share.typ")
        if isinstance(q, dict) and q.get("status") == "ok":
            alive[safe(spec)] = {"alive_point": q["point"], "removed_point": 1 - q["point"],
                                 "removed_lo": 1 - q["gov95"][1], "removed_hi": 1 - q["gov95"][0],
                                 "source": f"{pre74}:sets.{set_name}.specs.{spec}.q.alive_share.typ"}
    out["ee_removed_share_typ"] = alive
    return out


P_VALUES = [
    {"where": "Supplementary Note S1, exp43 (age by diagnosis interaction)", "value_key": "exp43 interaction P",
     "test": "two-sided t test of the DX:AGEc coefficient in ordinary least squares, y ~ DX * AGEc + SEX + C(SITE) "
             "(+ fd)", "script": "the exp43 analysis script (archived)"},
    {"where": "Supplementary Note S1, exp44 (cortical ALFF ratio)", "value_key": "exp44 DX P",
     "test": "two-sided t test of the DX coefficient in ordinary least squares on log cortical ALFF, ~ DX + AGE + SEX + "
             "C(SITE) + fd", "script": "the exp44 analysis script (archived)"},
    {"where": "Supplementary Note S2, exp46 Spearman trend", "value_key": "exp46:exp4_onset_sweep.inverted_u_tests."
     "monotone_beyond_group_best.p_rho_vs_zero", "test": "one-sample t test of the six per-seed Spearman rho values "
     "against 0 (scipy.stats.ttest_1samp)", "script": "experiments/exp46 (archived)"},
    {"where": "Supplementary Note S2, exp46 latest onset", "value_key": "exp46 latest-onset P",
     "test": "one-sample t test of the six per-seed recoveries against 0", "script": "experiments/exp46 (archived)"},
    {"where": "Table S10, decoding battery", "value_key": "battery.rows.<row>.p_raw, p_holm, p_bonf",
     "test": "two-sided paired t test on the per-seed differences (df = 19); Holm and Bonferroni over m",
     "script": "experiments/exp75_tables.py"},
    {"where": "Supplementary Table S2(a), declared survival claims", "value_key": "exp70read:verdicts.test1."
     "secondary_survival_holm", "test": "declared one-sided bootstrap P (share of resamples with F <= 1/3), Holm at "
     "alpha = 0.025 over the two survival claims only", "script": "analysis/exp70_reading.py"},
]


# ----------------------------------------------------------------------------------------------------------------- #
# main
# ----------------------------------------------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kat", action="store_true")
    ap.add_argument("--sets", default="D20")
    ap.add_argument("--exp74-f20", default=os.path.join(RES, "exp74_reading_D20_F20_D40.json"))
    ap.add_argument("--exp75-f20", default=os.path.join(RES, "exp75_reading_F20.json"))
    ap.add_argument("--markdown", metavar="TABLES_JSON")
    ap.add_argument("--prefix", default="exp75t")
    a = ap.parse_args()
    if a.markdown:
        return markdown(a.markdown, a.prefix)
    k = kat()
    ok = all(k.values())
    for name, v in k.items():
        print(f"known-answer test {name}: {'PASS' if v else 'FAIL'}")
    print(f"known-answer tests: {'PASS' if ok else 'FAIL'}; script SHA-256 {sha256_file(os.path.abspath(__file__))}")
    if not ok:
        sys.exit("STOPPED: a known-answer test failed; no reading file was read")
    if a.kat:
        return
    gate = R74.plan_gate()
    env = env_gate()
    t0 = time.time()
    sets = [s.strip() for s in a.sets.split(",") if s.strip()]
    if sets not in (["D20"], ["D20", "F20"]):
        sys.exit("REFUSED: --sets must be D20 or D20,F20")
    reg = R74.Registry()
    out = {"experiment": "exp75_tables", "role": ROLE, "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "stamps": dict(gate, **env, **git_stamps(), script="experiments/exp75_tables.py",
                          script_sha256=sha256_file(os.path.abspath(__file__)),
                          statistics_module="experiments/exp74_reading.py",
                          statistics_module_sha256=sha256_file(R74.__file__)),
           "known_answer_tests": k, "sets": sets, "labels": LABEL,
           "note": "Calls, bands and rules are copied from the readings, which apply "
                   "PLAN.md sections 8 and 9 directly. D20 values are labelled '" +
                   LABEL["D20"] + "'; conclusions about the added-later conditions rest on F20 (PLAN.md 9.3)."}
    try:
        d20 = declared_seeds()[:20]
        r74, r75 = load("exp74r"), load("exp75r")
        check_order(r74["sets"]["D20"]["seeds"], d20, "exp74 reading D20 seeds")
        for s in ("plan_sha256", "amendments_sha256", "lock_sha256"):
            if r74["stamps"].get(s) != gate[s]:
                raise R74.Stop(f"exp74 reading: stamp {s} differs from the plan gate")
        if r75["stamps"].get("plan_sha256") != gate["plan_sha256"]:
            raise R74.Stop("exp75 reading: plan hash differs")
        r74f = r75f = None
        if "F20" in sets:
            f20 = fresh_seeds()
            r74f, r75f = load(os.path.abspath(a.exp74_f20)), load(os.path.abspath(a.exp75_f20))
            check_order(r74f["sets"]["F20"]["seeds"], f20, "exp74 reading F20 seeds")
            same = all(json.dumps(r74f["sets"]["D20"]["specs"][sp]["q"], sort_keys=True) ==
                       json.dumps(r74["sets"]["D20"]["specs"][sp]["q"], sort_keys=True)
                       for sp in r74["sets"]["D20"]["specs"])
            out["phase2_D20_identical_to_phase1"] = {"exp74": bool(same)}
            same75 = all(abs((r75f["D20_quantities"].get(kq) or {}).get("point", float("nan")) - v["point"]) == 0
                         for kq, v in r75["quantities"].items() if kq.startswith("exp75|D20|")
                         and isinstance(v, dict) and v.get("point") is not None)
            out["phase2_D20_identical_to_phase1"]["exp75"] = bool(same75)
        thr = {"D20": thresholds("D20", d20, gate, reg)}
        if "F20" in sets:
            thr["F20"] = thresholds("F20", fresh_seeds(), gate, reg)
        out["fisher"] = fisher_table(reg)
        out["battery"] = battery(reg)
        out["archived"] = archived(reg)
        tab = one_table(sets, r74, r75, r74f, r75f, thr)
        tab["call_counts"] = {s: call_counts(tab, s) for s in sets}
        tab["summary_lists"] = {s: summary_lists(tab, s) for s in sets}
        tab["summary_lists"]["governing"] = ("F20 (PLAN.md 10.1, 9.3)" if "F20" in sets else
                                             "the F20 lists are [PENDING: fresh seeds]; the D20 lists are shown, labelled")
        tab["differ_D20_F20"] = differ_list(tab) if "F20" in sets else PENDING_F20
        out["one_table"] = tab
        out["rescue_shares"] = rescue_shares(sets, r74, r74f)
        out["derived"] = {"thresholds_below_cap": thr,
                          "rules_D20": rules_copy(r74, r75, "D20", "exp74r", "exp75r")}
        if "F20" in sets:
            out["derived"]["rules_F20"] = rules_copy(r74f, r75f, "F20", "exp74r2", "exp75rf")
        out["p_values"] = P_VALUES
        out["inputs_sha256"] = dict(sorted(INPUTS.items()))
        out["keys"] = sorted(reg.keys)
    except R74.Stop as e:
        sys.exit(f"STOPPED: {e}")
    out["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out["wall_s"] = time.time() - t0
    name = "exp75_tables.json" if sets == ["D20"] else "exp75_tables_D20_F20.json"
    data = json.dumps(R74._san(out), allow_nan=False, indent=1).encode()
    target = write_new(os.path.join(RES, name), data)
    print(f"wrote {os.path.relpath(target, ROOT)}: {out['one_table']['n_specs']} rows; battery m = "
          f"{out['battery']['m']}; {len(reg.keys)} new interval keys; {out['wall_s']:.0f} s")


# ----------------------------------------------------------------------------------------------------------------- #
# markdown: the paper's tables, with provenance tags (validate_provenance and validate_values read them)
# ----------------------------------------------------------------------------------------------------------------- #
MINUS = "−"


def fx(x, nd=3):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    x = float(x)
    if x != 0 and abs(x) < 0.01 and nd == 3:
        s = f"{x:.2g}"
        if "e" in s:
            s = f"{x:.6f}".rstrip("0")
    else:
        s = f"{x:.{nd}f}"
    return s.replace("-", MINUS)


QUESTIONS = [   # (spec prefix, the question in plain words); the first match wins
    ("iso.g25.settled", "Does the postnatal-only matched loss survive once the 46-pcw splice is settled?"),
    ("iso.u60.settled", "The same on the uniform grid"),
    ("split.g25.settled", "Does the postnatal-only loss survive once the splice is settled (structured input)?"),
    ("unif.settled", "The same on the uniform grid"),
    ("iso.", "Does the deficit need structured, stimulus-like input before birth?"),
    ("swap.", "Which part of the network state at 46 pcw carries the postnatal-only loss (diagnosis of the splice)?"),
    ("split.", "Which period, before or after 46 pcw, carries the deficit?"),
    ("unif.unscaled", "How much does the unscaled pruning on the uniform grid change the result?"),
    ("unif", "Do the results depend on the uneven spacing of the standard age grid?"),
    ("caps.", "Does keeping immature GABA below the spike threshold remove the deficit?"),
    ("homeo.", "Do faster or finer-grained homeostats remove the deficit?"),
    ("clamp.bistab", "Is the uncapped prenatal network bistable under a slow threshold homeostat?"),
    ("clamp.", "Can a damped clamp hold prenatal firing at its targets, and what deficit is left?"),
    ("stp.", "Does short-term synaptic depression change the deficit?"),
    ("pcp.", "Does the result hold if the critical period is postnatal?"),
    ("early24", "Does an earlier sensory onset change the deficit?"),
    ("dose15", "Does a 15-week delay at matched plasticity leave a deficit?"),
    ("adult.", "Does a little adult plasticity remove the deficit?"),
    ("nkcc1.", "How does the deficit depend on the NKCC1 level?"),
    ("fit.", "How does the deficit depend on the transcript fit behind the chloride schedule?"),
    ("tl.term", "What if transporter function lags the transcripts so that the typical switch falls at term?"),
    ("ts.45", "What if the delay is a pure time shift, without stretching the curve?"),
]


def question(spec: str) -> str:
    for pre, q in QUESTIONS:
        if spec.startswith(pre):
            return q
    return "—"


def markdown(tables_json: str, prefix: str):
    T = json.load(open(tables_json))
    P = prefix
    L = []

    def tag(path, fields=("point", "lo", "hi")):
        return f"<!-- {P}:{path}.{fields[0]}" + "".join(f",.{f}" for f in fields[1:]) + " -->"

    def iv(q, path, call=True, band=False):
        if not isinstance(q, dict):
            return "n/a"
        if q.get("status") == "pending":
            return PENDING_F20
        if q.get("status") != "ok":
            return q.get("status") or "n/a"
        s = f"{fx(q['point'])} [{fx(q['lo'])}, {fx(q['hi'])}]"
        if call and q.get("call"):
            s += f"; {q['call']}"
            nt = str(q.get("notes") or "")
            if "by at least 0.08" in nt:      # PLAN 9.1: the second note implies the first; print it once
                nt = "(arm sharper than typical by at least 0.08)"
            if nt:
                s += f" {nt}"
        not_int = q.get("interpretation") and "not interpreted" in str(q.get("interpretation"))
        if band and q.get("band") and not (not_int and "not interpreted" in str(q.get("band"))):
            s += f"; band {q['band']}"
        if not_int:
            s += "; not interpreted (rule 8.4)"
        if q.get("clamp_invalid") and "clamp invalid" not in s:
            s += f"; {q['clamp_invalid']}"
        return s + " " + tag(path)

    def val(v, path, nd=1):
        if not isinstance(v, dict) or v.get("value") is None:
            return "n/a"
        x = v["value"]
        if isinstance(x, (bool, str)):
            return f"{fx(x) if isinstance(x, bool) else x} <!-- {P}:{path}.value -->"
        return f"{fx(x, nd)} <!-- {P}:{path}.value -->"

    tab = T["one_table"]
    rows = tab["rows"]
    sets = T["sets"]
    f20 = "F20" in sets
    L.append("<!-- generated by experiments/exp75_tables.py --markdown; do not edit by hand -->")
    # ---- S2(h) Fisher
    L.append("\n@@S2h@@\n")
    L.append("| Arm | Cells | Mean level (deg⁻²) | Loss against typical (declared 95% percentile interval) | BCa 95% "
             "interval | Seeds below typical (of 40) |")
    L.append("|---|---|---|---|---|---|")
    F = T["fisher"]
    for a in FISHER_ARMS:
        for n in FISHER_N:
            m = F["mean"].get(f"{a}_{n}", {})
            mt = f"{fx(m.get('point'), 4)} {tag(f'fisher.mean.{a}_{n}', ('point',))}" if m.get("status") == "ok" else "n/a"
            if a == "typ":
                L.append(f"| typ | {n} | {mt} | reference | reference | reference |")
                continue
            q = F["loss"][f"{a}_{n}"]
            L.append(f"| {a} | {n} | {mt} | {fx(q['point'])} [{fx(q['lo'])}, {fx(q['hi'])}] "
                     f"{tag(f'fisher.loss.{a}_{n}')} | [{fx(q['bca_lo'])}, {fx(q['bca_hi'])}] "
                     f"{tag(f'fisher.loss.{a}_{n}', ('bca_lo', 'bca_hi'))} | {q['n_below_typ']} "
                     f"{tag(f'fisher.loss.{a}_{n}', ('n_below_typ',))} |")
    L.append(f"\nNull per-seed values: {F['n_null_total']} <!-- {P}:fisher.n_null_total -->.")
    # ---- S3(d) A4c rows
    L.append("\n@@S3d@@\n")
    r = rows["decl_A4"]
    c = r["sets"].get("D40c", {})
    L.append("| Quantity, corrected input (40 declared networks) | Estimate (declared 95% percentile interval) | BCa "
             "95% interval | Reading |")
    L.append("|---|---|---|---|")
    for col, lab in (("D_clock", "Clock deficit, H_clock against H_typ"), ("F_lag", "F_H′, the share left under "
                     "onset-locked closure"), ("D_M", "D′_M,H, delayed chloride at the typical gain")):
        q = c.get(col, {})
        read = ("Band " + str((c.get("band") or {}).get("value")) + f" <!-- {P}:one_table.rows.decl_A4.sets.D40c.band"
                ".value -->" if col == "F_lag" else "Descriptive")
        L.append(f"| {lab} | {iv(q, f'one_table.rows.decl_A4.sets.D40c.{col}', call=False)} | "
                 f"[{fx(q.get('bca_lo'))}, {fx(q.get('bca_hi'))}] "
                 f"{tag(f'one_table.rows.decl_A4.sets.D40c.{col}', ('bca_lo', 'bca_hi'))} | {read} |")
    L.append(f"\nThe corrected delay d′_m was {val(c.get('key_d_m'), 'one_table.rows.decl_A4.sets.D40c.key_d_m', 2)} "
             "weeks.")
    # ---- S3(h) threshold row
    L.append("\n@@S3h@@\n")
    th = T["derived"]["thresholds_below_cap"]["D20"]["q"]
    parts = []
    for arm in N4_ARMS:
        cells = ", ".join(f"{fx(th[f'{arm}_{safe(g)}']['point'])} "
                          f"{tag(f'derived.thresholds_below_cap.D20.q.{arm}_{safe(g)}', ('point',))}"
                          for g in N4_AGES[:3])
        parts.append(f"{arm.replace('_cap', '')}: {cells}")
    L.append("| Share of excitatory thresholds below −50.5 mV at 20, 23.8 and 28.3 pcw, capped delayed arms (first 20 "
             "declared networks) | " + "; ".join(parts) + " | Recorded after the run (rerun n4.cap505; Table S9) |")
    # ---- S9
    L.append("\n@@S9@@\n")
    L.append(f"Rows: {tab['n_specs']} <!-- {P}:one_table.n_specs -->. Declared rows come first; every other row was "
             "added after the declared run. Each interval is the governing 95% interval: the declared percentile "
             "interval at n = 40, BCa at n = 20 (PLAN.md 8.3). Calls follow the frozen rule (remains: D ≥ 0.08 and "
             "lower bound above 0; removed: 90% interval inside ±0.08; partly otherwise). The columns for the 20 new "
             "networks drawn after the plan was fixed (F20) are " + ("filled." if f20 else PENDING_F20 + "."))
    f20col, f20sep = ("", "") if f20 else (" F20 (20 new networks) |", "---|")
    SETLAB = {"D40": "D40", "D40c": "D40, corrected input", "D20": "D20", "F20": "F20"}

    def setlist(row):
        out = [s for s in ("D40", "D40c", "D20") if isinstance(row["sets"].get(s), dict)
               and row["sets"][s].get("status") != "not run" and row["sets"][s]]
        if f20 and isinstance(row["sets"].get("F20"), dict):
            out.append("F20")
        return out

    def last(row, s):
        if f20:
            return ""
        return f" {PENDING_F20} |" if (s == "D20" and "F20" in row["sets"]) else " — |"

    def disp(row, k):
        return (row.get("display") or {}).get(k, k)

    L.append("\n**(a) Declared specifications (40 declared networks), with the first 20 declared networks where the "
             "update reran or reread them.**\n")
    L.append("| Row | Set | D_clock | D_M | R | F (lag) and band | Key quantity |" + f20col)
    L.append("|---|---|---|---|---|---|---|" + f20sep)
    for rid in tab["order"]:
        row = rows[rid]
        if row["status"] != "declared":
            continue
        for s in setlist(row):
            c = row["sets"][s]
            base = f"one_table.rows.{rid}.sets.{s}"
            band = c.get("band") or {}
            fl = iv(c.get("F_lag"), f"{base}.F_lag", call=False) if c.get("F_lag") else "—"
            if band.get("value") and c.get("F_lag"):
                fl += f"; band {band['value']} <!-- {P}:{base}.band.value -->"
            elif c.get("F_lag") and (c["F_lag"] or {}).get("band"):
                fl += f"; band {c['F_lag']['band']}"
            keys = [k for k in c if k.startswith("key_")]
            kq = "; ".join(f"{k[4:]}: " + (iv(c[k], f'{base}.{k}', call=False) if "point" in c[k] or
                                           c[k].get("status") in ("pending", "ok", "not available")
                                           else val(c[k], f'{base}.{k}', 2)) for k in keys) or "—"
            L.append(f"| {row['name']} | {SETLAB[s]} | "
                     f"{iv(c.get('D_clock'), f'{base}.D_clock') if c.get('D_clock') else '—'} | "
                     f"{iv(c.get('D_M'), f'{base}.D_M') if c.get('D_M') else '—'} | "
                     f"{iv(c.get('R'), f'{base}.R') if c.get('R') else '—'} | {fl} | {kq} |" + last(row, s))
    L.append("\n**(b) Specifications added later, rerun with the repaired harness (exp74).**\n")
    L.append("| Spec | Set | Typical against declared typical | D_clock | D_M | R | F (lag) | Key quantity |" + f20col)
    L.append("|---|---|---|---|---|---|---|---|" + f20sep)
    for rid in tab["order"]:
        row = rows[rid]
        if row["status"] == "declared" or row["spec"].startswith(("adult.", "nkcc1.", "fit.", "tl.", "ts.")):
            continue
        for s in setlist(row):
            c = row["sets"][s]
            base = f"one_table.rows.{rid}.sets.{s}"
            tr = c.get("typ_ratio")
            trs = (iv(tr, f"{base}.typ_ratio", call=False) + ("; degraded reference" if (tr or {}).get(
                "degraded_reference") else "")) if tr and tr.get("status") not in ("not run", None) else "—"
            keys = [k for k in c if k not in ("typ_ratio", "D_clock", "D_M", "R", "F_lag", "descriptive",
                                              "clamp_valid")]
            kq = "; ".join(f"{disp(row, k)}: {iv(c[k], f'{base}.{k}')}" for k in keys if isinstance(c[k], dict)) \
                or "—"
            if "clamp_valid" in c:
                kq += f"; clamp valid: {fx(c['clamp_valid']['value'])} <!-- {P}:{base}.clamp_valid.value -->"
            if "descriptive" in c:
                kq = "descriptive (Supplementary Note S3)"
            fl = iv(c.get("F_lag"), f"{base}.F_lag", call=False, band=True) if c.get("F_lag") and \
                c["F_lag"].get("status") != "not run" else "—"
            cells = [iv(c.get(x), f"{base}.{x}") if c.get(x) and c[x].get("status") != "not run" else "—"
                     for x in ("D_clock", "D_M", "R")]
            L.append(f"| {row['spec']}: {row['name']} | {s} | {trs} | {cells[0]} | {cells[1]} | {cells[2]} | {fl} | "
                     f"{kq} |" + last(row, s))
    L.append("\n**(c) Adult plasticity after development (exp75; 120 adult epochs at gain η).** D against the typical "
             "network after the same epochs (primary); D0 against the typical network after 120 epochs at gain 0 "
             "(secondary).\n")
    L.append("| Gain η | Set | D_clock | D_M | D0_clock | D0_M | Typical network's own change |" + f20col)
    L.append("|---|---|---|---|---|---|---|" + f20sep)
    for tag_ in ETA_TAGS:
        rid = safe(f"adult.{tag_}")
        for s in setlist(rows[rid]):
            c = rows[rid]["sets"].get(s, {})
            base = f"one_table.rows.{rid}.sets.{s}"
            L.append(f"| {tag_[3:]} | {s} | " + " | ".join(iv(c.get(x), f"{base}.{x}", call=(x != "typ_change"))
                                                       for x in ("D_clock", "D_M", "D0_clock", "D0_M", "typ_change"))
                     + " |" + last(rows[rid], s))
    L.append("\n**(d) The NKCC1 level (exp75).**\n")
    L.append("| NKCC1 | Set | Onset shift (weeks) | D_clock | D_M | R |" + f20col)
    L.append("|---|---|---|---|---|---|" + f20sep)
    for spec in NK_SPECS:
        rid = safe(spec)
        for s in setlist(rows[rid]):
            c = rows[rid]["sets"].get(s, {})
            base = f"one_table.rows.{rid}.sets.{s}"
            on = val(c.get("key_onset_shift_wk"), f"{base}.key_onset_shift_wk", 1) if s == "D20" else "—"
            L.append(f"| {rows[rid]['name'].replace('NKCC1 ', '')} | {s} | {on} | " +
                     " | ".join(iv(c.get(x), f"{base}.{x}") for x in ("D_clock", "D_M", "R")) + " |" +
                     last(rows[rid], s))
    L.append("\n**(e) Transcript fits, the term-age lag and the pure time shift (exp75).**\n")
    L.append("| Spec | Set | Typical KCC2 midpoint (pcw) | Onset shift (weeks) | D_clock | D_M | R |" + f20col)
    L.append("|---|---|---|---|---|---|---|" + f20sep)
    for spec in FIT_SPECS + ("tl.term", "ts.45"):
        rid = safe(spec)
        for s in setlist(rows[rid]):
            c = rows[rid]["sets"].get(s, {})
            base = f"one_table.rows.{rid}.sets.{s}"
            mid = val(c.get("key_kcc2_midpoint_pcw"), f"{base}.key_kcc2_midpoint_pcw", 1) if s == "D20" and \
                c.get("key_kcc2_midpoint_pcw") else "—"
            on = val(c.get("key_onset_shift_wk"), f"{base}.key_onset_shift_wk", 1) if s == "D20" else "—"
            L.append(f"| {spec} | {s} | {mid} | {on} | " +
                     " | ".join(iv(c.get(x), f"{base}.{x}") for x in ("D_clock", "D_M", "R")) + " |" +
                     last(rows[rid], s))
    lin = rows["fit_linear"]["sets"]["FIT0"]["key_kcc2_midpoint_pcw"]
    L.append(f"| fit.linear (not simulated; logistic in linear age) | — | "
             f"{val(lin, 'one_table.rows.fit_linear.sets.FIT0.key_kcc2_midpoint_pcw')} | — | — | — | — |" +
             ("" if f20 else " — |"))
    L.append("\n**(f) Index of every row added later: the question it asked, the date of its results file, its "
             "archived value, the flaw named and its checks.** The date is that of the stored results file; no log of "
             "the archived runs exists, so a run may be earlier. The question is the one the script header states, in "
             "plain words.\n")
    L.append("| Spec | Question (plain words) | Results file written (UTC) | Archived value (95% interval) | Flaw "
             "named | Checks |")
    L.append("|---|---|---|---|---|---|")
    for rid in tab["order"]:
        row = rows[rid]
        if row["status"] == "declared":
            continue
        fr = row.get("first_run", {})
        date = fr.get("results_file_written_utc") or fr.get("date") or "—"
        ar = row.get("archived") or {}
        av = []
        for col in ("D_clock", "D_M", "key"):
            if isinstance(ar.get(col), dict):
                q = ar[col]
                nm = {"key": ar.get("key_name", "key quantity")}.get(col, col)
                av.append(f"{nm}: {fx(q['point'])} [{fx(q.get('lo'))}, {fx(q.get('hi'))}] <!-- "
                          f"{q['source']}.point,.lo,.hi -->")
        if ar.get("note"):
            av.append(ar["note"])
        ch = row.get("checks") or {}
        cs = []
        acmp = ch.get("archive_comparison")
        if isinstance(acmp, dict) and "max_abs_diff" in acmp:
            cs.append(f"largest difference from the archive {fx(acmp['max_abs_diff'], 6)}" +
                      ("; gate passed" if acmp.get("gate") and acmp.get("passed") else ""))
        elif isinstance(acmp, dict) and "largest_abs_diff" in acmp:
            cs.append(f"largest difference from the archive {fx(acmp['largest_abs_diff'], 6)}")
        elif isinstance(acmp, dict):
            for kk, vv in acmp.items():
                if isinstance(vv, dict) and "max_abs_diff" in vv:
                    cs.append(f"{kk}: largest difference from the archive {fx(vv['max_abs_diff'], 6)}")
        if ch.get("N_checks_all_pass") is True:
            cs.append("null checks of PLAN.md section 5 passed")
        if ch.get("exp75_checks_all_pass") is True:
            cs.append("block 1 checks of PLAN.md section 7 passed")
        if ch.get("swap_checks"):
            cs.append("swap checks N1, N2, N2b and N3 passed")
        for s in ("D20",):
            cv = (row["sets"].get(s) or {}).get("clamp_valid")
            if isinstance(cv, dict):
                cs.append(f"clamp valid on {s}: {fx(cv.get('value'))}")
        L.append(f"| {row['spec']} | {question(row['spec'])} | {date} | {'; '.join(av) or '—'} | "
                 f"{row.get('flaw') or '—'} | {'; '.join(cs) or '—'} |")
    L.append("\n**(g) Counts and summary lists.**\n")
    for s in sets:
        rc = T["derived"].get(f"rules_{s}", {})
        c74, n75 = rc.get("exp74_call_counts", {}), rc.get("exp75_n_calls")
        L.append(f"- {s} ({LABEL[s]}): the readings made {c74.get('n_calls')} calls (exp74) and {n75} calls (exp75); "
                 f"{c74.get('n_differ_under_percentile')} and {rc.get('exp75_n_calls_differ_under_percentile')} of them "
                 f"would differ under the percentile interval <!-- {P}:derived.rules_{s}.exp74_call_counts.n_calls,"
                 f".n_differ_under_percentile --><!-- {P}:derived.rules_{s}.exp75_n_calls --><!-- {P}:derived.rules_{s}"
                 f".exp75_n_calls_differ_under_percentile -->. This table shows {tab['call_counts'][s]['n_calls_in_this_table']} "
                 f"of them <!-- {P}:one_table.call_counts.{s}.n_calls_in_this_table -->: " +
                 ", ".join(f"{k} {v}" for k, v in sorted(tab["call_counts"][s]["by_call"].items())) + ".")
    sl = tab["summary_lists"]
    for s in sets:
        lst = sl[s]
        L.append(f"- On {s}, rows where the call of D_clock is not 'remains': "
                 f"{', '.join(x['spec'] + ' (' + x['call'] + ')' for x in lst['D_clock_not_remains']) or 'none'}.")
        L.append(f"- On {s}, rows where the call of D_M is not 'remains': "
                 f"{', '.join(x['spec'] + ' (' + x['call'] + ')' for x in lst['D_M_not_remains']) or 'none'}.")
        L.append(f"- On {s}, rows where the call of R is not 'removed': "
                 f"{', '.join(x['spec'] + ' (' + x['call'] + ')' for x in lst['R_not_removed']) or 'none'}.")
        L.append(f"- On {s}, rows flagged 'degraded reference' (typical sharpness at least 8% below the declared "
                 f"typical): {', '.join(x['spec'] for x in lst['degraded_reference']) or 'none'}.")
    if not f20:
        L.append(f"- The same four lists on F20, which govern, and the rows whose D20 and F20 calls differ: {PENDING_F20}.")
    else:
        L.append("- Rows whose D20 and F20 calls differ: " + (", ".join(
            f"{x['spec']} {x['quantity']} ({x['D20']} on D20, {x['F20']} on F20)" for x in tab["differ_D20_F20"])
            or "none") + ".")
    # ---- S9 thresholds part
    L.append("\n**(h) Spike thresholds under the declared N4 cap (n4.cap505).** Mean share of excitatory cells whose "
             "threshold lies below −50.5 mV at the end of each age, with its BCa 95% interval over seeds.\n")
    for s in [x for x in sets]:
        th = T["derived"]["thresholds_below_cap"].get(s)
        if not th or th.get("status") == "not available":
            continue
        L.append(f"| Arm ({s}) | 20 pcw | 23.8 pcw | 28.3 pcw | 45.8 pcw |")
        L.append("|---|---|---|---|---|")
        for arm in N4_ARMS:
            L.append(f"| {arm} | " + " | ".join(iv(th["q"][f"{arm}_{safe(g)}"],
                                                    f"derived.thresholds_below_cap.{s}.q.{arm}_{safe(g)}", call=False)
                                                 for g in N4_AGES) + " |")
    # ---- S9 part (i): every share and rescue quantity
    RS = T.get("rescue_shares") or {}
    L.append("\n**(i) Every share and rescue quantity of the rerun specifications, with its 95% interval.** "
             "Denominators are not shown; a ratio whose denominator's lower 95% bound is below 0.08 of typical "
             "sharpness is not interpreted (rule 8.4). Definitions are in experiments/exp74_reading.py.\n")
    L.append("| Spec | Quantity | In plain words | Set | Estimate [95% interval] |" + f20col)
    L.append("|---|---|---|---|---|" + f20sep)
    for s_ in [x for x in ("D40", "D20", "F20") if x in RS.get("sets", {}) and (x != "F20" or f20)]:
        for sid in RS["order"][s_]:
            ent = RS["sets"][s_][sid]
            for qid, c in ent["q"].items():
                base = f"rescue_shares.sets.{s_}.{sid}.q.{qid}"
                pend = "" if f20 else (f" {PENDING_F20} |" if s_ == "D20" else " — |")
                L.append(f"| {ent['spec']} | {c['quantity']} | {c['label']} | {s_} | "
                         f"{iv(c, base, call=bool(c.get('call')))} |" + pend)
    # ---- S10 battery
    B = T["battery"]
    L.append("\n@@S10@@\n")
    L.append(f"Comparisons in the family: m = {B['m']} <!-- {P}:battery.m -->. Losses of at least 0.10 with a BCa lower "
             f"bound above 0 (no correction): {B['counts']['delta_ge_0.10_bca_lower_above_0_no_correction']} "
             f"<!-- {P}:battery.counts.delta_ge_0.10_bca_lower_above_0_no_correction -->. Losses of at least 0.10 with "
             f"a Holm-adjusted P below 0.05 (with correction): "
             f"{B['counts']['delta_ge_0.10_holm_p_below_0.05_with_correction']} "
             f"<!-- {P}:battery.counts.delta_ge_0.10_holm_p_below_0.05_with_correction -->. Excluded as duplicates of "
             "the full-population accuracy: " + "; ".join(f"{e['file']} {e['condition']} {e['metric']}"
                                                         for e in B["excluded_duplicates"]) + ".")
    L.append("\n| File | Condition | Metric | Arm | δ [BCa 95%] | t (df) | P raw | P Holm | P Bonferroni | Range rule |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for rid in B["order"]:
        q = B["rows"][rid]
        base = f"battery.rows.{rid}"
        L.append(f"| {q['file']} | {q['condition']} | {q['metric']} | {q['arm']} | {fx(q['point'])} [{fx(q['lo'])}, "
                 f"{fx(q['hi'])}] {tag(base)} | {fx(q['t'], 2)} ({q['df']}) | {fmt_p(q['p_raw'])} | "
                 f"{fmt_p(q['p_holm'])} | {fmt_p(q['p_bonf'])} {tag(base, ('p_raw', 'p_holm', 'p_bonf'))} | "
                 f"{q['range_rule']} |")
    # ---- S11 archived
    A = T["archived"]["items"]
    L.append("\n@@S11@@\n")
    L.append("| Quantity | Seeds | Mean (s.d.) | BCa 95% interval | t 95% interval |")
    L.append("|---|---|---|---|---|")
    for name, q in A.items():
        base = f"archived.items.{name}"
        L.append(f"| {arch_label(name)} | {q['n']} | {fx(q['mean'])} ({fx(q['sd'])}) {tag(base, ('mean', 'sd'))} | "
                 f"[{fx(q['lo'])}, {fx(q['hi'])}] {tag(base, ('lo', 'hi'))} | [{fx(q['t_lo'])}, {fx(q['t_hi'])}] "
                 f"{tag(base, ('t_lo', 't_hi'))} |")
    os.makedirs(TABLES_DIR, exist_ok=True)
    target = write_new(os.path.join(TABLES_DIR, os.path.splitext(os.path.basename(tables_json))[0] + ".md"),
                       ("\n".join(L) + "\n").encode())
    print(f"wrote {os.path.relpath(target, ROOT)}")


ARCH_EXP45 = {"mean_selectivity": "adult sharpness", "rateE": "adult excitatory rate (Hz)",
              "ei_ratio": "adult E/I ratio (ei_ratio in the archived file)"}
ARCH_EXP50 = {"A1_rate_radial": "controller A1, the published homeostat (own firing rate only)",
              "A2_rate_direction": "controller A2, rate-sized steps in a random direction",
              "A3_structure_matched": "controller A3, one scalar of structure error, matched actuation",
              "A4_structure_driven": "controller A4, as A3 with steps sized by each cell's selectivity error",
              "A5_oracle_target": "controller A5, the oracle given each cell's typical tuning (diagnostic ceiling)"}


def arch_label(name: str) -> str:
    """Plain label for a row of Supplementary Table S11 (archived results, seeds 1-10)."""
    if name.startswith("exp45_"):
        rest = name[len("exp45_"):]
        for m, lab in ARCH_EXP45.items():
            if rest.startswith(m + "_"):
                part = rest[len(m) + 1:]
                return {"ratio": f"exp45 (archived deficit): {lab.replace(' (Hz)', '')}, 45-week delay over typical",
                        "typical": f"exp45: {lab}, typical network",
                        "delayed": f"exp45: {lab}, 45-week delay"}[part]
    if name.startswith("exp50_"):
        kind, arm = name[len("exp50_"):].split("_", 1)
        what = "share of the sharpness deficit recovered" if kind == "sharpness" else "share of map identity recovered"
        return f"exp50 ({ARCH_EXP50.get(arm, arm)}): {what}"
    if name.startswith("exp53_identity_"):
        rung = name[len("exp53_identity_"):]
        rl = {"none": "no target information", "scalar": "one scalar of structure error"}.get(rung, f"rank K = {rung}")
        return f"exp53 (information ladder, {rl}): share of map identity recovered"
    return name


def fmt_p(p):
    if p is None:
        return "n/a"
    if p >= 1.0:
        return "1 (capped)"
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m} × 10{''.join('⁻⁰¹²³⁴⁵⁶⁷⁸⁹'[0] if ch == '-' else '⁰¹²³⁴⁵⁶⁷⁸⁹'[int(ch)] for ch in str(int(e)))}"


if __name__ == "__main__":
    main()
