#!/usr/bin/env python3
"""Experiment 76 -- reading of the pruning check and stored-data analyses.

Prepared on 13 December 2026 under the dated plan
update_2026-12-02/plos/rewrite_2026-12-13/runs/PLAN_exp76.md (frozen at 2026-12-13T08:06:52Z; its SHA-256 is in
PLAN_exp76.sha256 beside it).

Statistics (plan section 5): estimate, call_of, interpretable and the statistics of experiments/exp74_reading.py,
imported unchanged (BCa: scipy.stats.bootstrap, paired, vectorized, 10,000 resamples, stream
default_rng([20261113, h(key + '|BCa')]), the 90% interval from the same distribution; percentile beside it from
analysis/exp70_reading.boot, stream default_rng([20261113, h(key)])). BCa governs at n = 20 and in the two analyses of
stored data; the declared percentile method governs the labels at n = 40, with BCa beside it. Labels (plan section 6)
are for comparison only.

Usage (same interpreter and environment as experiments/exp76_pruning_check.py):
  --coded-check --set F20|D40   R4 of plan section 7: stored summaries recomputed from the as-coded jobs
  --read                        the whole reading, written to results/exp76_reading.json (never overwritten)
  --smoke --root DIR            code test on the scratch outputs of exp76_pruning_check.py --smoke (synthetic inputs)
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "analysis")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy import stats

import exp74_reading as R74                  # frozen statistics of the later analyses
import exp70_reading as R70                  # declared bootstrap, band rule, loss and ratio functions
import exp76_pruning_check as P76            # job files, conditions, seeds, gates of this check

RESULTS = P76.RESULTS
MARGIN = R74.MARGIN                          # 0.08, the declared margin
MODES = P76.MODES
S2_CSV = os.path.join(ROOT, "Supplementary_Data_2_trajectories.csv")
EXP57 = os.path.join(RESULTS, "exp57_foreign_bonoclopath.json")
N5_JSON = os.path.join(RESULTS, "exp70s_secondary_reading.json")
DECL_READING = os.path.join(RESULTS, "exp70_reading.json")
F20_READING = os.path.join(RESULTS, "exp74_reading_D20_F20_D40.json")
SENSORY_ONSET_PCW = 46.0
ARMS_WSEL = ("clock45", "lag45", "dose45")
RUN3_ARM = "A1c_published_homeostat_on"
SET_LABELS = {"F20": "the 20 new networks drawn after the plan of 2 December 2026 was fixed (they govern)",
              "D40": "the 40 declared networks, paired with the declared run",
              "SMOKE": "code test (test seeds, three-age grids)"}


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg):
    print(f"[exp76r {utc()}] {msg}", flush=True)


class Registry:
    """Every key once (as the later analyses)."""

    def __init__(self):
        self.keys = []

    def add(self, key):
        if key in self.keys:
            raise R74.Stop(f"two quantities share the key {key}")
        self.keys.append(key)


def est(reg, key, stat, cols, n_declared):
    reg.add(key)
    return R74.estimate(key, stat, [np.asarray(c, float) for c in cols], n_declared=n_declared, bonferroni=False)


def _k(which):
    return {"gov": ("gov95", "gov90"), "bca": ("bca95", "bca90"), "pct": ("pct95", "pct90")}[which]


def call_by(q, which) -> str:
    k95, k90 = _k(which)
    if q.get("status") != "ok" or not q.get(k95) or not q.get(k90) or None in q[k95] + q[k90]:
        return "not available"
    return R74.call_of(q["point"], *q[k95], *q[k90])[0]


def band_by(F, D, den, which) -> str:
    """The declared band, given only if the denominator and D_clock have lower 95% bounds of at least 0.08."""
    k95, _ = _k(which)
    for q in (F, D, den):
        if q.get("status") != "ok" or not q.get(k95) or q[k95][0] is None:
            return "not available"
    if den[k95][0] < MARGIN:
        return "no band (the denominator's lower 95% bound is below 0.08)"
    if D[k95][0] < MARGIN:
        return "no band (the age-locked deficit's lower 95% bound is below 0.08)"
    return R70.band_of({"point": F["point"], "lo": F[k95][0]})


def contrast_label(q, which) -> dict:
    """Plan section 6: 'unchanged' if the 90% interval lies inside +-0.08; 'changed' if |d| >= 0.08 and the 95%
    interval excludes 0; otherwise 'not resolved' (evaluated in that order)."""
    k95, k90 = _k(which)
    if q.get("status") != "ok" or not q.get(k95) or not q.get(k90) or None in q[k95] + q[k90]:
        return {"label": "not available"}
    d, (l95, u95), (l90, u90) = q["point"], q[k95], q[k90]
    unchanged = -MARGIN < l90 and u90 < MARGIN
    changed = abs(d) >= MARGIN and (l95 > 0 or u95 < 0)
    out = {"label": "unchanged" if unchanged else "changed" if changed else "not resolved"}
    if unchanged and changed:
        out["note"] = "point outside its own interval; the order decided"
    return out


FSTAT = lambda r, a, t, c, axis=-1: R74.ratio_sums_ax(r - a, t - c, axis=axis)          # as ratio_q of exp74_reading
DSTAT = lambda am, tm, ac, tc, axis=-1: R74.red_loss_ax(am, tm, ac, tc, axis=axis)      # D(mode) - D(coded)
DFSTAT = lambda tm, am, cm, tc, ac, cc, axis=-1: (R74.ratio_sums_ax(tm - am, tm - cm, axis=axis) -
                                                  R74.ratio_sums_ax(tc - ac, tc - cc, axis=axis))
DENSTAT = lambda t, c, axis=-1: R74.ratio_sums_ax(t - c, t, axis=axis)


# ----------------------------------------------------------------------------------------------------------------- #
# loading the jobs of one set, grid and mode
# ----------------------------------------------------------------------------------------------------------------- #
def load_mode(set_name, grid, mode, seeds) -> dict:
    out = {"seeds": list(seeds), "arms": {}, "diag": {}, "missing": [], "files": {}, "scripts": set()}
    for s in seeds:
        dd, z = P76.load_job(set_name, grid, mode, s, current_scripts=False)
        if dd is None:
            out["missing"].append(s)
            continue
        out["files"][str(s)] = dd["_file"]
        out["scripts"].add(hashlib.sha256(json.dumps(dd["stamps"]["scripts"], sort_keys=True).encode()).hexdigest())
        for lab, rec in dd["records"].items():
            out["arms"].setdefault(lab, {})[s] = R74.arm_values(rec, z, lab)    # S recomputed from devprobe_adult
            out["diag"].setdefault(lab, {})[s] = rec["exp76"]
    out["scripts"] = sorted(out["scripts"])
    return out


def columns(data, conds):
    """Per-seed adult sharpness columns in the set's seed order; None for a condition with a missing seed."""
    S = {}
    for a in conds:
        v = data["arms"].get(a, {})
        S[a] = (np.asarray([v[s]["S"] for s in data["seeds"]], float)
                if all(s in v and v[s]["S"] is not None for s in data["seeds"]) else None)
    return S


def na(key, why):
    return {"key": key, "status": "not available", "why": why}


# ----------------------------------------------------------------------------------------------------------------- #
# read-outs, labels, contrasts, diagnostics (plan sections 4 to 6)
# ----------------------------------------------------------------------------------------------------------------- #
def read_mode(reg, set_name, grid, mode, data, conds) -> dict:
    nd = set_name == "D40"
    K = lambda q: f"exp76|{set_name}|{grid}|{mode}|{q}"
    S = columns(data, conds)
    mixed = len(data["scripts"]) > 1
    Q = {"n_seeds": len(data["seeds"]), "n_jobs": len(data["files"]), "missing_seeds": data["missing"],
         "mixed_code": mixed}

    def q_(name, stat, arms):
        if mixed:
            reg.add(K(name))
            return na(K(name), "per-seed files with different code stamps")
        if any(S[a] is None for a in arms):
            reg.add(K(name))
            return na(K(name), "a per-seed value is missing: " + ", ".join(a for a in arms if S[a] is None))
        return est(reg, K(name), stat, [S[a] for a in arms], nd)

    for a in conds:
        Q[f"S_{a}"] = q_(f"S.{a}", R74.mean_ax, [a])
    for name, arm in (("D_clock", "clock45"), ("D_M", "dose45"), ("R", "lag45")):
        q = q_(name, R74.loss_ax, [arm, "typ"])
        q["call"], q["call_bca"], q["call_percentile"] = call_by(q, "gov"), call_by(q, "bca"), call_by(q, "pct")
        Q[name] = q
    Q["den"] = q_("den", DENSTAT, ["typ", "clock45"])
    for name, arm in (("F", "lag45"), ("F_DM", "clockDM45"), ("F_mix", "mix45")):
        if arm not in conds:
            continue
        reg_cols = ["typ", arm, "typ", "clock45"]
        if mixed or any(S[a] is None for a in reg_cols):
            reg.add(K(name))
            q = na(K(name), "a per-seed value is missing or mixed code")
        else:
            q = est(reg, K(name), FSTAT, [S[a] for a in reg_cols], nd)
        q["den_key"] = Q["den"]["key"]
        q["interpreted"] = R74.interpretable(Q["den"])
        q["band"] = band_by(q, Q["D_clock"], Q["den"], "gov")
        q["band_bca"] = band_by(q, Q["D_clock"], Q["den"], "bca")
        q["band_percentile"] = band_by(q, Q["D_clock"], Q["den"], "pct")
        Q[name] = q
    if "clockDM45" in conds:
        q = q_("T_DM", R74.loss_ax, ["clockDM45", "typ"])
        q["call"], q["call_bca"], q["call_percentile"] = call_by(q, "gov"), call_by(q, "bca"), call_by(q, "pct")
        Q["T_DM"] = q
    Q["diag"] = {}
    for a in conds:
        dd = [data["diag"].get(a, {}).get(s) for s in data["seeds"]]
        dd = [x for x in dd if x is not None]
        if dd:
            Q["diag"][a] = {k: {"mean": float(np.mean([x[k] for x in dd])), "min": float(np.min([x[k] for x in dd])),
                                "max": float(np.max([x[k] for x in dd])), "n": len(dd)}
                            for k in ("share_pruned", "n_E_no_ee_output", "n_E_no_ee_input", "ee_initial",
                                      "ee_alive_final")}
    return Q, S


def read_contrasts(reg, set_name, grid, mode, Sm, Sc, conds, mixed) -> dict:
    nd = set_name == "D40"
    K = lambda q: f"exp76|{set_name}|{grid}|{mode}-coded|d.{q}"
    C = {}

    def ok(arms):
        return not mixed and all(Sm.get(a) is not None and Sc.get(a) is not None for a in arms)

    for name, arm in (("D_clock", "clock45"), ("D_M", "dose45"), ("R", "lag45"), ("T_DM", "clockDM45")):
        if arm not in conds:
            continue
        if ok([arm, "typ"]):
            q = est(reg, K(name), DSTAT, [Sm[arm], Sm["typ"], Sc[arm], Sc["typ"]], nd)
        else:
            reg.add(K(name))
            q = na(K(name), "a per-seed value is missing, or the two modes' files have different code stamps")
        q["label"] = contrast_label(q, "gov")["label"]
        q["label_bca"] = contrast_label(q, "bca")["label"]
        q["label_percentile"] = contrast_label(q, "pct")["label"]
        note = contrast_label(q, "gov").get("note")
        if note:
            q["label_note"] = note
        C[name] = q
    for name, arm in (("F", "lag45"), ("F_DM", "clockDM45"), ("F_mix", "mix45")):
        if arm not in conds:
            continue
        if ok([arm, "typ", "clock45"]):
            C[name] = est(reg, K(name), DFSTAT, [Sm["typ"], Sm[arm], Sm["clock45"], Sc["typ"], Sc[arm],
                                                 Sc["clock45"]], nd)
        else:
            reg.add(K(name))
            C[name] = na(K(name), "a per-seed value is missing, or the two modes' files have different code stamps")
    if ok(["typ"]):
        C["S_typ_ratio"] = est(reg, K("S_typ_ratio"), R74.ratio_means_ax, [Sm["typ"], Sc["typ"]], nd)
    return C


def label_changes(Qm, Qc) -> list:
    out = []
    for name in ("D_clock", "D_M", "R", "T_DM"):
        if name in Qm and name in Qc and Qm[name].get("call") != Qc[name].get("call"):
            out.append({"quantity": name, "coded": Qc[name].get("call"), "mode": Qm[name].get("call")})
    for name in ("F", "F_DM", "F_mix"):
        if name in Qm and name in Qc and Qm[name].get("band") != Qc[name].get("band"):
            out.append({"quantity": name, "coded": Qc[name].get("band"), "mode": Qm[name].get("band")})
    return out


def mode_check_flags(set_name, root) -> dict:
    fs = sorted(glob.glob(os.path.join(root, f"exp76_pruning_check_{set_name}.json")) +
                glob.glob(os.path.join(root, f"exp76_pruning_check_{set_name}.*.json")), key=os.path.getmtime)
    if not fs:
        return {}
    d = json.load(open(fs[-1]))
    return {"file": os.path.relpath(fs[-1], ROOT) if fs[-1].startswith(ROOT) else fs[-1],
            "all_checks_ok": d.get("all_checks_ok"),
            "modes": {g: {m: G["modes"][m]["check_of_mode_ok"] for m in MODES} for g, G in d["grids"].items()},
            "n_developments": d.get("n_developments"), "n_developments_total": d.get("n_developments_total")}


def read_set(reg, set_name, root) -> dict:
    seeds = P76.seeds_of(set_name)
    flags = mode_check_flags(set_name, root)
    out = {"label": SET_LABELS[set_name], "seeds": seeds, "n_seeds": len(seeds), "summary_file": flags.get("file"),
           "all_checks_ok": flags.get("all_checks_ok")}
    for g in P76.SET_GRIDS[set_name]:
        conds = [a for a, _, _ in P76.conditions(g)]
        G = {"conditions": conds}
        cols = {}
        for m in MODES:
            data = load_mode(set_name, g, m, seeds)
            Q, S = read_mode(reg, set_name, g, m, data, conds)
            Q["check_of_mode_ok"] = flags.get("modes", {}).get(g, {}).get(m)
            Q["reported_as_result"] = bool(Q["check_of_mode_ok"])
            Q["scripts_stamps"] = data["scripts"]
            G[m] = Q
            cols[m] = (S, data["scripts"])
        for m in ("random", "none"):
            mixed = len(set(cols[m][1]) | set(cols["coded"][1])) > 1
            G[f"{m}_vs_coded"] = read_contrasts(reg, set_name, g, m, cols[m][0], cols["coded"][0], conds, mixed)
            G[f"{m}_vs_coded"]["mixed_code"] = mixed
            G[f"{m}_vs_coded"]["label_changes"] = label_changes(G[m], G["coded"])
            G[f"{m}_vs_coded"]["n_label_changes"] = len(G[f"{m}_vs_coded"]["label_changes"])
        out[g] = G
    return out


# ----------------------------------------------------------------------------------------------------------------- #
# R4: stored summaries recomputed from the as-coded jobs (plan section 7)
# ----------------------------------------------------------------------------------------------------------------- #
F20_NAMES = {"core": (("D_clock", R74.loss_ax, ("clock45", "typ")), ("D_M", R74.loss_ax, ("dose45", "typ")),
                      ("R", R74.loss_ax, ("lag45", "typ")), ("T_DM", R74.loss_ax, ("clockDM45", "typ")),
                      ("R_mix45", R74.loss_ax, ("mix45", "typ")), ("F_lag", FSTAT, ("typ", "lag45", "typ", "clock45")),
                      ("F_DM", FSTAT, ("typ", "clockDM45", "typ", "clock45")),
                      ("F_mix", FSTAT, ("typ", "mix45", "typ", "clock45"))),
             "unif": (("D_clock", R74.loss_ax, ("clock45", "typ")), ("D_M", R74.loss_ax, ("dose45", "typ")),
                      ("R", R74.loss_ax, ("lag45", "typ")), ("F_lag", FSTAT, ("typ", "lag45", "typ", "clock45")))}
D40_NAMES = (("deficit_clock45", "loss", ("clock45", "typ")), ("D_M45", "loss", ("dose45", "typ")),
             ("R", "loss", ("lag45", "typ")), ("deficit_clockDM45", "loss", ("clockDM45", "typ")),
             ("F_lag45", "ratio", ("lag45", "clock45")), ("F_mix45", "ratio", ("mix45", "clock45")),
             ("F_clockDM45", "ratio", ("clockDM45", "clock45")))


def _eq(a, b) -> bool:
    return json.loads(json.dumps(R74._san(a))) == json.loads(json.dumps(R74._san(b)))


def coded_summaries(set_name, stored_f20=None, stored_decl=None, f20_set_key="F20") -> dict:
    seeds = P76.seeds_of(set_name)
    out = {"set": set_name, "utc": utc(), "tolerance": "exact", "items": {}, "n_compared": 0, "n_equal": 0}
    if set_name in ("F20", "SMOKE") and stored_decl is None:
        st = json.load(open(stored_f20 or F20_READING))["sets"][f20_set_key]["specs"]
        for grid, sp in (("G25", "core"), ("U60", "unif")):
            data = load_mode(set_name, grid, "coded", seeds)
            S = columns(data, [a for a, _, _ in P76.conditions(grid)])
            for name, stat, arms in F20_NAMES[sp]:
                key = f"exp74|{f20_set_key}|{sp}|{name}"
                q = R74.estimate(key, stat, [S[a] for a in arms], n_declared=False, bonferroni=False)
                ref = st[sp]["q"][name]
                fields = ("point", "pct95", "pct90", "bca95", "bca90")
                same = {f: _eq(q.get(f), ref.get(f)) for f in fields}
                out["items"][key] = {"equal": all(same.values()), "fields": same, "point": q.get("point"),
                                     "stored_point": ref.get("point")}
                out["n_compared"] += 1
                out["n_equal"] += int(all(same.values()))
    else:
        test1 = json.load(open(stored_decl or DECL_READING))["test1"]
        data = load_mode(set_name, "G25", "coded", seeds)
        S = columns(data, [a for a, _, _ in P76.conditions("G25")])
        for name, kind, arms in D40_NAMES:
            if kind == "loss":
                q = R70.boot(R70.loss, S[arms[0]], S[arms[1]], key=name)
            else:
                q = R70.boot(R70.ratio_sums, S["typ"] - S[arms[0]], S["typ"] - S[arms[1]], key=name,
                             p_le=(R70.F_MIN if name == "F_lag45" else None))
            ref = test1[name]
            fields = ("point", "lo", "hi", "lo90", "hi90")
            same = {f: _eq(q.get(f), ref.get(f)) for f in fields}
            out["items"][name] = {"equal": all(same.values()), "fields": same, "point": q.get("point"),
                                  "stored_point": ref.get("point")}
            out["n_compared"] += 1
            out["n_equal"] += int(all(same.values()))
    out["ok"] = bool(out["n_compared"] > 0 and out["n_equal"] == out["n_compared"])
    return out


# ----------------------------------------------------------------------------------------------------------------- #
# stored-data analysis (a): weight-space selectivity by age, from S2 Data (plan section 8)
# ----------------------------------------------------------------------------------------------------------------- #
def wsel_analysis(reg, csv_path=None, decl_path=None, n5_path=None, seeds=None, grid=None, set_name="D40") -> dict:
    csv_path, decl_path, n5_path = csv_path or S2_CSV, decl_path or os.path.join(RESULTS, "exp70_declared_tests.json"), \
        n5_path or N5_JSON
    seeds = seeds or P76.seeds_of("D40")
    ages = [round(float(a), 1) for a in (grid if grid is not None else P76.P74.G25)]
    arms = ("typ",) + ARMS_WSEL
    want = {(a, int(s)) for a in arms for s in seeds}
    w = {}
    with open(csv_path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["run"] == "1" and (r["arm"], int(r["seed"])) in want:
                w.setdefault((r["arm"], int(r["seed"])), {})[round(float(r["pcw"]), 1)] = float(r["w_sel"])
    W = {a: np.asarray([[w[(a, int(s))][age] for age in ages] for s in seeds], float) for a in arms}
    decl = {(r["arm"], int(r["seed"])): r for r in json.load(open(decl_path))["records"]}
    mism = [f"{a}:{s}" for a in arms for i, s in enumerate(seeds)
            if [float(x) for x in decl[(a, int(s))]["w_sel_traj"]] != W[a][i].tolist()]
    adult = {a: np.asarray([float(np.mean(list(W[a][i, -3:]))) for i in range(len(seeds))], float) for a in arms}
    ipre = max(i for i, age in enumerate(ages) if age < SENSORY_ONSET_PCW)
    out = {"source": os.path.relpath(csv_path, ROOT) if csv_path.startswith(ROOT) else csv_path,
           "source_sha256": P76.file_sha(csv_path), "run": 1, "n_seeds": len(seeds), "ages_pcw": ages,
           "last_age_before_sensory_onset_pcw": ages[ipre], "index_last_age_before_onset": ipre,
           "adult_ages_pcw": ages[-3:], "values_equal_declared_records": not mism, "mismatches": mism[:20],
           "n_mismatches": len(mism)}
    # N5 check of the source (declared function and keys)
    n5 = json.load(open(n5_path))["N5"]
    chk = {}
    for a, key, stored in (("clock45", "w_deficit_clock45", "deficit_w"), ("dose45", "w_D_M45", "D_M_w")):
        q = R70.boot(R70.loss, adult[a], adult["typ"], key=key)
        chk[a] = {"equal": all(_eq(q.get(f), n5[stored].get(f)) for f in ("point", "lo", "hi", "lo90", "hi90")),
                  "point": q["point"], "stored_point": n5[stored]["point"], "n5_field": f"N5.{stored}"}
    out["n5_check"] = chk
    out["n5_check_ok"] = all(v["equal"] for v in chk.values())
    P = lambda q: f"exp76|{set_name}|G25|wsel|{q}"
    for a in ARMS_WSEL:
        A = {"by_age": []}
        for i, age in enumerate(ages):
            A["by_age"].append({"pcw": age,
                                "gap": est(reg, P(f"gap.{a}@{age:.1f}"), lambda t, x, axis=-1: np.mean(t - x, axis=axis),
                                           [W["typ"][:, i], W[a][:, i]], False),
                                "rel": est(reg, P(f"rel.{a}@{age:.1f}"), R74.loss_ax, [W[a][:, i], W["typ"][:, i]],
                                           False),
                                "mean_typ": float(np.mean(W["typ"][:, i])), "mean_arm": float(np.mean(W[a][:, i]))})
        A["rel_adult"] = est(reg, P(f"rel_adult.{a}"), R74.loss_ax, [adult[a], adult["typ"]], False)
        A["gap_adult"] = est(reg, P(f"gap_adult.{a}"), lambda t, x, axis=-1: np.mean(t - x, axis=axis),
                             [adult["typ"], adult[a]], False)
        A["share_pre"] = est(reg, P(f"share_pre.{a}"),
                             lambda t1, a1, t2, a2, axis=-1: R74.ratio_sums_ax(t1 - a1, t2 - a2, axis=axis),
                             [W["typ"][:, ipre], W[a][:, ipre], adult["typ"], adult[a]], False)
        ok_den = A["rel_adult"].get("status") == "ok" and A["rel_adult"]["gov95"][0] >= MARGIN
        A["share_pre"]["interpreted"] = bool(ok_den)
        if not ok_den:
            A["share_pre"]["interpretation"] = ("not interpreted (the adult relative weight-space gap's lower 95% "
                                                "bound is below 0.08)")
        A["gap_at_last_age_before_onset"] = A["by_age"][ipre]["gap"]
        A["rel_at_last_age_before_onset"] = A["by_age"][ipre]["rel"]
        out[a] = A
    return out


# ----------------------------------------------------------------------------------------------------------------- #
# stored-data analysis (b): BCa intervals of the two run-3 recoveries (plan section 8; as S11 Table)
# ----------------------------------------------------------------------------------------------------------------- #
def t_interval(x) -> dict:
    """The t interval of S11 Table (experiments/exp75_tables.py t_interval): mean +- t(0.975, n - 1) s.d./sqrt(n)."""
    x = np.asarray(x, float)
    n = x.size
    m, sd = float(np.mean(x)), float(np.std(x, ddof=1))
    h = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    return {"mean": m, "sd": sd, "n": n, "t_lo": m - h, "t_hi": m + h, "df": n - 1}


def run3_analysis(reg, path=None, file_tag="exp57") -> dict:
    path = path or EXP57
    d = json.load(open(path))
    seeds = [int(s) for s in d["settings"]["seeds"]]
    ps = d["per_seed"]
    out = {"source": os.path.relpath(path, ROOT) if path.startswith(ROOT) else path, "source_sha256": P76.file_sha(path),
           "arm": RUN3_ARM, "seeds": seeds, "seed_order_matches": [int(p["seed"]) for p in ps] == seeds}
    for kind, fld, mean_key in (("identity", "recovery_identity", "identity_recovery_mean"),
                                ("scalar", "recovery_scalar", "scalar_recovery_mean")):
        x = np.asarray([p["arms"][RUN3_ARM][fld] for p in ps], float)
        arch_mean = float(d["summary"][RUN3_ARM][mean_key])
        arch_sem = float(d["summary"][RUN3_ARM][mean_key.replace("_mean", "_sem")])
        ti = t_interval(x)
        m = ti["mean"]
        same_mean = abs(m - arch_mean) <= 1e-12 * max(1.0, abs(m))
        sem1, sem0 = ti["sd"] / math.sqrt(ti["n"]), float(np.std(x, ddof=0)) / math.sqrt(ti["n"])
        K = {"per_seed_field": f"per_seed[i].arms.{RUN3_ARM}.{fld}", "archived_key": f"summary.{RUN3_ARM}.{mean_key}",
             "archived_mean": arch_mean, "archived_sem": arch_sem, "reproduces_archived_mean": bool(same_mean),
             "sem_ddof1": sem1, "sem_ddof0": sem0,
             "sem_ddof1_matches_archived": abs(sem1 - arch_sem) <= 1e-12 * max(1.0, abs(arch_sem)),
             "sem_ddof0_matches_archived": abs(sem0 - arch_sem) <= 1e-12 * max(1.0, abs(arch_sem)),
             "t95": [ti["t_lo"], ti["t_hi"]], "sd": ti["sd"], "n": ti["n"], "mean": m}
        if not same_mean:
            K["status"] = "stopped: the per-seed mean does not reproduce the archived value (plan section 8)"
        else:
            key = f"arch|{file_tag}|summary.{RUN3_ARM}.{mean_key}"
            K["q"] = est(reg, key, R74.mean_ax, [x], False)
        out[kind] = K
    return out


# ----------------------------------------------------------------------------------------------------------------- #
# the whole reading
# ----------------------------------------------------------------------------------------------------------------- #
def ctx_for(root, smoke=False):
    P76._CTX.update(out_root=root, smoke=smoke, stored_root=RESULTS)
    st = {"role": P76.ROLE, "experiment": "exp76_reading"}
    st.update(P76.plan_gate())
    st.update(P76.P74.lock_gate())
    P76._CTX["stamps"] = st
    return st


def reading(root, sets, out_path_dir, smoke=False, extra=None) -> dict:
    t0 = time.time()
    st = ctx_for(root, smoke)
    reg = Registry()
    out = {"experiment": "exp76_reading", "note": "Written by "
           "experiments/exp76_reading.py under update_2026-12-02/plos/rewrite_2026-12-13/runs/PLAN_exp76.md.",
           "utc": utc(), "stamps": dict(st, scripts=P76.P74.script_stamps(),
                                        reading_script_sha256=P76.file_sha(os.path.abspath(__file__))),
           "rules": {"margin": MARGIN, "n_boot": R74.N_BOOT, "boot_seed": R74.BOOT_SEED,
                     "bca": "scipy.stats.bootstrap(paired=True, vectorized=True, method='BCa', n_resamples=10000), "
                            "stream default_rng([20261113, h(key + '|BCa')]); 90% from the same distribution",
                     "percentile": "analysis/exp70_reading.boot, stream default_rng([20261113, h(key)])",
                     "governing": "BCa at n = 20 and in the stored-data analyses; the declared percentile method at "
                                  "n = 40 (labels), with BCa beside",
                     "call": "remains: D >= 0.08 and lower 95% bound > 0; removed: 90% interval inside +-0.08; else "
                             "partly (in that order)",
                     "band": "declared band of F, given only if the denominator and D_clock have lower 95% bounds of "
                             "at least 0.08",
                     "contrast": "unchanged: 90% interval inside +-0.08; changed: |d| >= 0.08 and 95% interval "
                                 "excludes 0; else not resolved (in that order)",
                     "sensory_onset_pcw": SENSORY_ONSET_PCW, "adult_ages": 3}}
    for s in sets:
        log(f"reading set {s}")
        out[s] = read_set(reg, s, root)
    if extra:
        out.update(extra(reg))
    out["counts"] = {"label_changes": {s: {g: {m: out[s][g][f"{m}_vs_coded"]["n_label_changes"]
                                               for m in ("random", "none")} for g in P76.SET_GRIDS[s]} for s in sets},
                     "n_keys": len(reg.keys)}
    out["keys"] = reg.keys
    out["wall_s"] = time.time() - t0
    p = P76.P74.write_new(os.path.join(out_path_dir, f"exp76_reading{'_SMOKE' if smoke else ''}.json"),
                          json.dumps(R74._san(out), allow_nan=False, indent=1).encode())
    log(f"reading written to {p} ({len(reg.keys)} keys, {out['wall_s']:.0f} s)")
    return out


def reproduction_block() -> dict:
    """The reproduction results of plan section 7 (read from the check files), for the reading's record."""
    blk = {}
    for s, grids in (("F20", ("G25", "U60")), ("D40", ("G25",))):
        P76._CTX["out_root"] = RESULTS
        b = {}
        for g in grids:
            c, f = P76.newest_check(s, f"reproduction_{g}")
            b[g] = ({k: c.get(k) for k in ("ok", "style", "tolerance", "n_records", "n_records_equal", "n_arrays",
                                           "n_arrays_equal", "missing", "utc")} | {"file": os.path.relpath(f, ROOT)}
                    if c else None)
        c, f = P76.newest_check(s, "coded_summaries")
        b["R4"] = ({k: c.get(k) for k in ("ok", "n_compared", "n_equal", "tolerance", "utc")} |
                   {"file": os.path.relpath(f, ROOT)} if c else None)
        blk[s] = b
    return blk


# ----------------------------------------------------------------------------------------------------------------- #
# code test on the scratch outputs of the run script's code test, with synthetic stored inputs
# ----------------------------------------------------------------------------------------------------------------- #
def smoke(root) -> bool:
    fake = os.path.join(root, "fake_stored")
    ctx_for(root, smoke=True)
    res = {}
    seeds = P76.SMOKE_SEEDS
    # stored-format summaries made with the same functions from the later analyses' own (fake) job files
    st74, decl_t1 = {}, {}
    for grid, sp in (("G25", "core"), ("U60", "unif")):
        S = {}
        for s in seeds:
            dd = json.load(open(os.path.join(fake, "exp74_raw_SMOKE", sp, f"seed{s}.json")))
            for a, r in dd["records"].items():
                S.setdefault(a, []).append(r["adult"]["mean_selectivity"])
        st74[sp] = {"q": {name: R74.estimate(f"exp74|SMOKE|{sp}|{name}", stat, [np.asarray(S[a], float) for a in arms],
                                             n_declared=False) for name, stat, arms in F20_NAMES[sp]}}
        if grid == "G25":
            for name, kind, arms in D40_NAMES:
                c = {a: np.asarray(S[a], float) for a in set(arms) | {"typ"}}
                decl_t1[name] = (R70.boot(R70.loss, c[arms[0]], c[arms[1]], key=name) if kind == "loss" else
                                 R70.boot(R70.ratio_sums, c["typ"] - c[arms[0]], c["typ"] - c[arms[1]], key=name))
    with open(os.path.join(fake, "reading74.json"), "w") as fh:
        json.dump(R74._san({"sets": {"SMOKE": {"specs": st74}}}), fh)
    with open(os.path.join(fake, "reading70.json"), "w") as fh:
        json.dump(R74._san({"test1": decl_t1}), fh)
    c1 = coded_summaries("SMOKE", stored_f20=os.path.join(fake, "reading74.json"), f20_set_key="SMOKE")
    c2 = coded_summaries("SMOKE", stored_decl=os.path.join(fake, "reading70.json"))
    res["R4_exp74_format_ok"], res["R4_declared_format_ok"] = c1["ok"], c2["ok"]
    # R4 must notice a difference: compare the random-mode jobs against the coded summaries
    saved = P76.job_dir
    P76.job_dir = lambda set_name, grid_name, mode, root=None: saved(set_name, grid_name,
                                                                    "random" if mode == "coded" else mode, root)
    try:
        c3 = coded_summaries("SMOKE", stored_f20=os.path.join(fake, "reading74.json"), f20_set_key="SMOKE")
    finally:
        P76.job_dir = saved
    res["R4_detects_difference"] = not c3["ok"]
    # synthetic S2-format CSV and N5 file from the fake declared records; synthetic run-3 file
    D = json.load(open(os.path.join(fake, "exp70_declared_tests.json")))
    g3 = P76.P74.smoke_grid(P76.P74.G25)
    with open(os.path.join(fake, "s2.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["run", "arm", "seed", "pcw", "w_sel"])
        for r in D["records"]:
            for age, v in zip(g3, r["w_sel_traj"]):
                wr.writerow([1, r["arm"], r["seed"], repr(float(age)), repr(float(v))])
    ad = {a: np.asarray([float(np.mean(list(next(r for r in D["records"] if r["arm"] == a and r["seed"] == s)
                                              ["w_sel_traj"][-3:]))) for s in seeds], float)
          for a in ("typ", "clock45", "dose45")}
    with open(os.path.join(fake, "n5.json"), "w") as fh:
        json.dump(R74._san({"N5": {"deficit_w": R70.boot(R70.loss, ad["clock45"], ad["typ"], key="w_deficit_clock45"),
                                   "D_M_w": R70.boot(R70.loss, ad["dose45"], ad["typ"], key="w_D_M45")}}), fh)
    rng = np.random.default_rng(12345)
    xs = {k: rng.normal(m, 0.1, 10) for k, m in (("recovery_identity", 0.7), ("recovery_scalar", 0.9))}
    fake57 = {"settings": {"seeds": list(range(1, 11))},
              "per_seed": [{"seed": i + 1, "arms": {RUN3_ARM: {k: float(v[i]) for k, v in xs.items()}}}
                           for i in range(10)],
              "summary": {RUN3_ARM: {"identity_recovery_mean": float(np.mean(xs["recovery_identity"])),
                                     "identity_recovery_sem": float(np.std(xs["recovery_identity"], ddof=1) / math.sqrt(10)),
                                     "scalar_recovery_mean": float(np.mean(xs["recovery_scalar"])),
                                     "scalar_recovery_sem": float(np.std(xs["recovery_scalar"], ddof=1) / math.sqrt(10))}}}
    with open(os.path.join(fake, "exp57_like.json"), "w") as fh:
        json.dump(fake57, fh)

    def extra(reg):
        a = wsel_analysis(reg, csv_path=os.path.join(fake, "s2.csv"),
                          decl_path=os.path.join(fake, "exp70_declared_tests.json"),
                          n5_path=os.path.join(fake, "n5.json"), seeds=seeds, grid=g3, set_name="SMOKE")
        b = run3_analysis(reg, path=os.path.join(fake, "exp57_like.json"), file_tag="exp57smoke")
        return {"stored": {"wsel": a, "run3": b}}

    out = reading(root, ["SMOKE"], root, smoke=True, extra=extra)
    w, r3 = out["stored"]["wsel"], out["stored"]["run3"]
    res["wsel_source_equals_declared"] = w["values_equal_declared_records"]
    res["wsel_n5_check_ok"] = w["n5_check_ok"]
    res["wsel_last_pre_onset_45_8"] = w["last_age_before_sensory_onset_pcw"] == 45.8
    res["run3_mean_reproduced"] = r3["identity"]["reproduces_archived_mean"] and r3["scalar"]["reproduces_archived_mean"]
    res["run3_sem_ddof1"] = r3["identity"]["sem_ddof1_matches_archived"]
    res["contrast_and_labels_present"] = all(
        k in out["SMOKE"]["G25"]["random_vs_coded"] for k in ("D_clock", "D_M", "R", "F", "F_DM", "F_mix", "T_DM"))
    res["quantities_present_U60"] = all(k in out["SMOKE"]["U60"]["none"] for k in ("D_clock", "D_M", "R", "F"))
    res["mode_flags_read"] = out["SMOKE"]["G25"]["random"]["check_of_mode_ok"] is True
    ok = all(res.values())
    print(json.dumps(res, indent=1))
    print(f"reading code test: {'PASS' if ok else 'FAIL'} (no value is used)")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    gx = ap.add_mutually_exclusive_group(required=True)
    gx.add_argument("--coded-check", action="store_true")
    gx.add_argument("--read", action="store_true")
    gx.add_argument("--smoke", action="store_true")
    ap.add_argument("--set", choices=["F20", "D40"])
    ap.add_argument("--root", metavar="DIR")
    a = ap.parse_args()
    if not sys.dont_write_bytecode:
        sys.exit("REFUSED: run with python3 -B (PYTHONDONTWRITEBYTECODE)")
    P76.P74.env_gate(result_mode=True)
    if a.smoke:
        if not a.root or os.path.abspath(a.root).startswith(ROOT + os.sep):
            ap.error("--smoke needs --root DIR outside the project (scratch)")
        sys.exit(0 if smoke(os.path.abspath(a.root)) else 1)
    if a.coded_check:
        if not a.set:
            ap.error("--coded-check needs --set")
        ctx_for(RESULTS)
        c = coded_summaries(a.set)
        p = P76.write_check(a.set, "coded_summaries", c)
        log(f"stored summaries (R4) {a.set}: {'PASSED' if c['ok'] else 'FAILED'}; {c['n_equal']}/{c['n_compared']} "
            f"equal; written to {os.path.relpath(p, ROOT)}")
        sys.exit(0 if c["ok"] else 2)
    ctx_for(RESULTS)

    def extra_real(reg):
        return {"reproduction": reproduction_block(),
                "stored": {"wsel": wsel_analysis(reg), "run3": run3_analysis(reg)}}

    reading(RESULTS, ["F20", "D40"], RESULTS, extra=extra_real)
