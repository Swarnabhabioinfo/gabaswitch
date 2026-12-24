#!/usr/bin/env python3
"""Experiment 75, settle step: values derived from stored results, and a sidecar of stamps (update round of 2 December 2026).

This script simulates no network and runs no bootstrap. It only reads stored results
files and writes two new files; it never changes an existing file.

1. results/exp75_settle_derived.json: values that the paper prints and that no results file stores as one key.
   - The 32 losses of the exploratory decoding battery with a loss of at least 0.10 and a BCa lower bound above 0
     (the rule of results/exp75_tables.json battery.counts), counted by the declared range rule and by arm.
   - The adult-dose references: for each adult gain, the difference between the deficit against the declared
     developmental read-out of the typical network (Ddev, the plan's descriptive third reference) and the deficit
     against the secondary reference (D0, the typical network after 120 adult epochs at gain 0), as point values;
     and the ratio of the typical network's sharpness after 120 epochs at gain 0 to its developmental read-out.
   - The stretch of the KCC2 rise by the declared 45-week delay: (m + 45) / m, with m the fitted KCC2 half-rise.
   - Declared addition A6, variant V1b (both homeostats at double speed): the mean adult sharpness of its typical arm
     (V1b_typ, run 4, 40 seeds) and of the declared typical arm (typ, run 1, 40 seeds), and their ratio, from the
     per-seed records that Supplementary Table S6 summarises.
   - The bulk chloride schedule as the model computes it (gabaswitch, unchanged): NKCC1 at 20, 60 and 500 pcw, and
     the typical E_GABA at the adult read-out age of 500 pcw; the fitted parameters must equal those stored in
     results/exp75_transcript_fits.json, or the script stops.
2. results/exp75_settle_stamps.json: a sidecar for five results files of this round whose top level lacks some of the
   stamps of PLAN.md section 4.4 (review_numbers, item 1.3). It records, at the time this script runs, each file's
   SHA-256 and write time, the git HEAD and the hashes of `git diff HEAD` and `git status`, the library versions, the
   lock file's hash, and the SHA-256 and write time of every project module that the file's script imports. It is
   written after those files and says so; it does not show the state at the time they were written, except where a
   module's write time is earlier than the file's.

Usage (run with single-threaded BLAS/OpenMP thread caps):
  python3 experiments/exp75_settle_derived.py
A results file is never overwritten: an existing name gets a time-stamped name instead.
"""
from __future__ import annotations

import ast
import datetime as _dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
PLAN = os.path.join(ROOT, "update_2026-12-02", "PLAN.md")
PLAN_SHA = os.path.join(ROOT, "update_2026-12-02", "PLAN.sha256")
AMEND = os.path.join(ROOT, "update_2026-12-02", "PLAN_AMENDMENTS.md")
LOCK = os.path.join(ROOT, "update_2026-12-02", "runs", "ENV_LOCK.txt")
ROLE = "exp75_settle_derived"

INPUTS = {
    "tables": "results/exp75_tables.json",
    "exp75_reading": "results/exp75_reading.json",
    "exp74_reading": "results/exp74_reading.json",
    "fits": "results/exp75_transcript_fits.json",
    "run1": "results/exp70_declared_tests.json",
    "run4": "results/exp70x_additions.json",
    "brainspan_genes": "data/brainspan_chloride/brainspan_chloride_genes.csv",
}

# results files of this round whose top level lacks stamps of PLAN.md 4.4 (review_numbers 1.3), with the script that wrote each
SIDECAR = {
    "results/exp74_reading.json": "experiments/exp74_reading.py",
    "results/exp74_part1_reruns_D20.json": "experiments/exp74_part1_reruns.py",
    "results/exp75_new_runs_D20.json": "experiments/exp75_new_runs.py",
    "results/exp75_A4c_D40.json": "experiments/exp75_new_runs.py",
    "results/exp75_tables.json": "experiments/exp75_tables.py",
    "results/exp75_figures_srep_v2.json": "tools/make_figures_srep_v2.py",
}
SEARCH = [ROOT, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "analysis"), os.path.join(ROOT, "tools")]


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def mtime_utc(path):
    return _dt.datetime.fromtimestamp(os.path.getmtime(path), _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git(*args):
    out = subprocess.run(["git", "--no-optional-locks", *args], cwd=ROOT, capture_output=True, check=True)
    return out.stdout


def load(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return json.load(fh)


def write_new(path, payload):
    if os.path.exists(path):
        stem, ext = os.path.splitext(path)
        path = f"{stem}_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}{ext}"
    assert not os.path.exists(path), path
    with open(path, "x", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return path


def plan_gate():
    plan_hash = sha256_file(PLAN)
    lines = open(PLAN_SHA, encoding="utf-8").read().splitlines()
    if not lines or lines[0].split()[0] != plan_hash:
        sys.exit("STOPPED: PLAN.md does not match line 1 of PLAN.sha256")
    frozen = next(l.split("=", 1)[1] for l in lines if l.startswith("# frozen_utc="))
    amend = "none"
    if os.path.exists(AMEND):
        amend = sha256_file(AMEND)
        last = [l for l in lines if l.startswith("# amendment=")]
        if not last or not last[-1].rstrip().endswith(amend):
            sys.exit("STOPPED: PLAN_AMENDMENTS.md does not match the last amendment line of PLAN.sha256")
    return {"plan_sha256": plan_hash, "plan_frozen_utc": frozen, "amendments_sha256": amend}


def libs():
    out = {"python": platform.python_version(), "interpreter": sys.executable}
    from importlib import metadata
    for name in ("numpy", "scipy", "numba", "llvmlite", "scikit-learn", "pandas", "matplotlib"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def project_modules(script_rel):
    """Project .py files that a script imports, followed statically through project-local imports."""
    seen, todo = {}, [os.path.join(ROOT, script_rel)]
    while todo:
        path = todo.pop()
        rel = os.path.relpath(path, ROOT)
        if rel in seen:
            continue
        seen[rel] = path
        tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names.append(node.module)
                names += [f"{node.module}.{a.name}" for a in node.names]
        for name in names:
            parts = name.split(".")
            for base in SEARCH:
                cand = os.path.join(base, *parts) + ".py"
                pkg = os.path.join(base, *parts, "__init__.py")
                for c in (cand, pkg):
                    if os.path.isfile(c) and os.path.relpath(c, ROOT) not in seen:
                        todo.append(c)
                if len(parts) > 1:  # the package's __init__ is imported too
                    init = os.path.join(base, parts[0], "__init__.py")
                    if os.path.isfile(init) and os.path.relpath(init, ROOT) not in seen:
                        todo.append(init)
    return sorted(seen)


def derived(T, R75, R74, F):
    out = {}
    # 1. the 32 large losses of the decoding battery, by the declared range rule and by arm
    rows = T["battery"]["rows"]
    big = sorted(k for k, r in rows.items() if r["point"] >= 0.10 and r["lo"] > 0)
    assert len(big) == T["battery"]["counts"]["delta_ge_0.10_bca_lower_above_0_no_correction"], "battery count differs"
    by_rule, by_arm = {}, {}
    for k in big:
        by_rule[rows[k]["range_rule"]] = by_rule.get(rows[k]["range_rule"], 0) + 1
        by_arm[rows[k]["arm"]] = by_arm.get(rows[k]["arm"], 0) + 1
    out["battery_large_losses"] = {
        "rule": "loss (point) >= 0.10 and BCa 95% lower bound > 0, as results/exp75_tables.json battery.counts",
        "n": len(big), "of_m": T["battery"]["m"],
        "informative": by_rule.get("informative by the declared range rule", 0),
        "uninformative": by_rule.get("uninformative by the declared range rule", 0),
        "fisher_no_rule": by_rule.get("no declared range rule (Fisher information)", 0),
        "range_rule_not_applied": sum(v for k, v in by_rule.items() if k.startswith("range rule not applied")),
        "by_range_rule": by_rule, "by_arm": by_arm, "rows": big,
        "source": "results/exp75_tables.json battery.rows",
    }
    # 2. the adult-dose references (D20)
    a = R75["sets"]["D20"]["adult"]["per_eta"]
    diffs = {}
    for eta, v in a.items():
        diffs[eta] = {"Ddev_minus_D0_clock": v["Ddev_clock"]["point"] - v["D0_clock"]["point"],
                      "Ddev_minus_D0_M": v["Ddev_M"]["point"] - v["D0_M"]["point"]}
    mx = max(abs(x) for d in diffs.values() for x in d.values())
    q = R75["quantities"]
    s_eta0 = q["exp75|D20|adult.eta0|S.typ"]["point"]
    s_dev = R74["sets"]["D20"]["specs"]["core"]["q"]["S.typ"]["point"]
    out["adult_references_D20"] = {
        "per_eta": diffs, "max_abs_Ddev_minus_D0": mx,
        "S_typ_eta0": s_eta0, "S_typ_developmental": s_dev, "ratio_eta0_to_developmental": s_eta0 / s_dev,
        "sources": {"S_typ_eta0": "results/exp75_reading.json quantities['exp75|D20|adult.eta0|S.typ']",
                    "S_typ_developmental": "results/exp74_reading.json sets.D20.specs.core.q['S.typ'] (the gate "
                                           "of PLAN.md 7.1 makes the adult block's developmental read-out equal it)"},
    }
    # 3. the stretch of the KCC2 rise at the declared 45-week delay
    m = F["fits"]["baseline"]["params"]["kcc2_midpoint_pcw"]
    out["kcc2_stretch_45"] = {"kcc2_midpoint_pcw": m, "delay_wk": 45, "factor": (m + 45.0) / m,
                              "rule": "delayed KCC2(t) = typical KCC2(t * m / (m + d)); the 10-90% rise lasts (m + d) / m "
                                      "times as long (Methods, Model and schedule)",
                              "source": "results/exp75_transcript_fits.json fits.baseline.params.kcc2_midpoint_pcw"}
    return out


def a6_v1b(run1, run4):
    """Mean adult sharpness of V1b_typ (run 4) and typ (run 1), 40 seeds each, as Supplementary Table S6 gives them."""
    v = [r["adult"]["mean_selectivity"] for r in run4["records"] if r["arm"] == "V1b_typ"]
    t = [r["adult"]["mean_selectivity"] for r in run1["records"] if r["arm"] == "typ"]
    assert len(v) == 40 and len(t) == 40, (len(v), len(t))
    mv, mt = sum(v) / len(v), sum(t) / len(t)
    return {"V1b_typ_mean": mv, "typ_mean": mt, "ratio": mv / mt, "n_V1b_typ": len(v), "n_typ": len(t),
            "sources": {"V1b_typ": "results/exp70x_additions.json records (arm V1b_typ, adult.mean_selectivity)",
                        "typ": "results/exp70_declared_tests.json records (arm typ, adult.mean_selectivity)"}}


def chloride_schedule(F):
    """The bulk schedule as the unchanged model code computes it, checked against the stored fit."""
    from gabaswitch.developmental import DevelopmentalSchedule
    sched = DevelopmentalSchedule()
    g = sched.grounding
    stored = F["fits"]["baseline"]["params"]
    now = {"kcc2_midpoint_pcw": g.kcc2_midpoint_pcw, "kcc2_slope": g.kcc2_slope,
           "nkcc1_midpoint_pcw": g.nkcc1_midpoint_pcw, "nkcc1_slope": g.nkcc1_slope}
    for k, v in now.items():
        if abs(float(v) - float(stored[k])) > 1e-9:
            sys.exit(f"STOPPED: the model's {k} = {v} differs from the stored fit {stored[k]}")
    return {"nkcc1_20": float(g.nkcc1(20.0)), "nkcc1_60": float(g.nkcc1(60.0)), "nkcc1_500": float(g.nkcc1(500.0)),
            "typ_Egaba_500": float(sched.E_gaba(500.0)), "params_checked": now,
            "code": "gabaswitch.developmental.DevelopmentalSchedule() with its default BrainSpanGrounding; "
                    "E_gaba(500) and grounding.nkcc1(t)"}


def main():
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(var) != "1":
            sys.exit(f"STOPPED: {var} must be 1")
    t0, start = time.time(), utc()
    gate = plan_gate()
    me = os.path.relpath(os.path.abspath(__file__), ROOT)
    common = {
        "role": ROLE, "start_utc": start, "workers": 1,
        "git_head": git("rev-parse", "HEAD").decode().strip(),
        "git_diff_head_sha256": hashlib.sha256(git("diff", "HEAD")).hexdigest(),
        "git_status_sha256": hashlib.sha256(git("status", "--porcelain=v1", "--untracked-files=all")).hexdigest(),
        "script": me, "script_sha256": sha256_file(os.path.abspath(__file__)),
        "lock_sha256": sha256_file(LOCK), "libs": libs(), **gate,
        "note": "Generated by experiments/exp75_settle_derived.py. No network "
                "was simulated and no bootstrap was run; every value is derived from the stored results files named.",
    }
    T, R75, R74, F = (load(INPUTS[k]) for k in ("tables", "exp75_reading", "exp74_reading", "fits"))
    seeds = R75["sets"]["D20"]["seeds"]
    values = derived(T, R75, R74, F)
    run1, run4 = load(INPUTS["run1"]), load(INPUTS["run4"])
    values["a6_v1b_typical"] = a6_v1b(run1, run4)
    del run1, run4
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    values["chloride_schedule"] = chloride_schedule(F)
    rec = dict(common, experiment="exp75_settle_derived", seeds={"D20": seeds, "run1_and_run4": "the 40 declared seeds"},
               inputs_sha256={v: sha256_file(os.path.join(ROOT, v)) for v in INPUTS.values()},
               project_modules_sha256={m: sha256_file(os.path.join(ROOT, m)) for m in sorted(
                   os.path.relpath(getattr(mod, "__file__", "") or "", ROOT) for mod in list(sys.modules.values())
                   if (getattr(mod, "__file__", "") or "").startswith(ROOT + os.sep))},
               values=values)
    side = dict(common, experiment="exp75_settle_stamps", files={})
    for res, script in SIDECAR.items():
        mods = project_modules(script)
        entry = {"sha256_now": sha256_file(os.path.join(ROOT, res)), "written_utc": mtime_utc(os.path.join(ROOT, res)),
                 "script": script, "modules": {}}
        for m in mods:
            p = os.path.join(ROOT, m)
            entry["modules"][m] = {"sha256_now": sha256_file(p), "written_utc": mtime_utc(p),
                                   "written_before_the_results_file": os.path.getmtime(p) < os.path.getmtime(
                                       os.path.join(ROOT, res))}
        entry["all_modules_written_before_the_results_file"] = all(
            v["written_before_the_results_file"] for v in entry["modules"].values())
        side["files"][res] = entry
    side["what"] = ("A sidecar added after the files it names (review_numbers, item 1.3). It records the state when this "
                    "script ran. A module whose write time is earlier than the results file's was not changed after "
                    "that file was written; the git and library stamps here are those of the time this script ran.")
    end = utc()
    for r in (rec, side):
        r["end_utc"], r["wall_s"] = end, round(time.time() - t0, 3)
    p1 = write_new(os.path.join(RES, "exp75_settle_derived.json"), rec)
    p2 = write_new(os.path.join(RES, "exp75_settle_stamps.json"), side)
    print("wrote", os.path.relpath(p1, ROOT), sha256_file(p1))
    print("wrote", os.path.relpath(p2, ROOT), sha256_file(p2))
    v = rec["values"]
    print(json.dumps({"battery": {k: v["battery_large_losses"][k] for k in ("n", "informative", "uninformative",
                                                                             "fisher_no_rule", "range_rule_not_applied",
                                                                             "by_arm")},
                      "adult_max_abs_Ddev_minus_D0": v["adult_references_D20"]["max_abs_Ddev_minus_D0"],
                      "ratio_eta0_to_dev": v["adult_references_D20"]["ratio_eta0_to_developmental"],
                      "stretch": v["kcc2_stretch_45"]["factor"],
                      "a6_v1b_typical": {k: v["a6_v1b_typical"][k] for k in ("V1b_typ_mean", "typ_mean", "ratio")},
                      "chloride_schedule": {k: v["chloride_schedule"][k] for k in ("nkcc1_20", "nkcc1_60", "nkcc1_500",
                                                                                   "typ_Egaba_500")},
                      "sidecar_all_modules_before": {k: e["all_modules_written_before_the_results_file"]
                                                     for k, e in side["files"].items()}}, indent=1))


if __name__ == "__main__":
    main()
