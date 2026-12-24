#!/usr/bin/env python3
"""S3 Data of the PLOS Computational Biology version: the per-seed adult sharpness that the readings of the analyses
added after the declared run (experiments 74 and 75) average, on the first 20 declared networks (D20), on the 20 new
networks drawn after the plan was fixed (F20) and, for the two specifications that also ran on all 40 declared
networks (dose15 and A4c), on those 40 (D40).


Read-only. It reads the readings and the job files that they list, and writes one CSV file (and, with --check, a JSON
record of its checks) to the paths given on the command line; it refuses any path under results/, figures/,
experiments/, gabaswitch/ or tools/. It imports no project module and runs no simulation. The output is
deterministic: the same inputs give the same bytes.

Inputs (paths relative to the project folder):
  results/exp74_reading_D20_F20_D40.json  sets D20, F20, D40; per specification 'files' (seed -> job file) and the
                                          stored mean q['S.<arm>'].point (experiments/exp74_reading.py, read_set())
  results/exp75_reading_F20.json          sets D20 and F20: each specification's 'files' (in the set's seed order) and
                                          'S_points'; the adult block's 'files'; the stored means with their per-seed
                                          inputs under 'quantities' (F20) and 'D20_quantities' (D20)
  results/exp75_reading.json              'A4c_D40': its 'files' and the per-seed inputs of its quantities
  results/exp75_tables_D20_F20.json       one_table.rows: the reader's name of each specification
  results/exp70_declared_tests.json       the declared records, which the exp74 reading uses for 'core' on D20

The per-seed value is the adult sharpness, the field that the readings average:
  exp74             records[<arm>].adult.mean_selectivity of the listed job file; for 'core' on D20, the declared
                    record of the arm and seed (exp74_reading.py, arm_values() and load_declared_core());
  exp75             records[arm == <arm>].adult.mean_selectivity (exp75_reading.py, S_DEV);
  exp75 adult block records[arm == <arm>].adult_phases[eta == <gain>].adult.sel for each gain (phase_vals()), and,
                    in the rows with an empty gain, the sharpness at the end of development, before the adult epochs
                    (S_DEV), which the reading uses as the typical reference of Ddev and of ts.45;
  A4c (D40)         records[arm == <arm>].adult.mean_selectivity (a4c_family()).
clamp.bistab records no adult sharpness (a descriptive diagnostic of prenatal rates), so it has no rows.

Checks (if one fails, the script stops and writes nothing):
  - every job file names the set, specification and seed that the reading lists it under (D20 dose15 reads the D40
    files of the D20 seeds, as exp74_reading.py does), and its status is not failed;
  - for every set, specification and arm, the mean over seeds, in the reading's seed order, equals the reading's
    stored mean within 1e-12 (exp74: q['S.<arm>'].point; exp75: S_points and the stored quantity
    '...|S.<arm>'); the largest absolute difference is reported; exp75: the per-seed values also equal the stored
    per-seed inputs exactly;
  - the adult block's development rows: their mean equals the exp74 reading's mean of the same arm in 'core' on the
    same set (the gate of PLAN.md section 7.1), and the typical network's values equal the per-seed inputs of Ddev;
  - A4c: the per-seed values equal the stored per-seed inputs of A4c_deficit_H, A4c_D_M_H and A4c_F_H, and the points
    recomputed from them equal the stored points within 1e-12.

Usage:
  python3 -B update_2026-12-02/plos/make_s3_data_ploscb.py --out FILE.csv [--check FILE.json]
"""
import argparse
import csv
import hashlib
import io
import json
import os
import sys

import numpy as np

sys.dont_write_bytecode = True

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
R74 = "results/exp74_reading_D20_F20_D40.json"
R75 = "results/exp75_reading_F20.json"
R75P1 = "results/exp75_reading.json"
TAB = "results/exp75_tables_D20_F20.json"
DECL = "results/exp70_declared_tests.json"
TOL = 1e-12
FORBIDDEN = ("results", "figures", "experiments", "gabaswitch", "tools")

COLUMNS = ["experiment", "set", "spec_id", "spec_name", "seed_position", "seed", "arm", "adult_epochs_gain",
           "adult_sharpness", "reading_key", "source_file", "source_field"]

# Two names that no single row of the one table carries; written here in the one table's style.
NAME_CORE = "Declared arms (core) on this set; their quantities are the D20 and F20 rows of part a of S9 Table"
NAME_ADULT_DEV = ("Adult plasticity block: sharpness at the end of development, before the adult epochs "
                  "(typ, clock45, dose45)")
# exp74 specification ids whose one-table row carries another id
ROW_OF = {"n4.cap505": "decl.N4", "A4c": "decl.A4"}
EXP75_DEV_ARMS = ("typ", "clock45", "lag45", "dose45")
ADULT_ARMS = ("typ", "clock45", "dose45")
A4C_ARMS = ("H_typ", "H_clock", "H_lag", "H_dose")


class CheckFailed(Exception):
    pass


def rel(p):
    return os.path.relpath(p, ROOT)


def load(relpath):
    with open(os.path.join(ROOT, relpath), encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(relpath):
    h = hashlib.sha256()
    with open(os.path.join(ROOT, relpath), "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def num(v):
    """Shortest exact text of a float (Python repr), so that the CSV holds the stored double exactly."""
    if v is None:
        raise CheckFailed("a per-seed value is missing")
    x = float(v)
    if not np.isfinite(x):
        raise CheckFailed("a per-seed value is not finite")
    return repr(x)


def mean_of(vals):
    return float(np.mean(np.asarray(vals, float)))


def guard(path):
    ap = os.path.abspath(path)
    for d in FORBIDDEN:
        base = os.path.join(ROOT, d)
        if ap == base or ap.startswith(base + os.sep):
            raise SystemExit(f"refused: {path} is under {d}/ (this script writes nothing there)")
    upd = os.path.join(ROOT, "update_2026-12-02")
    plos = os.path.join(upd, "plos")
    snaps = os.path.join(plos, "snapshots_before_F20")
    if ap.startswith(upd + os.sep) and not ap.startswith(plos + os.sep):
        raise SystemExit(f"refused: {path} is in update_2026-12-02/ outside plos/")
    if ap.startswith(snaps + os.sep):
        raise SystemExit(f"refused: {path} is in the snapshots folder")
    if os.path.exists(ap) and os.path.dirname(ap) == ROOT:
        raise SystemExit(f"refused: {path} would overwrite a file of the project folder")
    return ap


def one_table_names():
    rows = load(TAB)["one_table"]["rows"]
    return {v["spec"]: v["name"] for v in rows.values()}


def name_of(names, spec):
    key = ROW_OF.get(spec, spec)
    if key not in names:
        raise CheckFailed(f"no row of the one table for specification {spec}")
    return names[key]


# ----------------------------------------------------------------------------------------------------------------
# experiment 74
# ----------------------------------------------------------------------------------------------------------------
def exp74(names, groups, rows):
    r74 = load(R74)
    decl = None
    for set_name, S in r74["sets"].items():
        seeds = [int(x) for x in S["seeds"]]
        for spec, sp in S["specs"].items():
            arms = [k[2:] for k in sp["q"] if k.startswith("S.")]
            if not arms:
                groups.append({"experiment": "exp74", "set": set_name, "spec_id": spec, "rows": 0,
                               "note": "no adult sharpness in the reading (descriptive only)"})
                continue
            if sp.get("missing_seeds"):
                raise CheckFailed(f"exp74 {set_name} {spec}: missing seeds {sp['missing_seeds']}")
            declared = (spec == "core" and set_name in ("D20", "D40"))
            spec_name = NAME_CORE if spec == "core" else name_of(names, spec)
            per_arm = {a: [] for a in arms}
            src = {}
            for s in seeds:
                if declared:
                    if decl is None:
                        decl = {(r["arm"], int(r["seed"])): r for r in load(DECL)["records"]}
                    for a in arms:
                        per_arm[a].append(decl[(a, s)]["adult"]["mean_selectivity"])
                    src[s] = (DECL, "records[arm={arm}, seed=%d].adult.mean_selectivity" % s)
                    continue
                f = sp["files"].get(str(s))
                if f is None:
                    raise CheckFailed(f"exp74 {set_name} {spec}: no job file listed for seed {s}")
                J = load(f)
                want_set = "D40" if (spec == "dose15" and set_name == "D20") else set_name
                if int(J["seed"]) != s or J["spec"] != spec or J["set"] != want_set or J.get("failed"):
                    raise CheckFailed(f"{f}: set, spec or seed differs from the reading's, or the job failed")
                for a in arms:
                    if a not in J["records"]:
                        raise CheckFailed(f"{f}: arm {a} missing")
                    per_arm[a].append(J["records"][a]["adult"]["mean_selectivity"])
                src[s] = (f, "records.{arm}.adult.mean_selectivity")
            g = {"experiment": "exp74", "set": set_name, "spec_id": spec, "arms": arms, "n_seeds": len(seeds),
                 "rows": 0, "max_abs_diff_mean": 0.0}
            for a in arms:
                st = sp["q"]["S." + a]
                if st.get("status") != "ok" or int(st["n"]) != len(seeds):
                    raise CheckFailed(f"exp74 {set_name} {spec} S.{a}: stored mean not ok or n differs")
                d = abs(mean_of(per_arm[a]) - float(st["point"]))
                if d > TOL:
                    raise CheckFailed(f"exp74 {set_name} {spec} S.{a}: mean differs from the stored mean by {d!r}")
                g["max_abs_diff_mean"] = max(g["max_abs_diff_mean"], d)
                for pos, (s, v) in enumerate(zip(seeds, per_arm[a]), 1):
                    f, field = src[s]
                    rows.append(["exp74", set_name, spec, spec_name, pos, s, a, "", num(v),
                                 st["key"], f, field.format(arm=a)])
                    g["rows"] += 1
            groups.append(g)
    return r74


# ----------------------------------------------------------------------------------------------------------------
# experiment 75
# ----------------------------------------------------------------------------------------------------------------
def rec_of(J, arm, f):
    rr = [r for r in J["records"] if r.get("arm") == arm]
    if len(rr) != 1 or "not_available" in rr[0]:
        raise CheckFailed(f"{f}: arm {arm} missing, repeated or not available")
    return rr[0]


def check_job75(J, f, set_name, spec, seed):
    if int(J["seed"]) != seed or J["set"] != set_name or J["spec"] != spec or J.get("status") != "ok":
        raise CheckFailed(f"{f}: set, spec or seed differs from the reading's, or the status is not ok")


def exp75(names, r74, groups, rows):
    r75 = load(R75)
    for set_name in ("D20", "F20"):
        S = r75["sets"][set_name]
        Q = r75["quantities"] if set_name == "F20" else r75["D20_quantities"]
        seeds = [int(x) for x in S["seeds"]]
        if seeds != [int(x) for x in r74["sets"][set_name]["seeds"]]:
            raise CheckFailed(f"{set_name}: the two readings list the seeds in different orders")
        # ---- the adult block
        A = S["adult"]
        files = A["files"]
        if len(files) != len(seeds) or any(f is None for f in files):
            raise CheckFailed(f"exp75 {set_name} adult: a job file is missing")
        tags = list(A["per_eta"].keys())
        dev = {a: [] for a in ADULT_ARMS}
        ph = {(t, a): [] for t in tags for a in ADULT_ARMS}
        for s, f in zip(seeds, files):
            J = load(f)
            check_job75(J, f, set_name, "adult", s)
            for a in ADULT_ARMS:
                r = rec_of(J, a, f)
                dev[a].append(r["adult"]["mean_selectivity"])
                for t in tags:
                    eta = float(A["per_eta"][t]["eta"])
                    p = [x for x in r.get("adult_phases", []) if float(x["eta"]) == eta]
                    if len(p) != 1:
                        raise CheckFailed(f"{f}: arm {a}: gain {eta} missing or repeated")
                    ph[(t, a)].append(p[0]["adult"]["sel"])
        # development rows: no stored mean of their own; checked against the exp74 core means (the gate) and Ddev
        core_q = r74["sets"][set_name]["specs"]["core"]["q"]
        g = {"experiment": "exp75", "set": set_name, "spec_id": "adult (end of development)", "arms": list(ADULT_ARMS),
             "n_seeds": len(seeds), "rows": 0, "max_abs_diff_mean": 0.0,
             "compared_with": "exp74 reading, core, S.<arm> (gate of PLAN.md 7.1); typ also with the per-seed "
                              "inputs of adult.eta0 Ddev_clock"}
        for a in ADULT_ARMS:
            d = abs(mean_of(dev[a]) - float(core_q["S." + a]["point"]))
            if d > TOL:
                raise CheckFailed(f"exp75 {set_name} adult development {a}: mean differs from exp74 core by {d!r}")
            g["max_abs_diff_mean"] = max(g["max_abs_diff_mean"], d)
        ddev = Q[f"exp75|{set_name}|adult.eta0|Ddev_clock"]["per_seed_inputs"][1]
        if [float(x) for x in dev["typ"]] != [float(x) for x in ddev]:
            raise CheckFailed(f"exp75 {set_name} adult development typ: differs from the per-seed inputs of Ddev")
        g["per_seed_inputs_equal"] = True
        for a in ADULT_ARMS:
            for pos, (s, f, v) in enumerate(zip(seeds, files, dev[a]), 1):
                rows.append(["exp75", set_name, "adult", NAME_ADULT_DEV, pos, s, a, "", num(v), "", f,
                             f"records[arm={a}].adult.mean_selectivity"])
                g["rows"] += 1
        groups.append(g)
        # per-gain rows
        for t in tags:
            spec_id = f"adult.{t}"
            gain_txt = t[len("eta"):]
            eta = float(A["per_eta"][t]["eta"])
            if float(gain_txt) != eta:
                raise CheckFailed(f"adult gain tag {t} does not match its gain {eta}")
            g = {"experiment": "exp75", "set": set_name, "spec_id": spec_id, "arms": list(ADULT_ARMS),
                 "n_seeds": len(seeds), "rows": 0, "max_abs_diff_mean": 0.0, "per_seed_inputs_equal": True}
            for a in ADULT_ARMS:
                key = f"exp75|{set_name}|adult.{t}|S.{a}"
                st = Q[key]
                vals = ph[(t, a)]
                d = abs(mean_of(vals) - float(st["point"]))
                if d > TOL:
                    raise CheckFailed(f"{key}: mean differs from the stored mean by {d!r}")
                if [float(x) for x in vals] != [float(x) for x in st["per_seed_inputs"][0]]:
                    raise CheckFailed(f"{key}: per-seed values differ from the stored per-seed inputs")
                g["max_abs_diff_mean"] = max(g["max_abs_diff_mean"], d)
                for pos, (s, f, v) in enumerate(zip(seeds, files, vals), 1):
                    rows.append(["exp75", set_name, spec_id, name_of(names, spec_id), pos, s, a, gain_txt, num(v),
                                 key, f, f"records[arm={a}].adult_phases[eta={gain_txt}].adult.sel"])
                    g["rows"] += 1
            groups.append(g)
        # ---- the development specifications (NKCC1 levels, term-age lag, time shift, transcript fits)
        for spec, sp in S["specs"].items():
            if "not_run" in sp:
                groups.append({"experiment": "exp75", "set": set_name, "spec_id": spec, "rows": 0,
                               "note": sp["not_run"]})
                continue
            files = sp["files"]
            if len(files) != len(seeds) or any(f is None for f in files):
                raise CheckFailed(f"exp75 {set_name} {spec}: a job file is missing")
            arms = [a for a in EXP75_DEV_ARMS if sp["S_points"].get(a) is not None]
            vals = {a: [] for a in arms}
            unread = set()
            for s, f in zip(seeds, files):
                J = load(f)
                check_job75(J, f, set_name, spec, s)
                for a in arms:
                    vals[a].append(rec_of(J, a, f)["adult"]["mean_selectivity"])
                unread |= {r.get("arm") for r in J["records"]} - set(arms)
            g = {"experiment": "exp75", "set": set_name, "spec_id": spec, "arms": arms, "n_seeds": len(seeds),
                 "rows": 0, "max_abs_diff_mean": 0.0, "per_seed_inputs_equal": True,
                 "arms_in_job_files_not_averaged": sorted(x for x in unread if x)}
            for a in arms:
                key = f"exp75|{set_name}|{spec}|S.{a}"
                st = Q[key]
                m = mean_of(vals[a])
                d = max(abs(m - float(sp["S_points"][a])), abs(m - float(st["point"])))
                if d > TOL:
                    raise CheckFailed(f"{key}: mean differs from the stored mean by {d!r}")
                if [float(x) for x in vals[a]] != [float(x) for x in st["per_seed_inputs"][0]]:
                    raise CheckFailed(f"{key}: per-seed values differ from the stored per-seed inputs")
                g["max_abs_diff_mean"] = max(g["max_abs_diff_mean"], d)
                for pos, (s, f, v) in enumerate(zip(seeds, files, vals[a]), 1):
                    rows.append(["exp75", set_name, spec, name_of(names, spec), pos, s, a, "", num(v), key, f,
                                 f"records[arm={a}].adult.mean_selectivity"])
                    g["rows"] += 1
            groups.append(g)


def a4c(names, r74, groups, rows):
    P = load(R75P1)["A4c_D40"]
    seeds = [int(x) for x in r74["sets"]["D40"]["seeds"]]
    files = P["files"]
    if len(files) != len(seeds) or any(f is None for f in files):
        raise CheckFailed("A4c: a job file is missing")
    vals = {a: [] for a in A4C_ARMS}
    for s, f in zip(seeds, files):
        J = load(f)
        check_job75(J, f, "D40", "A4c", s)
        for a in A4C_ARMS:
            vals[a].append(rec_of(J, a, f)["adult"]["mean_selectivity"])
    V = {a: np.asarray(vals[a], float) for a in A4C_ARMS}
    want = {"A4c_deficit_H": [V["H_clock"], V["H_typ"]], "A4c_D_M_H": [V["H_dose"], V["H_typ"]],
            "A4c_F_H": [V["H_typ"] - V["H_lag"], V["H_typ"] - V["H_clock"]]}
    g = {"experiment": "exp75", "set": "D40", "spec_id": "A4c", "arms": list(A4C_ARMS), "n_seeds": len(seeds),
         "rows": 0, "max_abs_diff_point": 0.0, "per_seed_inputs_equal": True,
         "compared_with": "per-seed inputs and points of A4c_deficit_H, A4c_D_M_H and A4c_F_H"}
    for qn, cols in want.items():
        st = P[qn]
        if [[float(x) for x in c] for c in cols] != [[float(x) for x in c] for c in st["per_seed_inputs"]]:
            raise CheckFailed(f"A4c {qn}: per-seed values differ from the stored per-seed inputs")
        if qn == "A4c_F_H":
            pt = float(cols[0].sum() / cols[1].sum())
        else:
            pt = float(1.0 - cols[0].mean() / cols[1].mean())
        d = abs(pt - float(st["point"]))
        if d > TOL:
            raise CheckFailed(f"A4c {qn}: recomputed point differs from the stored point by {d!r}")
        g["max_abs_diff_point"] = max(g["max_abs_diff_point"], d)
    for a in A4C_ARMS:
        for pos, (s, f, v) in enumerate(zip(seeds, files, vals[a]), 1):
            rows.append(["exp75", "D40", "A4c", name_of(names, "A4c"), pos, s, a, "", num(v), "", f,
                         f"records[arm={a}].adult.mean_selectivity"])
            g["rows"] += 1
    groups.append(g)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check")
    a = ap.parse_args()
    out = guard(a.out)
    chk = guard(a.check) if a.check else None
    inputs = [R74, R75, R75P1, TAB, DECL]
    in_sha = {p: sha256_file(p) for p in inputs}
    names = one_table_names()
    groups, rows = [], []
    try:
        r74 = exp74(names, groups, rows)
        exp75(names, r74, groups, rows)
        a4c(names, r74, groups, rows)
    except CheckFailed as e:
        raise SystemExit(f"CHECK FAILED, nothing written: {e}")
    if [sha256_file(p) for p in inputs] != [in_sha[p] for p in inputs]:
        raise SystemExit("an input changed while the script ran; nothing written")
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLUMNS)
    w.writerows(rows)
    data = buf.getvalue().encode("utf-8")
    with open(out, "wb") as fh:
        fh.write(data)
    summary = {
        "what": "S3 Data (PLOS Computational Biology version): per-seed adult sharpness of experiments 74 and 75",
        "made_by": "update_2026-12-02/plos/make_s3_data_ploscb.py",
        "script_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
        "inputs_sha256": in_sha,
        "csv": {"path": out, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "rows": len(rows),
                "columns": COLUMNS},
        "rows_by_experiment_and_set": {},
        "largest_abs_diff_mean": max([g.get("max_abs_diff_mean", 0.0) for g in groups] + [0.0]),
        "largest_abs_diff_point_A4c": max([g.get("max_abs_diff_point", 0.0) for g in groups] + [0.0]),
        "tolerance": TOL,
        "checks_passed": True,
        "groups": groups,
    }
    for r in rows:
        k = f"{r[0]} {r[1]}"
        summary["rows_by_experiment_and_set"][k] = summary["rows_by_experiment_and_set"].get(k, 0) + 1
    if chk:
        with open(chk, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=1)
            fh.write("\n")
    print(f"wrote {out}: {len(rows)} rows, {len(data)} bytes, SHA-256 {summary['csv']['sha256']}")
    print("rows by experiment and set:", summary["rows_by_experiment_and_set"])
    print(f"groups (set x specification): {sum(1 for g in groups if g.get('rows'))} with rows, "
          f"{sum(1 for g in groups if not g.get('rows'))} without")
    print(f"largest |mean - stored mean|: {summary['largest_abs_diff_mean']!r}; "
          f"largest |A4c point - stored point|: {summary['largest_abs_diff_point_A4c']!r}; all checks passed")


if __name__ == "__main__":
    main()
