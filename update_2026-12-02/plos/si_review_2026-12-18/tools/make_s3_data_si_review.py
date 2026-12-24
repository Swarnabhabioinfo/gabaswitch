#!/usr/bin/env python3
"""S3 Data of the supporting-information review round: the rows of the existing S3 Data (experiments 74 and 75,
made by update_2026-12-02/plos/make_s3_data_ploscb.py, imported and not changed), followed by the per-network adult
sharpness of the pruning check (experiment 76), exported from its job files without any run.


Read-only. Inputs: those of make_s3_data_ploscb.py, plus results/exp76_reading.json (seed order, conditions and the
stored mean of every condition, key exp76|<set>|<grid>|<mode>|S.<arm>), results/exp76_pruning_check_F20.json and
results/exp76_pruning_check_D40.json (the job file of every seed, per grid and mode), the job files they list
(results/exp76_raw_<set>/<grid>.<mode>/seed<seed>.json; records.<arm>.adult.mean_selectivity) and, for one check,
Supplementary_Data_1_readouts_by_arm_and_seed.csv (S1 Data).
Field values follow the S3 Data schema, with reading_key set to the
reading's own stored key (exp76|<set>|<grid>|<mode>|S.<arm>), as the description of the column says (the decision's
text wrote a dot between grid and mode; SR/COORDINATOR_AMENDMENTS.md, C10).

Checks (if one fails, nothing is written):
  - the rows of experiments 74 and 75, written with the twelve columns, are byte for byte the existing S3 Data
    (SHA-256 a33da998c2d0fcd94212cf9ff7acaf39a32fe873e3473bca4b433e1148533e4d);
  - every exp76 job file names the set, grid, mode and seed it is listed under, and holds a finite value for every
    condition; no seed is missing;
  - for every set, grid, mode and condition, the mean over seeds, in the reading's seed order, equals the reading's
    stored mean (S_<arm>.point) within 1e-12, and the reading's n equals the number of seeds;
  - every job folder holds exactly one job file per seed (the folder _checks and files at the folder's root are not
    job folders).
Recorded, not a gate: whether every value of the 40 declared networks on the standard grid in index order equals the
adult sharpness that S1 Data gives for run 1, the same arm and seed (the description of S3 Data says so only if it
does).
Outputs: --out12 (the twelve columns of the existing file, with the exp76 rows added); --out9 (optional: the same rows
without reading_key, source_file and source_field); --check (a JSON record of the checks).

usage: python3 -B -I make_s3_data_si_review.py --out12 FILE [--out9 FILE] [--check FILE]
"""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
PLOS = os.path.join(ROOT, "update_2026-12-02", "plos")
SR = os.path.join(PLOS, "si_review_2026-12-18")
ORIG = os.path.join(PLOS, "make_s3_data_ploscb.py")
OLD_SHA = "a33da998c2d0fcd94212cf9ff7acaf39a32fe873e3473bca4b433e1148533e4d"
R76 = "results/exp76_reading.json"
SUMMARY = {"F20": "results/exp76_pruning_check_F20.json", "D40": "results/exp76_pruning_check_D40.json"}
GRID_NAME = {"G25": "standard grid (25 ages)", "U60": "uniform grid (60 ages, scaled pruning)"}
MODE_NAME = {"coded": "index order (coded)", "random": "random order", "none": "no pruning"}
S1_DATA = "Supplementary_Data_1_readouts_by_arm_and_seed.csv"
TOL = 1e-12


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def inside(p, top):
    return os.path.realpath(p).startswith(os.path.realpath(top) + os.sep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out12", required=True)
    ap.add_argument("--out9")
    ap.add_argument("--check")
    a = ap.parse_args()
    for p in (a.out12, a.out9, a.check):
        if p and not inside(p, SR):
            sys.exit(f"refused: {p} is not inside {SR}")
    spec = importlib.util.spec_from_file_location("s3orig", ORIG)
    s3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s3)
    orig_sha = sha_bytes(open(ORIG, "rb").read())
    names = s3.one_table_names()
    groups, rows = [], []
    r74 = s3.exp74(names, groups, rows)
    s3.exp75(names, r74, groups, rows)
    s3.a4c(names, r74, groups, rows)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(s3.COLUMNS)
    w.writerows(rows)
    if sha_bytes(buf.getvalue().encode("utf-8")) != OLD_SHA:
        sys.exit("CHECK FAILED: the rows of experiments 74 and 75 are not the existing S3 Data; nothing written")
    n_old = len(rows)
    rd = json.load(open(os.path.join(ROOT, R76), encoding="utf-8"))
    rec = {"what": "S3 Data of the supporting-information review round: the existing rows and the pruning check's",
           "made_by": "update_2026-12-02/plos/si_review_2026-12-18/tools/make_s3_data_si_review.py",
           "script_sha256": sha_bytes(open(os.path.abspath(__file__), "rb").read()),
           "imports_unchanged": {"path": os.path.relpath(ORIG, ROOT), "sha256": orig_sha},
           "existing_rows": n_old, "existing_sha256": OLD_SHA, "exp76_groups": [], "tolerance": TOL}
    new = []
    for set_name in ("F20", "D40"):
        summ = json.load(open(os.path.join(ROOT, SUMMARY[set_name]), encoding="utf-8"))
        seeds = rd[set_name]["seeds"]
        for grid in ("G25", "U60"):
            if grid not in rd[set_name]:
                continue
            conds = rd[set_name][grid]["conditions"]
            for mode in ("coded", "random", "none"):
                q = rd[set_name][grid][mode]
                jobs = summ["grids"][grid]["modes"][mode]["job_files"]
                if summ["grids"][grid]["modes"][mode].get("missing_seeds"):
                    sys.exit(f"CHECK FAILED: missing seeds in {set_name} {grid} {mode}")
                folder = os.path.join(ROOT, "results", f"exp76_raw_{set_name}", f"{grid}.{mode}")
                files = sorted(f for f in os.listdir(folder) if f.startswith("seed") and f.endswith(".json"))
                if sorted(f"seed{x}.json" for x in seeds) != files:
                    sys.exit(f"CHECK FAILED: {folder} does not hold exactly one job file per seed")
                vals = {c: [] for c in conds}
                for pos, seed in enumerate(seeds, 1):
                    relp = "results/" + jobs[str(seed)]
                    J = json.load(open(os.path.join(ROOT, relp), encoding="utf-8"))
                    if (J.get("set"), J.get("grid"), J.get("mode"), J.get("seed")) != (set_name, grid, mode, seed):
                        sys.exit(f"CHECK FAILED: {relp} does not name {set_name} {grid} {mode} {seed}")
                    for c in conds:
                        v = J["records"][c]["adult"]["mean_selectivity"]
                        vals[c].append(float(v))
                        key = q["S_" + c]["key"]
                        if key != f"exp76|{set_name}|{grid}|{mode}|S.{c}":
                            sys.exit(f"CHECK FAILED: unexpected stored key {key}")
                        new.append(["exp76", set_name, f"prune.{grid}.{mode}",
                                    f"Pruning check, {GRID_NAME[grid]}, {MODE_NAME[mode]}", pos, seed, c, "",
                                    s3.num(v), key, relp, f"records.{c}.adult.mean_selectivity"])
                g = {"set": set_name, "grid": grid, "mode": mode, "conditions": conds, "n_seeds": len(seeds),
                     "max_abs_diff_mean": 0.0}
                for c in conds:
                    st = q["S_" + c]
                    if st["n"] != len(seeds):
                        sys.exit(f"CHECK FAILED: stored n of {st['key']} is {st['n']}, not {len(seeds)}")
                    d = abs(s3.mean_of(vals[c]) - float(st["point"]))
                    g["max_abs_diff_mean"] = max(g["max_abs_diff_mean"], d)
                    if d > TOL:
                        sys.exit(f"CHECK FAILED: mean of {st['key']} differs from the stored mean by {d}")
                rec["exp76_groups"].append(g)
    # recorded: the D40 rows in index order on the standard grid against S1 Data (run 1, same arm and seed)
    s1 = {}
    with open(os.path.join(ROOT, S1_DATA), encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["run"] == "1":
                s1[(r["arm"], int(r["seed"]))] = r["adult_mean_selectivity"]
    cmp = [(r[6], int(r[5]), r[8]) for r in new if r[1] == "D40" and r[2] == "prune.G25.coded"]
    equal = sum(1 for arm, seed, val in cmp if (arm, seed) in s1 and float(s1[(arm, seed)]) == float(val))
    rec["d40_coded_vs_s1_data_run1"] = {"compared": len(cmp), "found_in_s1_data": sum(1 for a_, s_, v_ in cmp
                                                                                      if (a_, s_) in s1),
                                        "exactly_equal": equal, "all_equal": equal == len(cmp) and len(cmp) > 0}
    allrows = rows + new
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(s3.COLUMNS)
    w.writerows(allrows)
    d12 = buf.getvalue().encode("utf-8")
    open(a.out12, "wb").write(d12)
    rec["csv12"] = {"path": os.path.relpath(a.out12, ROOT), "rows": len(allrows), "bytes": len(d12),
                    "sha256": sha_bytes(d12), "columns": s3.COLUMNS}
    if a.out9:
        keep = [i for i, c in enumerate(s3.COLUMNS) if c not in ("reading_key", "source_file", "source_field")]
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow([s3.COLUMNS[i] for i in keep])
        w.writerows([[r[i] for i in keep] for r in allrows])
        d9 = buf.getvalue().encode("utf-8")
        open(a.out9, "wb").write(d9)
        rec["csv9"] = {"path": os.path.relpath(a.out9, ROOT), "rows": len(allrows), "bytes": len(d9),
                       "sha256": sha_bytes(d9), "columns": [s3.COLUMNS[i] for i in keep]}
    rec["exp76_rows"] = len(new)
    rec["largest_abs_diff_mean_exp76"] = max(g["max_abs_diff_mean"] for g in rec["exp76_groups"])
    rec["checks_passed"] = True
    if a.check:
        json.dump(rec, open(a.check, "w", encoding="utf-8"), indent=1)
    print(f"existing rows {n_old} (byte-identical to the existing S3 Data); exp76 rows {len(new)}; "
          f"largest |mean - stored| {rec['largest_abs_diff_mean_exp76']!r}")
    print("csv12", rec["csv12"]["rows"], rec["csv12"]["bytes"], rec["csv12"]["sha256"])
    if a.out9:
        print("csv9", rec["csv9"]["rows"], rec["csv9"]["bytes"], rec["csv9"]["sha256"])


if __name__ == "__main__":
    main()
