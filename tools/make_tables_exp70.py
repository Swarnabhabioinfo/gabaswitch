"""Supplementary Tables S6 and S7 of experiment 70, and the deposit tables of every read-out.

After the run and the fill (tools/fill_manuscript_exp70.py --final), this script replaces the template rows of
Supplementary Table S6 (completeness and adult read-outs by arm, and adult sharpness by seed) and Supplementary Table S7
(the clamp pilot) in the filled Supplementary Information, and fills the outcome sentence of the Supplementary Fig. S4
legend. It writes two deposit tables (CSV): every adult read-out of every arm and seed, and every per-age trajectory.
Nothing here is a decision quantity; every number is copied or averaged from the run files named under each table.
Checks (any failure stops the script, and the SI file is left unchanged): the run files share one beacon value and seed
list; the zero-sharpness counts equal completeness.sharpness_zero_floor_counts of results/exp70_reading.json (run 1) and
run4.counts of results/exp70s_secondary_reading.json (run 4); each template row is found exactly once. Inputs marked
SYNTHETIC are refused unless --synthetic is given, and with --synthetic the outputs may not go to results/ or replace
the repository's SI files.

Usage (after the fill)
  python3 tools/make_tables_exp70.py --si SUPPLEMENTARY_INFORMATION_SREP_final.md
  python3 tools/make_tables_exp70.py --results DIR --si FILE --out-dir DIR --synthetic      (code test)
The statement quoted from the posted registration under Table S7 ("[s1_probably_out_of_reach; quote ...]") is left for
the authors, who copy it from the posted text.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
OUT_DEFAULT = os.path.join(RESULTS, "exp70_tables")
S6A_ROW = "| [arm] | [1 or 4] | [n] | [n] | [n] | [n] | [mean (s.d.)] | [mean (s.d.)] | [mean (s.d.)] |"
S6A_RUN2 = "| Run 2, controllers | 2 | [n] | [n_failed] | – | – | – | – | – |"
S6A_RUN3 = "| Run 3, Bono and Clopath ceiling | 3 | [n] | [n_failed] | – | – | – | – | – |"
S6B_ROW = "| [seed] | [S] | [S] | [S] | [S] | [S] | [S] | [S] | [S] | [S] | [S] | [hash] |"
S6B_ARMS = ("typ", "clock45", "lag45", "mix45", "dose45", "splitDT45", "typ_cl", "clock45_cl", "lag45_cl", "dose45_cl")
NOTE_OLD = ("[The two tables below are written by a table script after the run, from the files and keys named under each "
            "table. The script and its output hashes are deposited with the data.]")
NOTE_NEW = ("The two tables below were written by tools/make_tables_exp70.py from the files and keys named under each "
            "table; the script and the SHA-256 of its outputs are deposited with the data.")
S4_OLD = "[Outcome as posted: which rung passed, if any, and the K* chosen, from results/exp70_clamp_pilot.json.]"
TRAJ_KEYS = ("mean_selectivity", "rateE", "rateI", "ei_ratio", "plasticity_gain", "E_gaba", "chloride_maturation")


def stop(msg):
    raise SystemExit("make_tables_exp70: " + msg)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(p):
    if not os.path.exists(p):
        stop(f"missing input {p}")
    with open(p) as fh:
        return json.load(fh)


def ok_record(r):
    return r is not None and "failed" not in r and isinstance(r.get("adult"), dict) and \
        r["adult"].get("mean_selectivity") is not None


def msd(v, fmt):
    v = [x for x in v if x is not None]
    if not v:
        return "–"
    sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    return f"{format(float(np.mean(v)), fmt)} ({format(sd, fmt)})"


def arm_rows(J, run, seeds):
    T = {}
    for r in J["records"]:
        T.setdefault(r["arm"], {})[r["seed"]] = r
    rows, counts = [], {}
    for a in J["arms"]:
        recs = [T.get(a, {}).get(s) for s in seeds]
        good = [r for r in recs if ok_record(r)]
        nz = int(sum(r["adult"].get("mean_selectivity_n_zero", 0) for r in good))
        nn = int(sum(r["adult"].get("mean_selectivity_n_nonfinite", 0) for r in good))
        counts[a] = {"n_failed_or_missing": len(seeds) - len(good), "n_zero": nz, "n_nonfinite": nn}
        rows.append(f"| {a} | {run} | {len(good)} | {len(seeds) - len(good)} | {nz} | {nn} | "
                    f"{msd([r['adult'].get('mean_selectivity') for r in good], '.3f')} | "
                    f"{msd([r['adult'].get('rateE') for r in good], '.2f')} | "
                    f"{msd([r['adult'].get('ei_ratio') for r in good], '.3f')} |")
    return rows, counts, T


def replace_once(text, old, new, what):
    n = text.count(old)
    if n != 1:
        stop(f"{what}: template text found {n} times, expected once")
    return text.replace(old, new)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--si", default=os.path.join(ROOT, "SUPPLEMENTARY_INFORMATION_SREP_final.md"))
    ap.add_argument("--out-si", default=None, help="default: overwrite --si")
    ap.add_argument("--out-dir", default=OUT_DEFAULT)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args(argv)
    res, out_si, out_dir = os.path.abspath(a.results), os.path.abspath(a.out_si or a.si), os.path.abspath(a.out_dir)
    R1, R4 = load(os.path.join(res, "exp70_declared_tests.json")), load(os.path.join(res, "exp70x_additions.json"))
    Cd, Ff = load(os.path.join(res, "exp70d_controller_rescoring.json")), load(os.path.join(res,
                                                                                         "exp70f_foreign_ceilings.json"))
    R, S = load(os.path.join(res, "exp70_reading.json")), load(os.path.join(res, "exp70s_secondary_reading.json"))
    P = load(os.path.join(res, "exp70_clamp_pilot.json"))
    run_files = {"exp70_declared_tests.json": R1, "exp70x_additions.json": R4,
                 "exp70d_controller_rescoring.json": Cd, "exp70f_foreign_ceilings.json": Ff}
    marked = {n for n, J in run_files.items() if "SYNTHETIC" in J}
    if a.synthetic:
        if marked != set(run_files):
            stop("--synthetic needs every run file marked SYNTHETIC")
        if os.path.commonpath([out_dir, RESULTS]) == RESULTS or os.path.dirname(out_si) == ROOT:
            stop("synthetic tables may not be written to results/ or over the repository's SI files")
    elif marked:
        stop("input marked SYNTHETIC without --synthetic: " + ", ".join(sorted(marked)))
    seeds = R1["seeds"]
    if not (R4["seeds"] == Cd["seeds"] == seeds and R1["beacon_value"] == R4["beacon_value"] == Cd["beacon_value"]
            == Ff["beacon_value"] == R.get("inputs", {}).get("beacon_value")):
        stop("the run files do not share one beacon value and seed list")
    rows1, cnt1, T1 = arm_rows(R1, 1, seeds)
    rows4, cnt4, T4 = arm_rows(R4, 4, seeds)
    zc = R.get("completeness", {}).get("sharpness_zero_floor_counts", {})
    for arm, c in cnt1.items():
        if arm in zc and zc[arm] != c["n_zero"]:
            stop(f"zero-sharpness count of {arm} differs from the reading file")
    for arm, c in cnt4.items():
        ref = S.get("run4", {}).get("counts", {}).get(arm)
        if ref is not None and any(ref[k] != c[k] for k in ("n_failed_or_missing", "n_zero", "n_nonfinite")):
            stop(f"counts of run-4 arm {arm} differ from the secondary reading")
    n2, n3 = len(Cd["seeds"]), len(Ff["seeds"])
    run2 = f"| Run 2, controllers | 2 | {n2 - Cd['n_failed']} | {Cd['n_failed']} | – | – | – | – | – |"
    run3 = f"| Run 3, Bono and Clopath ceiling | 3 | {n3 - Ff['n_failed']} | {Ff['n_failed']} | – | – | – | – | – |"
    hashes = R1.get("raw_content_sha256", {})
    rows6b = []
    for s in seeds:
        vals = []
        for arm in S6B_ARMS:
            r = T1.get(arm, {}).get(s)
            vals.append(f"{r['adult']['mean_selectivity']:.3f}" if ok_record(r) else "–")
        h = hashes.get(str(s)) or hashes.get(s)
        rows6b.append(f"| {s} | " + " | ".join(vals) + f" | {h[:16] if h else '–'} |")
    # Table S7 and the Supplementary Fig. S4 legend, from the posted pilot file
    with open(a.si, encoding="utf-8") as fh:
        text = fh.read()
    text = replace_once(text, NOTE_OLD, NOTE_NEW, "Table S6 note")
    text = replace_once(text, S6A_ROW, "\n".join(rows1 + rows4), "Table S6a arm rows")
    text = replace_once(text, S6A_RUN2, run2, "Table S6a run 2 row")
    text = replace_once(text, S6A_RUN3, run3, "Table S6a run 3 row")
    text = replace_once(text, S6B_ROW, "\n".join(rows6b), "Table S6b seed rows")
    fmt = {"outside_25pct": lambda v: str(int(v)), "min_share_within": lambda v: f"{v:.3f}",
           "max_clip_fraction": lambda v: f"{v:.3f}", "pass": lambda v: "yes" if v else "no"}
    for K, arms in P["rungs"].items():
        for arm, d in arms.items():
            for field, f in fmt.items():
                text = replace_once(text, f"[rungs.{K}.{arm}.{field}]", f(d[field]), f"Table S7 {K} {arm} {field}")
    text = replace_once(text, "[chosen_settle_bouts]", str(P["chosen_settle_bouts"]), "Table S7 K*")
    passed = [K for K in P["ladder"] if all(P["rungs"][str(K)][x]["pass"] for x in P["arms"])]
    s4 = (f"The first rung that passed was {passed[0]} settling bouts, so K* = {P['chosen_settle_bouts']}." if passed else
          f"No rung passed, so the registered fallback set K* = {P['chosen_settle_bouts']} settling bouts.")
    text = replace_once(text, S4_OLD, s4, "Supplementary Fig. S4 outcome")
    # deposit tables
    os.makedirs(out_dir, exist_ok=True)
    p1, p2 = os.path.join(out_dir, "exp70_readouts_by_arm_and_seed.csv"), os.path.join(out_dir, "exp70_trajectories.csv")
    with open(p1, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["run", "arm", "seed", "status", "adult_mean_selectivity", "adult_rateE", "adult_ei_ratio",
                    "mean_selectivity_n_zero", "mean_selectivity_n_nonfinite", "adult_w_sel"])
        for run, J, T in ((1, R1, T1), (4, R4, T4)):
            for arm in J["arms"]:
                for s in seeds:
                    r = T.get(arm, {}).get(s)
                    if not ok_record(r):
                        w.writerow([run, arm, s, "missing" if r is None else "failed"] + [""] * 6)
                        continue
                    ad, ws = r["adult"], [x for x in (r.get("w_sel_traj") or [])[-3:] if x is not None]
                    w.writerow([run, arm, s, "ok", repr(ad.get("mean_selectivity")), repr(ad.get("rateE")),
                                repr(ad.get("ei_ratio")), ad.get("mean_selectivity_n_zero", ""),
                                ad.get("mean_selectivity_n_nonfinite", ""),
                                repr(float(np.mean(ws))) if len(ws) == 3 else ""])
    with open(p2, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["run", "arm", "seed", "pcw"] + list(TRAJ_KEYS) + ["w_sel", "theta_at_clip"])
        for run, J, T in ((1, R1, T1), (4, R4, T4)):
            for arm in J["arms"]:
                for s in seeds:
                    r = T.get(arm, {}).get(s)
                    if r is None or "failed" in r or "traj" not in r:
                        continue
                    tr = r["traj"]
                    for i, t in enumerate(tr["pcw"]):
                        col = lambda v: "" if v is None or i >= len(v) or v[i] is None else repr(v[i])
                        w.writerow([run, arm, s, repr(t)] + [col(tr.get(k)) for k in TRAJ_KEYS] +
                                   [col(r.get("w_sel_traj")), col(r.get("theta_at_clip_traj"))])
    with open(out_si, "w", encoding="utf-8") as fh:
        fh.write(text)
    man = {"what": "experiment 70 tables (tools/make_tables_exp70.py)", "synthetic": a.synthetic,
           "script_sha256": sha256_file(os.path.abspath(__file__)),
           "inputs_sha256": {n: sha256_file(os.path.join(res, n)) for n in
                             ("exp70_declared_tests.json", "exp70x_additions.json", "exp70d_controller_rescoring.json",
                              "exp70f_foreign_ceilings.json", "exp70_reading.json", "exp70s_secondary_reading.json",
                              "exp70_clamp_pilot.json")},
           "outputs_sha256": {os.path.basename(p): sha256_file(p) for p in (p1, p2, out_si)}}
    with open(os.path.join(out_dir, "TABLES_MANIFEST.json"), "w") as fh:
        json.dump(man, fh, indent=1, sort_keys=True)
    print(f"filled Tables S6 and S7 and the Supplementary Fig. S4 outcome in {out_si}; "
          f"wrote {len(rows1) + len(rows4)} arm rows, {len(rows6b)} seed rows and two deposit tables to {out_dir}")
    print("left for the authors: the statement quoted from the posted registration under Table S7")


if __name__ == "__main__":
    main()
