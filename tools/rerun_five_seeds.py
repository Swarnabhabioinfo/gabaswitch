"""Independent re-run of the first five declared seeds of experiment 70 (DECLARATION_exp70.md, section 10, item 10).

Replication run on the lab machine where the declared run was made. One command:

    python3 tools/rerun_five_seeds.py --beacon <posted beacon value> --main-json <posted exp70_declared_tests.json> \
        --main-x-json <posted exp70x_additions.json>

What it does, with no other input:
 1. makes a fresh clone of this repository at the commit stamped in the posted results (git_head) in a new folder;
 2. in that clone runs experiments/exp70_declared_tests.py --run --beacon ... --first 5 --out <folder>, which refuses
    unless the freeze manifest, the installed packages and the clean tree all verify, and which runs the
    reproduction checks (K7) first; then experiments/exp70x_additions.py the same way (its checks K7x first);
 3. compares, seed by seed, the SHA-256 of the raw output arrays with the posted values. Identical hashes show that
    the posted outputs for these seeds came from the frozen code. If a hash differs (different CPU or libraries),
    every adult read-out of every arm of those seeds must agree: sharpness and E/I ratio within 0.005 (absolute),
    excitatory rate within 0.5%;
 4. writes checks/RERUN_FIVE_SEEDS_<date>.txt with the verification summary.

--code-test DIR runs the same machinery today, before any declared run, on five code-test seeds (fixed test value,
three-age grid), for both harnesses: once in this working tree with 10 workers and once in a fresh clone of HEAD with
3 workers and a fresh numba cache. It prints only PASS/FAIL and counts, never a value.

"""
import argparse, datetime, json, os, platform, re, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HARNESS = os.path.join("experiments", "exp70_declared_tests.py")
HARNESS_X = os.path.join("experiments", "exp70x_additions.py")
CAPS = {k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                         "NUMBA_NUM_THREADS")}
TOL_ABS = 0.005            # sharpness and E/I ratio
TOL_REL_RATE = 0.005       # excitatory rate, relative


def frozen_python() -> str:
    """The interpreter recorded at the freeze (first line of FREEZE_ENV_exp70.txt), else this one."""
    p = os.path.join(ROOT, "FREEZE_ENV_exp70.txt")
    if os.path.exists(p):
        m = re.search(r"\((/[^)]+)\)", open(p).readline())
        if m and os.path.exists(m.group(1)):
            return m.group(1)
    return sys.executable


def fresh_clone(dest: str, commit: str) -> None:
    if os.path.exists(dest):
        sys.exit(f"REFUSED: {dest} already exists; give a new folder")
    subprocess.run(["git", "clone", "--quiet", "--no-hardlinks", ROOT, dest], check=True)
    subprocess.run(["git", "-C", dest, "checkout", "--quiet", commit], check=True)


def harness(cwd: str, args: list, numba_cache: str, log: str, script: str = HARNESS) -> int:
    env = {**os.environ, **CAPS, "NUMBA_CACHE_DIR": numba_cache}
    env = {k: v for k, v in env.items() if not k.startswith("GABASWITCH_")}
    os.makedirs(numba_cache, exist_ok=True)
    with open(log, "w") as fh:
        return subprocess.run([frozen_python(), script] + args, cwd=cwd, env=env, stdout=fh,
                              stderr=subprocess.STDOUT).returncode


def strip(records: list) -> str:
    return json.dumps([{k: v for k, v in r.items() if k != "wall_s"} for r in records], sort_keys=True)


def compare(main: dict, rerun: dict, n: int, show_values: bool) -> dict:
    """Seed-by-seed hash comparison; read-out comparison only where a hash differs."""
    seeds = main["seeds"][:n]
    out = {"seeds_match": rerun["seeds"] == seeds, "n_failed_rerun": rerun["n_failed"], "hash_match": {},
           "readouts_checked": 0, "readouts_out_of_tolerance": 0, "missing": 0}
    if not out["seeds_match"]:
        out["pass"] = False
        return out
    for s in seeds:
        out["hash_match"][str(s)] = main["raw_content_sha256"].get(str(s)) == rerun["raw_content_sha256"].get(str(s))
    idx = lambda js: {(r["arm"], r["seed"]): r for r in js["records"] if "failed" not in r}
    m, q = idx(main), idx(rerun)
    worst = []
    for s in seeds:
        if out["hash_match"][str(s)]:
            continue
        for arm in main["arms"]:
            a, b = m.get((arm, s)), q.get((arm, s))
            if a is None or b is None:
                out["missing"] += 1
                continue
            for key, tol, rel in (("mean_selectivity", TOL_ABS, False), ("ei_ratio", TOL_ABS, False),
                                  ("rateE", TOL_REL_RATE, True)):
                x, y = a["adult"][key], b["adult"][key]
                out["readouts_checked"] += 1
                bad = x is None or y is None or abs(x - y) > (tol * abs(x) if rel else tol)
                out["readouts_out_of_tolerance"] += int(bad)
                if bad and show_values:
                    worst.append(f"seed {s} {arm} {key}: posted {x}, re-run {y}")
    out["records_identical"] = strip([r for r in main["records"] if r["seed"] in seeds]) == strip(rerun["records"])
    out["pass"] = bool(out["n_failed_rerun"] == 0 and out["missing"] == 0 and out["readouts_out_of_tolerance"] == 0)
    if worst:
        out["out_of_tolerance"] = worst
    return out


def real(a) -> None:
    main = json.load(open(a.main_json))
    if main["beacon_value"] != a.beacon:
        sys.exit("REFUSED: --beacon differs from the beacon value stamped in the posted results")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H%MZ")
    work = os.path.abspath(a.work_dir or os.path.join(os.path.expanduser("~"), f"exp70_rerun_{stamp}"))
    clone, outdir = os.path.join(work, "clone"), os.path.join(work, "outputs")
    os.makedirs(work, exist_ok=False)
    print(f"[rerun] fresh clone at {main['git_head'][:12]} in {clone}")
    fresh_clone(clone, main["git_head"])
    t0 = time.time()
    print(f"[rerun] running the first {a.n} declared seeds; the reproduction checks run first (log: {work}/harness.log)")
    rc = harness(clone, ["--run", "--beacon", a.beacon, "--first", str(a.n), "--out", outdir, "--workers",
                         str(a.workers)], os.path.join(work, "numba_cache"), os.path.join(work, "harness.log"))
    if rc != 0:
        sys.exit(f"FAILED: the harness stopped (exit {rc}); see {work}/harness.log")
    res = compare(main, json.load(open(os.path.join(outdir, "exp70_declared_tests.json"))), a.n, show_values=True)
    mainx = json.load(open(a.main_x_json))
    outx = os.path.join(work, "outputs_x")
    print(f"[rerun] running the additions (exp70x) for the same seeds; its checks run first (log: {work}/harness_x.log)")
    rcx = harness(clone, ["--run", "--beacon", a.beacon, "--first", str(a.n), "--out", outx, "--workers", str(a.workers),
                          "--declared-json", os.path.join(outdir, "exp70_declared_tests.json")],
                  os.path.join(work, "numba_cache"), os.path.join(work, "harness_x.log"), HARNESS_X)
    if rcx != 0:
        sys.exit(f"FAILED: the additions harness stopped (exit {rcx}); see {work}/harness_x.log")
    resx = compare(mainx, json.load(open(os.path.join(outx, "exp70x_additions.json"))), a.n, show_values=True)
    verdict = "PASS" if res["pass"] and resx["pass"] else "FAIL"
    cpu = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "unknown")
    lines = [
        "Independent re-run of the first five declared seeds of experiment 70 (DECLARATION_exp70.md, section 10, item 10)",
        f"Finished (UTC): {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}; wall {time.time() - t0:.0f} s",
        f"Commit: {main['git_head']}; beacon: {a.beacon}; seeds: {main['seeds'][:a.n]}",
        f"CPU: {cpu}; python: {frozen_python()}; platform: {platform.platform()}",
        f"Declared run, hashes identical per seed: {res['hash_match']}",
        f"  read-outs compared where a hash differed: {res['readouts_checked']}; out of tolerance: "
        f"{res['readouts_out_of_tolerance']}; missing: {res['missing']}; failed re-run jobs: {res['n_failed_rerun']}",
        *res.get("out_of_tolerance", []),
        f"Additions run (exp70x), hashes identical per seed: {resx['hash_match']}",
        f"  read-outs compared where a hash differed: {resx['readouts_checked']}; out of tolerance: "
        f"{resx['readouts_out_of_tolerance']}; missing: {resx['missing']}; failed re-run jobs: {resx['n_failed_rerun']}",
        *resx.get("out_of_tolerance", []),
        f"VERDICT: {verdict}",
        "",
    ]
    rep = os.path.join(ROOT, "checks", f"RERUN_FIVE_SEEDS_{stamp}.txt")
    open(rep, "w").write("\n".join(lines) + "\n")
    print("\n".join(l for l in lines if l.startswith(("Declared", "Additions", "VERDICT"))) + f"\nreport: {rep}")
    sys.exit(0 if verdict == "PASS" else 1)


def code_test(a) -> None:
    work = os.path.abspath(a.code_test)
    if os.path.exists(work):
        sys.exit(f"REFUSED: {work} already exists")
    os.makedirs(work)
    head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                           text=True).stdout.strip()
    if dirty:
        sys.exit("REFUSED: commit the tracked changes first, so the clone and this tree hold the same code")
    clone = os.path.join(work, "clone")
    fresh_clone(clone, head)
    t0 = time.time()
    rc1 = harness(ROOT, ["--smoke-out", os.path.join(work, "tree_w10"), "--first", str(a.n), "--workers", "10"],
                  os.path.join(work, "numba_tree"), os.path.join(work, "tree_w10.log"))
    t1 = time.time()
    rc2 = harness(clone, ["--smoke-out", os.path.join(work, "clone_w3"), "--first", str(a.n), "--workers", "3"],
                  os.path.join(work, "numba_clone"), os.path.join(work, "clone_w3.log"))
    t2 = time.time()
    rc3 = harness(ROOT, ["--smoke-out", os.path.join(work, "x_tree_w10"), "--first", str(a.n), "--workers", "10"],
                  os.path.join(work, "numba_tree"), os.path.join(work, "x_tree_w10.log"), HARNESS_X)
    t3 = time.time()
    rc4 = harness(clone, ["--smoke-out", os.path.join(work, "x_clone_w3"), "--first", str(a.n), "--workers", "3"],
                  os.path.join(work, "numba_clone"), os.path.join(work, "x_clone_w3.log"), HARNESS_X)
    t4 = time.time()
    if rc1 or rc2 or rc3 or rc4:
        sys.exit(f"FAIL: harness exit codes {rc1}, {rc2}, {rc3}, {rc4}; see the logs in {work}")
    A = json.load(open(os.path.join(work, "tree_w10", "exp70_declared_tests.json")))
    B = json.load(open(os.path.join(work, "clone_w3", "exp70_declared_tests.json")))
    res = compare(A, B, a.n, show_values=False)
    AX = json.load(open(os.path.join(work, "x_tree_w10", "exp70x_additions.json")))
    BX = json.load(open(os.path.join(work, "x_clone_w3", "exp70x_additions.json")))
    resx = compare(AX, BX, a.n, show_values=False)
    print(f"additions (exp70x): {a.n} seeds x {len(AX['arms'])} arms; tree {t3 - t2:.0f} s, clone {t4 - t3:.0f} s; array hashes "
          f"identical: {sum(resx['hash_match'].values())} of {len(resx['hash_match'])} seeds; records identical apart from "
          f"wall time: {resx['records_identical']}; failed jobs: {AX['n_failed']} and {BX['n_failed']}")
    print(f"code test at {head[:12]}: {a.n} code-test seeds x {len(A['arms'])} arms; this tree with 10 workers "
          f"({t1 - t0:.0f} s), fresh clone with 3 workers and a fresh numba cache ({t2 - t1:.0f} s)")
    print(f"seed lists equal: {res['seeds_match']}; array hashes identical: {sum(res['hash_match'].values())} of "
          f"{len(res['hash_match'])} seeds; records identical apart from wall time: {res['records_identical']}; "
          f"failed jobs: {A['n_failed']} and {B['n_failed']}")
    ok = res["pass"] and all(res["hash_match"].values()) and res["records_identical"] and A["n_failed"] == 0
    ok &= resx["pass"] and all(resx["hash_match"].values()) and resx["records_identical"] and AX["n_failed"] == 0
    print(("PASS" if ok else "FAIL") + ". No values printed.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--beacon", metavar="HEX", help="the beacon value posted with the declared run")
    ap.add_argument("--main-json", metavar="PATH", help="the posted results/exp70_declared_tests.json")
    ap.add_argument("--main-x-json", metavar="PATH", help="the posted results/exp70x_additions.json")
    ap.add_argument("--work-dir", metavar="DIR", help="new folder for the clone and outputs (default in your home)")
    ap.add_argument("--n", type=int, default=5, help="number of declared seeds (default 5, as declared)")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--code-test", metavar="DIR", help="code test on code-test seeds, before any declared run")
    a = ap.parse_args()
    if a.code_test:
        code_test(a)
    elif a.beacon and a.main_json and a.main_x_json:
        real(a)
    else:
        ap.error("give --beacon, --main-json and --main-x-json (the re-run), or --code-test DIR")
