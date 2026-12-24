#!/usr/bin/env python3
"""Experiment 76 -- synaptic pruning check: runs, reproduction check and summaries.

Prepared on 13 December 2026 under the dated plan
update_2026-12-02/plos/rewrite_2026-12-13/runs/PLAN_exp76.md (frozen at 2026-12-13T08:06:52Z; its SHA-256 is in
PLAN_exp76.sha256 beside it).

What it does (plan sections 2, 3, 7, 10 to 12)
  * Reruns typ, clock45, lag45, mix45, dose45 and clockDM45 on the standard grid (25 ages) and typ, clock45, lag45
    and dose45 on the uniform grid (60 ages, pruning scaled), on the 20 new networks (F20) and, on the standard grid,
    on the 40 declared networks (D40), with recurrent E->E pruning as coded, in a seeded random order among synapses
    of equal weight, or not at all.
  * Changes pruning only: a wrapper around gabaswitch.plasticity.structural_prune replaces the original in every
    loaded module that holds it (gabaswitch.plasticity, gabaswitch.network, exp72a, exp71, exp73a and exp50), and a
    call counter checks that every pruning call passes through it. Nothing in gabaswitch/ or in any existing script
    is edited; everything else is the code of the later analyses (experiments/exp74_part1_reruns.py), imported
    unchanged, with its environment and lock gates.
  * Writes new files only (a hard link from a temporary file; on a clash a time-stamped name beside it) and skips a
    job whose valid output exists, so a stopped run can be restarted.

Usage (python3 -B, PYTHONDONTWRITEBYTECODE=1, the five thread
variables at 1, NUMBA_CACHE_DIR=<root>/update_2026-12-02/runs/numba_cache, under nice -n 10):
  --smoke --out DIR                       code test in DIR (outside the project): test seeds, three-age grids
  --run --set F20|D40 --grid G25|U60 --mode coded|random|none [--workers N<=16] [--max-wall S]
  --compare --set F20|D40 --grid G25|U60  reproduction check of the as-coded mode (plan section 7, R1 to R3)
  --summarize --set F20|D40               results/exp76_pruning_check_<set>.json, after all modes
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "analysis")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import exp74_part1_reruns as P74           # the later analyses' machinery, imported unchanged
import exp70_declared_tests as H           # the declared harness (content hash of arrays)
import gabaswitch.plasticity as GP

ROLE = "exp76_pruning_check"
RW = os.path.join(ROOT, "update_2026-12-02", "plos", "rewrite_2026-12-13")
PLAN = os.path.join(RW, "runs", "PLAN_exp76.md")
PLAN_SHA = os.path.join(RW, "runs", "PLAN_exp76.sha256")
RESULTS = os.path.join(ROOT, "results")
NUMBA_CACHE = P74.NUMBA_CACHE
TAG_RANK = 7601                             # plan section 2: rank generator default_rng([seed, 7601])
MODES = ("coded", "random", "none")
GRID_CONDS = {"G25": ("typ", "clock45", "lag45", "mix45", "dose45", "clockDM45"),
              "U60": ("typ", "clock45", "lag45", "dose45")}
SET_GRIDS = {"F20": ("G25", "U60"), "D40": ("G25",), "SMOKE": ("G25", "U60")}
SMOKE_SEEDS = [2 ** 32 - 1, 2 ** 32 - 2, 2 ** 32 - 3]
MAX_WORKERS = 16
STORED_SPEC = {"G25": "core", "U60": "unif"}     # the stored F20 specifications of the later analyses
N9 = ("arm", "seed", "adult", "traj", "w_sel_traj", "theta_at_clip_traj", "x")
REUSE_KEYS = ("plan_sha256_above_amendments", "lock_sha256", "scripts")
DECL_FIELDS = ("seed", "adult", "traj", "w_sel_traj", "theta_at_clip_traj")

# ----------------------------------------------------------------------------------------------------------------- #
# the pruning wrapper (plan section 2)
# ----------------------------------------------------------------------------------------------------------------- #
_ORIG = GP.structural_prune
_STATE = {"mode": None, "rank": None, "calls": 0, "pruned": 0}


def _prune_random(net_state, pruning_rate, base_fraction):
    """As the original, except that ties in weight are broken by the network's seeded random rank."""
    ee = net_state.get("ee_edges")
    if ee is None or ee.size == 0 or pruning_rate <= 0.0:
        return 0
    rank = _STATE["rank"]
    if rank is None or rank.shape != ee.shape:
        raise RuntimeError("exp76: random pruning without a rank of this network's E->E synapses")
    alive_mask = net_state["rec_alive"][ee]
    alive_idx = ee[alive_mask]
    if alive_idx.size == 0:
        return 0
    n_prune = int(np.floor(base_fraction * pruning_rate * alive_idx.size))
    if n_prune < 1:
        return 0
    w = net_state["rec_w"]
    order = np.lexsort((rank[alive_mask], w[alive_idx]))        # primary key: weight; ties: the random rank
    weakest = alive_idx[order[:n_prune]]
    w[weakest] = 0.0
    net_state["rec_alive"][weakest] = False
    return int(n_prune)


def structural_prune_exp76(net_state, pruning_rate, base_fraction=0.04, protect_frac=None):
    """The wrapper bound in place of gabaswitch.plasticity.structural_prune in every module that holds it."""
    mode = _STATE["mode"]
    _STATE["calls"] += 1
    if mode == "coded":
        n = _ORIG(net_state, pruning_rate, base_fraction=base_fraction, protect_frac=protect_frac)
    elif mode == "random":
        n = _prune_random(net_state, pruning_rate, base_fraction)
    elif mode == "none":
        n = 0
    else:
        raise RuntimeError("exp76: structural_prune called with no pruning mode set")
    _STATE["pruned"] += int(n)
    return n


def _holders(fn) -> list:
    out = []
    for name, mod in list(sys.modules.items()):
        d = getattr(mod, "__dict__", None) if mod is not None else None
        if isinstance(d, dict) and d.get("structural_prune") is fn:
            out.append(name)
    return sorted(out)


def patch() -> list:
    names = _holders(_ORIG)
    for n in names:
        sys.modules[n].__dict__["structural_prune"] = structural_prune_exp76
    return names


def unpatch(names):
    for n in names:
        sys.modules[n].__dict__["structural_prune"] = _ORIG


def assert_patched():
    left = _holders(_ORIG)
    if left:
        raise RuntimeError(f"exp76: modules still hold the original structural_prune: {left}")
    need = {"gabaswitch.plasticity", "gabaswitch.network", "exp72a_biophysics_controls"}
    have = set(_holders(structural_prune_exp76))
    if not need <= have:
        raise RuntimeError(f"exp76: the wrapper is not bound in {sorted(need - have)}")


PATCHED = patch()

# ----------------------------------------------------------------------------------------------------------------- #
# gates, stamps, guards (plan section 10)
# ----------------------------------------------------------------------------------------------------------------- #
_CTX = {}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg: str):
    print(f"[exp76 {utc()}] {msg}", flush=True)


def plan_gate() -> dict:
    """The part of PLAN_exp76.md above '## Amendments' must have the SHA-256 recorded at the freeze."""
    if not os.path.exists(PLAN_SHA) or not os.path.exists(PLAN):
        sys.exit("REFUSED: PLAN_exp76.md or PLAN_exp76.sha256 is missing")
    lines = open(PLAN_SHA).read().splitlines()
    full_want = lines[0].split()[0]
    above_want = [ln.split("=", 1)[1].split()[0] for ln in lines if ln.startswith("# sha256_above_amendments=")][0]
    frozen = [ln.split("=", 1)[1].strip() for ln in lines if ln.startswith("# frozen_utc=")][0]
    d = open(PLAN, "rb").read()
    i = d.find(b"\n## Amendments\n")
    if i < 0:
        sys.exit("REFUSED: PLAN_exp76.md has no line '## Amendments'")
    above = sha256_bytes(d[:i + 1])
    if above != above_want:
        sys.exit("REFUSED: the part of PLAN_exp76.md above '## Amendments' differs from the frozen plan")
    full = sha256_bytes(d)
    return {"plan_sha256_frozen": full_want, "plan_sha256_now": full, "plan_amended": full != full_want,
            "plan_sha256_above_amendments": above, "plan_frozen_utc": frozen}


def file_sha(path: str) -> str:
    return P74.sha256_file(path)


def numba_cache_hashes() -> dict:
    out = {}
    for f in sorted(glob.glob(os.path.join(NUMBA_CACHE, "**", "*"), recursive=True)):
        if os.path.isfile(f):
            out[os.path.relpath(f, ROOT)] = file_sha(f)
    return out


def input_files(stored_root: str) -> list:
    """Every input named in plan sections 7 and 8 that the runs and checks read."""
    fs = [os.path.join(ROOT, p) for p in P74.INPUT_FILES]
    fs += [os.path.join(RESULTS, n) for n in ("exp75_fresh_seeds.json", "exp70_reading.json",
                                               "exp74_reading_D20_F20_D40.json", "exp70s_secondary_reading.json",
                                               "exp57_foreign_bonoclopath.json")]
    fs += [os.path.join(ROOT, "Supplementary_Data_2_trajectories.csv")]
    fs += sorted(glob.glob(os.path.join(stored_root, "exp74_raw_F20", "core", "seed*")))
    fs += sorted(glob.glob(os.path.join(stored_root, "exp74_raw_F20", "unif", "seed*")))
    fs += sorted(glob.glob(os.path.join(stored_root, "exp70_raw", "seed*.npz")))
    return [f for f in dict.fromkeys(fs) if os.path.exists(f)]


def input_hashes(stored_root: str) -> dict:
    return {os.path.relpath(f, ROOT): file_sha(f) for f in input_files(stored_root)}


def seeds_of(set_name: str) -> list:
    if set_name == "SMOKE":
        return list(SMOKE_SEEDS)
    return [int(s) for s in P74.set_seeds(set_name)]       # F20: checked against the stored beacon value


def prepare(out_root: str, smoke: bool, n_workers: int):
    P74.env_gate(result_mode=True)
    st = {"role": ROLE, "experiment": "exp76_pruning_check"}
    st.update(plan_gate())
    st.update(P74.lock_gate())
    st.update(P74.git_stamps())
    st["n_workers"] = int(n_workers)
    st["kappa_prune"] = P74.KAPPA
    st["kappa_stdp_U60"] = P74.K_STDP_U60
    st["rank_tag"] = TAG_RANK
    st["patched_modules"] = list(PATCHED)
    st["numba_cache_sha256"] = numba_cache_hashes()
    if smoke:
        st["code_test"] = True
    _CTX.update(out_root=out_root, smoke=smoke, stamps=st, stored_root=_CTX.get("stored_root", RESULTS))
    _CTX["inputs0"] = input_hashes(_CTX["stored_root"])
    _CTX["stamps"]["inputs"] = _CTX["inputs0"]
    assert_patched()
    # compile the kernels once in the parent, as the later analyses do, so that the forked workers inherit them
    net, f, g, nb = P74.build_core("typ", P74.TEST_SEED)
    net.run_epoch(20.0, n_bouts=1, learn=False)


def guards_after() -> dict:
    nc = numba_cache_hashes()
    ih = input_hashes(_CTX["stored_root"])
    return {"numba_cache_unchanged": nc == _CTX["stamps"]["numba_cache_sha256"],
            "inputs_unchanged": ih == _CTX["inputs0"], "patch_in_place": not _holders(_ORIG)}


# ----------------------------------------------------------------------------------------------------------------- #
# one development in one mode (develop_one of the later analyses, step by step) and its diagnostics
# ----------------------------------------------------------------------------------------------------------------- #
def conditions(grid_name: str) -> list:
    if grid_name == "G25":
        return [(a, "core", a) for a in P74.CORE_ARMS if a in GRID_CONDS["G25"]]
    want = GRID_CONDS["U60"]
    return [(lab, fam, sd) for lab, fam, sd, settle in P74._arms("unif") if lab in want]


def rank_for(seed: int, n_ee: int) -> np.ndarray:
    return np.random.default_rng([int(seed), TAG_RANK]).permutation(int(n_ee))


def diagnostics(net, mode, calls, pruned, w0, alive0, n_plastic) -> dict:
    st = net.state
    ee = st["ee_edges"]
    ne = int(st["N_E"])
    alive = st["rec_alive"][ee]
    src = st["rec_src_of_edge"][ee]
    tgt = st["rec_targets"][ee]
    out_a, out_0 = np.bincount(src[alive], minlength=ne), np.bincount(src, minlength=ne)
    in_a, in_0 = np.bincount(tgt[alive], minlength=ne), np.bincount(tgt, minlength=ne)
    other = np.ones(st["rec_w"].size, bool)
    other[ee] = False
    other_same = bool(np.array_equal(st["rec_w"][other], w0[other]) and
                      np.array_equal(st["rec_alive"][other], alive0[other]))
    n_dead = int(alive0[ee].sum() - alive.sum())
    rng_state = json.dumps(net.rng.bit_generator.state, sort_keys=True, default=str)
    return {"mode": mode, "ee_initial": int(ee.size), "ee_alive_final": int(alive.sum()),
            "share_pruned": float(1.0 - alive.sum() / ee.size),
            "n_E_no_ee_output": int(np.sum(out_a == 0)), "n_E_no_ee_output_initially": int(np.sum(out_0 == 0)),
            "n_E_no_ee_input": int(np.sum(in_a == 0)), "n_E_no_ee_input_initially": int(np.sum(in_0 == 0)),
            "wrapper_calls": int(calls), "plastic_bouts": int(n_plastic), "calls_ok": int(calls) == int(n_plastic),
            "wrapper_pruned": int(pruned), "pruned_consistent": int(pruned) == n_dead,
            "other_synapses_unchanged": other_same, "rng_end_sha256": sha256_bytes(rng_state.encode()),
            "rank_tag": TAG_RANK if mode == "random" else None}


def develop_mode(label, fam, sd, seed, mode, smoke=False):
    """develop_one of experiments/exp74_part1_reruns.py with the pruning mode set before development."""
    t0 = time.time()
    if fam == "core":
        net, f, grid, n_bouts = P74.build_core(sd, seed)
    else:
        net, f, grid, n_bouts = P74.FAMILY_BUILDERS[fam](sd, seed)
    if smoke:
        grid = P74.smoke_grid(grid)
    tp = P74.tie_pre(net, grid, n_bouts)
    st = net.state
    w0, alive0 = st["rec_w"].copy(), st["rec_alive"].copy()
    _STATE.update(mode=mode, calls=0, pruned=0,
                  rank=rank_for(seed, st["ee_edges"].size) if mode == "random" else None)
    try:
        h = net.develop(grid, n_bouts=n_bouts, probe=True, dev_fn=f)
    finally:
        calls, pruned = _STATE["calls"], _STATE["pruned"]
        _STATE.update(mode=None, rank=None, calls=0, pruned=0)
    meta = {"family": fam, "construction": sd if isinstance(sd, dict) else {"arm": sd},
            "settle": (net.r_settle_K if net.r_settle_K is not None else None), "grid_name": P74.grid_name_of(grid)}
    rec, arrays = P74.make_record(net, h, grid, n_bouts, label, seed, P74._san(meta))
    rec["x"]["TIE"] = dict(tp, **P74.tie_post(net, tp))
    rec["wall_s"] = time.time() - t0
    rec["exp76"] = diagnostics(net, mode, calls, pruned, w0, alive0, len(grid) * int(n_bouts))
    rec["exp76"]["checks_ok"] = record_checks(rec, mode)
    arrays["ee_alive_packed"] = np.packbits(st["rec_alive"][st["ee_edges"]])
    return rec, arrays, net


def record_checks(rec, mode) -> bool:
    """Plan section 11, items 2 to 4, for one development."""
    e, tie = rec["exp76"], rec["x"]["TIE"]
    ok = bool(e["calls_ok"] and e["other_synapses_unchanged"] and e["pruned_consistent"])
    if mode == "coded":
        ok &= bool(tie["pre_ok"] and tie["post_ok"])
    elif mode == "random":
        ok &= bool(tie["count_matches_prediction"] and tie["alive_weights_ok"])
    elif mode == "none":
        ok &= e["ee_alive_final"] == e["ee_initial"] and all(int(v) == e["ee_initial"] for v in rec["x"]["ee_alive"])
    return bool(ok)


# ----------------------------------------------------------------------------------------------------------------- #
# jobs (one set, grid, mode and seed), files, restart
# ----------------------------------------------------------------------------------------------------------------- #
def job_dir(set_name, grid_name, mode, root=None) -> str:
    return os.path.join(root or _CTX["out_root"], f"exp76_raw_{set_name}", f"{grid_name}.{mode}")


def job_paths(set_name, grid_name, mode, seed):
    d = job_dir(set_name, grid_name, mode)
    return os.path.join(d, f"seed{seed}.json"), os.path.join(d, f"seed{seed}.npz")


def candidates(d: str, seed) -> list:
    stem = f"seed{seed}"
    return sorted((c for c in glob.glob(os.path.join(d, stem + "*.json"))
                   if os.path.basename(c)[len(stem):len(stem) + 1] == "."), key=os.path.getmtime)


def valid_job(path: str, grid_name: str, current_scripts: bool):
    """The parsed job file and its arrays if it passes the content check, else (None, None)."""
    try:
        d = json.load(open(path))
        st = d.get("stamps", {})
        keys = REUSE_KEYS if current_scripts else tuple(k for k in REUSE_KEYS if k != "scripts")
        if any(st.get(k) != _CTX["stamps"].get(k) for k in keys):
            return None, None
        if d.get("failed") or not d.get("records"):
            return None, None
        if sorted(d["records"]) != sorted(a for a, _, _ in conditions(grid_name)):
            return None, None
        for r in d["records"].values():
            if any(k not in r for k in N9) or "exp76" not in r:
                return None, None
        zp = os.path.join(os.path.dirname(path), d.get("npz_file", ""))
        if not d.get("npz_file") or not os.path.exists(zp):
            return None, None
        z = np.load(zp)
        if H.content_sha256({k: z[k] for k in z.files}) != d.get("arrays_content_sha256"):
            return None, None
        d["_file"] = os.path.relpath(path, _CTX["out_root"])
        return d, z
    except Exception:
        return None, None


def load_job(set_name, grid_name, mode, seed, current_scripts=False):
    d = job_dir(set_name, grid_name, mode)
    for c in reversed(candidates(d, seed)):
        dd, z = valid_job(c, grid_name, current_scripts)
        if dd is not None:
            return dd, z
    return None, None


def run_job(args) -> dict:
    set_name, grid_name, mode, seed, attempt = args
    js, nz = job_paths(set_name, grid_name, mode, seed)
    if load_job(set_name, grid_name, mode, seed, current_scripts=True)[0] is not None:
        return {"set": set_name, "grid": grid_name, "mode": mode, "seed": seed, "status": "reused", "wall_s": 0.0}
    t0, start = time.time(), utc()
    out = {"experiment": "exp76_pruning_check", "set": set_name, "grid": grid_name, "mode": mode, "seed": int(seed),
           "role": ROLE, "attempt": int(attempt)}
    try:
        assert_patched()
        fp0 = P74.fingerprint()
        recs, arrays = {}, {}
        for label, fam, sd in conditions(grid_name):
            rec, arr, _ = develop_mode(label, fam, sd, seed, mode, smoke=_CTX["smoke"])
            recs[label] = rec
            arrays.update({f"{label}__{k}": v for k, v in arr.items()})
        if P74.fingerprint() != fp0:
            raise RuntimeError("shared state changed during the job (fingerprint)")
        out["records"] = recs
    except Exception:
        out["failed"] = traceback.format_exc()
        recs, arrays = {}, {}
    out["start_utc"], out["end_utc"], out["wall_s"] = start, utc(), time.time() - t0
    out["stamps"] = dict(_CTX["stamps"], scripts=P74.script_stamps())
    out["stamps"].pop("inputs", None)
    out["arrays_content_sha256"] = H.content_sha256(arrays) if arrays else None
    if arrays:
        out["npz_file"] = os.path.basename(P74.write_new(nz, P74.npz_bytes(arrays)))
    jw = P74.write_new(js, json.dumps(P74._san(out), allow_nan=False).encode())
    status = "failed" if "failed" in out else "ok"
    return {"set": set_name, "grid": grid_name, "mode": mode, "seed": int(seed), "status": status,
            "wall_s": out["wall_s"], "file": os.path.relpath(jw, _CTX["out_root"]),
            "checks_ok": all(r["exp76"]["checks_ok"] for r in recs.values()) if recs else False,
            "error": out.get("failed", "")[-600:]}


def checks_dir(set_name) -> str:
    return os.path.join(_CTX["out_root"], f"exp76_raw_{set_name}", "_checks")


def write_check(set_name, name, obj) -> str:
    return P74.write_new(os.path.join(checks_dir(set_name), f"{name}.json"),
                         json.dumps(P74._san(obj), allow_nan=False, indent=1).encode())


def newest_check(set_name, name):
    fs = sorted(glob.glob(os.path.join(checks_dir(set_name), f"{name}.json")) +
                glob.glob(os.path.join(checks_dir(set_name), f"{name}.*.json")), key=os.path.getmtime)
    return (json.load(open(fs[-1])), fs[-1]) if fs else (None, None)


def reproduction_passed() -> tuple[bool, list]:
    """Plan section 12, rule 1: random and none run only after R1 to R4 passed for every set and grid."""
    bad = []
    for s, grids in (("F20", ("G25", "U60")), ("D40", ("G25",))):
        for g in grids:
            c, f = newest_check(s, f"reproduction_{g}")
            if not (c and c.get("ok") is True):
                bad.append(f"{s} {g}: reproduction (R1 to R3) {'missing' if c is None else 'failed'}")
        c, f = newest_check(s, "coded_summaries")
        if not (c and c.get("ok") is True):
            bad.append(f"{s}: stored summaries (R4) {'missing' if c is None else 'failed'}")
    return not bad, bad


def run_piece(set_name, grid_name, mode, n_workers, max_wall):
    if grid_name not in SET_GRIDS[set_name]:
        sys.exit(f"--grid {grid_name} is not planned for --set {set_name}")
    if mode != "coded" and set_name != "SMOKE":
        ok, why = reproduction_passed()
        if not ok:
            sys.exit("REFUSED (plan section 12, rule 1): the as-coded mode has not passed the reproduction check: "
                     + "; ".join(why))
    seeds = seeds_of(set_name)
    _CTX["stamps"]["scripts"] = P74.script_stamps()      # after every import, so a restart can reuse valid jobs
    t0, start = time.time(), utc()
    deadline = t0 + max_wall if max_wall else None
    tasks = [(set_name, grid_name, mode, s, 1) for s in seeds]
    log(f"piece {set_name} {grid_name} {mode}: {len(tasks)} jobs, {n_workers} workers, plan "
        f"{_CTX['stamps']['plan_sha256_frozen'][:12]}, patched {PATCHED}")
    res, not_run = P74.pool_map_ordered(run_job, tasks, n_workers, deadline=deadline)
    failed = [t for t, r in res if r["status"] == "failed"]
    if failed:
        log(f"{len(failed)} failed jobs; rerun once from identical inputs (plan section 12, rule 3)")
        res2, nr2 = P74.pool_map_ordered(run_job, [(t[0], t[1], t[2], t[3], 2) for t in failed], n_workers)
        res += res2
        not_run += nr2
    g = guards_after()
    summary = {"piece": f"{set_name}.{grid_name}.{mode}", "start_utc": start, "end_utc": utc(),
               "wall_s": time.time() - t0, "n_workers": n_workers, "max_wall_s": max_wall,
               "status_counts": {k: sum(1 for _, r in res if r["status"] == k) for k in ("ok", "reused", "failed")},
               "jobs": [r for _, r in res], "not_run_seeds": [t[3] for t in not_run], "guards": g,
               "stamps": {k: v for k, v in _CTX["stamps"].items() if k != "inputs"}}
    p = write_check(set_name, f"piece_{grid_name}.{mode}", summary)
    bad_checks = [r["seed"] for _, r in res if r["status"] == "ok" and not r.get("checks_ok")]
    log(f"piece done in {summary['wall_s']:.0f} s: {summary['status_counts']}; not run (time): "
        f"{len(not_run)}; per-development checks failed in seeds {bad_checks or 'none'}; guards {g}; log "
        f"{os.path.relpath(p, ROOT) if p.startswith(ROOT) else p}")
    if not all(g.values()):
        sys.exit("STOPPED (plan section 11, item 6): the numba cache or an input file changed, or the patch is gone")
    return summary


# ----------------------------------------------------------------------------------------------------------------- #
# the reproduction check of the as-coded mode (plan section 7, R1 to R3)
# ----------------------------------------------------------------------------------------------------------------- #
def _strip(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k not in ("wall_s", "exp76")}


def _stored_exp74(stored_root, set_name, grid_name, seed):
    """The stored job of the later analyses (exp74 format) and its arrays; the file must pass its content hash."""
    d = os.path.join(stored_root, f"exp74_raw_{set_name}", STORED_SPEC[grid_name])
    js = os.path.join(d, f"seed{seed}.json")
    dd = json.load(open(js))
    if dd.get("failed"):
        raise RuntimeError(f"stored job {js} failed")
    z = np.load(os.path.join(d, dd["npz_file"]))
    if H.content_sha256({k: z[k] for k in z.files}) != dd["arrays_content_sha256"]:
        raise RuntimeError(f"stored arrays of {js} fail their content hash")
    return dd, z, os.path.relpath(js, ROOT) if js.startswith(ROOT) else js


def compare(set_name, grid_name, style=None, stored_root=None) -> dict:
    """R1/R2 (style 'exp74': whole records and arrays against the stored F20 jobs) or R3 (style 'declared': the
    declared records and raw arrays). Exact equality only."""
    stored_root = stored_root or RESULTS
    style = style or ("declared" if set_name == "D40" else "exp74")
    seeds = seeds_of(set_name)
    out = {"set": set_name, "grid": grid_name, "style": style, "utc": utc(), "tolerance": "exact",
           "per_seed": {}, "n_records": 0, "n_records_equal": 0, "n_arrays": 0, "n_arrays_equal": 0, "missing": []}
    if style == "declared":
        D = json.load(open(os.path.join(stored_root, "exp70_declared_tests.json")))
        decl = {(r["arm"], int(r["seed"])): r for r in D["records"]}
    for s in seeds:
        dd, z = load_job(set_name, grid_name, "coded", s)
        if dd is None:
            out["missing"].append(s)
            continue
        ps = {"file": dd["_file"]}
        if style == "exp74":
            sd, sz, sfile = _stored_exp74(stored_root, set_name if set_name != "SMOKE" else "SMOKE", grid_name, s)
            ps["stored_file"] = sfile
        else:
            zp = os.path.join(stored_root, "exp70_raw", f"seed{s}.npz")
            sz = np.load(zp)
            ps["stored_file"] = os.path.relpath(zp, ROOT) if zp.startswith(ROOT) else zp
        for lab, _, _ in conditions(grid_name):
            mine = dd["records"][lab]
            if style == "exp74":
                ok, diff = P74.same_fields(_strip(mine), _strip(sd["records"][lab]), skip=("wall_s", "exp76"))
                xdiff = sorted(k for k in set(mine["x"]) | set(sd["records"][lab]["x"])
                               if P74.jround(mine["x"].get(k)) != P74.jround(sd["records"][lab]["x"].get(k)))
            else:
                ok, diff = P74.same_fields({k: mine[k] for k in DECL_FIELDS},
                                           {k: decl[(lab, int(s))][k] for k in DECL_FIELDS}, skip=())
                xdiff = []
            a_ok = {}
            for k in ("W_ff", "devprobe_adult"):
                a, b = np.asarray(z[f"{lab}__{k}"], float), np.asarray(sz[f"{lab}__{k}"], float)
                a_ok[k] = bool(a.shape == b.shape and np.array_equal(a, b))
            out["n_records"] += 1
            out["n_records_equal"] += int(ok)
            out["n_arrays"] += 2
            out["n_arrays_equal"] += sum(a_ok.values())
            ps[lab] = {"record_equal": bool(ok), "record_diff": diff, "x_diff": xdiff, "arrays_equal": a_ok,
                       "adult_sharpness": mine["adult"]["mean_selectivity"],
                       "adult_sharpness_equal": bool(mine["adult"]["mean_selectivity"] ==
                                                     (sd["records"][lab] if style == "exp74" else
                                                      decl[(lab, int(s))])["adult"]["mean_selectivity"])}
        out["per_seed"][str(s)] = ps
    out["ok"] = bool(not out["missing"] and out["n_records"] == len(seeds) * len(conditions(grid_name)) and
                     out["n_records_equal"] == out["n_records"] and out["n_arrays_equal"] == out["n_arrays"])
    return out


# ----------------------------------------------------------------------------------------------------------------- #
# summaries after all modes (plan section 10): checks across modes, diagnostics, wall times
# ----------------------------------------------------------------------------------------------------------------- #
def _agg(vals) -> dict:
    v = np.asarray(vals, float)
    return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "n": int(v.size)}


def summarize(set_name) -> dict:
    seeds = seeds_of(set_name)
    out = {"experiment": "exp76_pruning_check", "set": set_name, "seeds": seeds, "utc": utc(),
           "label": {"F20": "the 20 new networks (govern)", "D40": "the 40 declared networks",
                     "SMOKE": "code test (test seeds, three-age grids)"}[set_name],
           "stamps": {k: v for k, v in _CTX["stamps"].items() if k != "inputs"}, "grids": {}}
    all_ok = True
    for g in SET_GRIDS[set_name]:
        conds = [a for a, _, _ in conditions(g)]
        G = {"conditions": conds, "modes": {}, "cross_mode": {}}
        jobs = {m: {s: load_job(set_name, g, m, s) for s in seeds} for m in MODES}
        for m in MODES:
            got = {s: jz for s, jz in jobs[m].items() if jz[0] is not None}
            missing = [s for s in seeds if s not in got]
            scripts = sorted({hashlib.sha256(json.dumps(jz[0]["stamps"]["scripts"], sort_keys=True).encode())
                              .hexdigest() for jz in got.values()})
            recs = {(a, s): jz[0]["records"][a] for s, jz in got.items() for a in conds}
            failed_checks = sorted(f"{a}:{s}" for (a, s), r in recs.items() if not r["exp76"]["checks_ok"])
            M = {"n_jobs": len(got), "missing_seeds": missing, "n_developments": len(recs),
                 "job_files": {str(s): jz[0]["_file"] for s, jz in got.items()},
                 "job_wall_s_sum": float(sum(jz[0]["wall_s"] for jz in got.values())),
                 "development_wall_s": _agg([r["wall_s"] for r in recs.values()]) if recs else None,
                 "job_start_utc_first": min((jz[0]["start_utc"] for jz in got.values()), default=None),
                 "job_end_utc_last": max((jz[0]["end_utc"] for jz in got.values()), default=None),
                 "scripts_stamps": scripts, "mixed_code": len(scripts) > 1,
                 "per_development_checks_failed": failed_checks, "diag": {}}
            for a in conds:
                rr = [recs[(a, s)]["exp76"] for s in seeds if (a, s) in recs]
                if rr:
                    M["diag"][a] = {k: _agg([r[k] for r in rr]) for k in
                                    ("share_pruned", "n_E_no_ee_output", "n_E_no_ee_input", "ee_initial",
                                     "ee_alive_final", "wrapper_calls", "n_E_no_ee_output_initially")}
            M["ok"] = bool(not missing and not failed_checks and len(scripts) == 1)
            G["modes"][m] = M
        # plan section 11, items 3 and 5: the same pruned counts (coded, random) and the same random stream
        rng_bad, count_bad, none_bad = [], [], []
        for a in conds:
            for s in seeds:
                r = {m: (jobs[m][s][0]["records"][a] if jobs[m][s][0] is not None else None) for m in MODES}
                if any(v is None for v in r.values()):
                    continue
                if len({r[m]["exp76"]["rng_end_sha256"] for m in MODES}) != 1:
                    rng_bad.append(f"{a}:{s}")
                if r["coded"]["x"]["ee_alive"] != r["random"]["x"]["ee_alive"]:
                    count_bad.append(f"{a}:{s}")
                if r["none"]["exp76"]["ee_alive_final"] != r["none"]["exp76"]["ee_initial"]:
                    none_bad.append(f"{a}:{s}")
        G["cross_mode"] = {"rng_end_state_equal_all_modes_failures": rng_bad,
                           "random_pruned_counts_equal_coded_failures": count_bad,
                           "none_pruned_any_failures": none_bad}
        for m in MODES:
            G["modes"][m]["check_of_mode_ok"] = bool(
                G["modes"][m]["ok"] and not rng_bad and
                (m != "random" or not count_bad) and (m != "none" or not none_bad))
            all_ok &= G["modes"][m]["check_of_mode_ok"]
        rep, rf = newest_check(set_name, f"reproduction_{g}")
        G["reproduction"] = ({"ok": rep.get("ok"), "file": os.path.relpath(rf, ROOT) if rf.startswith(ROOT) else rf,
                              "n_records": rep.get("n_records"), "n_records_equal": rep.get("n_records_equal"),
                              "n_arrays": rep.get("n_arrays"), "n_arrays_equal": rep.get("n_arrays_equal"),
                              "style": rep.get("style"), "utc": rep.get("utc")} if rep else None)
        pieces = sorted(glob.glob(os.path.join(checks_dir(set_name), f"piece_{g}.*.json")), key=os.path.getmtime)
        G["pieces"] = [{k: v for k, v in json.load(open(p)).items() if k in ("piece", "start_utc", "end_utc", "wall_s",
                                                                              "status_counts", "guards", "n_workers")}
                       | {"file": os.path.relpath(p, ROOT) if p.startswith(ROOT) else p} for p in pieces]
        out["grids"][g] = G
    c, cf = newest_check(set_name, "coded_summaries")
    out["stored_summaries_R4"] = ({"ok": c.get("ok"), "file": os.path.relpath(cf, ROOT) if cf.startswith(ROOT)
                                   else cf, "n_compared": c.get("n_compared"), "n_equal": c.get("n_equal")}
                                  if c else None)
    out["n_developments"] = {g: {m: out["grids"][g]["modes"][m]["n_developments"] for m in MODES}
                             for g in out["grids"]}
    out["n_developments_total"] = int(sum(v for gg in out["n_developments"].values() for v in gg.values()))
    out["all_checks_ok"] = bool(all_ok)
    out["guards_at_summary"] = guards_after()
    p = P74.write_new(os.path.join(_CTX["out_root"], f"exp76_pruning_check_{set_name}.json"),
                      json.dumps(P74._san(out), allow_nan=False, indent=1).encode())
    log(f"summary written to {p}; all checks ok: {all_ok}; developments {out['n_developments']}")
    return out


# ----------------------------------------------------------------------------------------------------------------- #
# code test (plan section 10, 'Code test first'); scratch only; no value is used
# ----------------------------------------------------------------------------------------------------------------- #
def smoke(out_dir, n_workers):
    """(i) coded through the wrapper equals the unpatched path; (ii) random prunes as many, not the same; (iii) none
    prunes nothing; (iv) same end state of the network's generator; (v) the comparison is not blind; plus the job,
    compare and summary machinery on stored-format files made by the later analyses' own job function."""
    t0 = time.time()
    res = {}
    fake = os.path.join(out_dir, "fake_stored")
    seed = P74.TEST_SEED
    # (i) the unpatched path of the later analyses, then the same through the wrapper
    for grid_name in ("G25", "U60"):
        lab, fam, sd = conditions(grid_name)[0]
        unpatch(PATCHED)
        try:
            r_old, a_old, _ = P74.develop_one(lab, fam, sd, False, seed, smoke=True)
        finally:
            patch()
        assert_patched()
        r_new, a_new, _ = develop_mode(lab, fam, sd, seed, "coded", smoke=True)
        ok, diff = P74.same_fields(_strip(r_old), _strip(r_new), skip=("wall_s", "exp76"))
        arr = all(np.array_equal(a_old[k], a_new[k]) for k in ("W_ff", "devprobe_adult"))
        r_rnd, a_rnd, _ = develop_mode(lab, fam, sd, seed, "random", smoke=True)
        r_non, a_non, _ = develop_mode(lab, fam, sd, seed, "none", smoke=True)
        ok_b, diff_b = P74.same_fields(_strip(r_new), _strip(r_rnd), skip=("wall_s", "exp76"))
        res[f"i_coded_equals_unpatched_{grid_name}"] = bool(ok and arr and r_new["exp76"]["checks_ok"])
        res[f"ii_random_same_counts_other_synapses_{grid_name}"] = bool(
            r_rnd["x"]["ee_alive"] == r_new["x"]["ee_alive"] and r_rnd["exp76"]["checks_ok"] and
            not np.array_equal(a_rnd["ee_alive_packed"], a_new["ee_alive_packed"]))
        res[f"iii_none_prunes_nothing_{grid_name}"] = bool(r_non["exp76"]["checks_ok"] and
                                                           r_non["exp76"]["ee_alive_final"] == r_non["exp76"]["ee_initial"])
        res[f"iv_same_rng_end_{grid_name}"] = len({r["exp76"]["rng_end_sha256"] for r in (r_new, r_rnd, r_non)}) == 1
        res[f"v_comparison_not_blind_{grid_name}"] = bool(not ok_b and diff_b)
        res[f"calls_{grid_name}"] = [r["exp76"]["wrapper_calls"] for r in (r_new, r_rnd, r_non)]
        res[f"no_output_cells_{grid_name}"] = [r["exp76"]["n_E_no_ee_output"] for r in (r_new, r_rnd, r_non)]
    # stored-format files made by the later analyses' own job function, unpatched (exp74 and declared formats)
    unpatch(PATCHED)
    try:
        P74.prepare_context(fake, smoke=True, result_mode=False)
        tasks = [(spec, s, "SMOKE", 1) for spec in ("core", "unif") for s in SMOKE_SEEDS]
        out74, _ = P74.pool_map_ordered(P74.run_spec_seed, tasks, n_workers)
    finally:
        patch()
    assert_patched()
    res["fake_stored_jobs_ok"] = all(r["status"] == "ok" for _, r in out74)
    # the declared format from the exp74-format core jobs
    os.makedirs(os.path.join(fake, "exp70_raw"), exist_ok=True)
    drecs = []
    for s in SMOKE_SEEDS:
        js = os.path.join(fake, "exp74_raw_SMOKE", "core", f"seed{s}.json")
        dd = json.load(open(js))
        z = np.load(os.path.join(os.path.dirname(js), dd["npz_file"]))
        drecs += [{k: dd["records"][a][k] for k in ("arm",) + DECL_FIELDS} for a in GRID_CONDS["G25"]]
        np.savez_compressed(os.path.join(fake, "exp70_raw", f"seed{s}.npz"),
                            **{f"{a}__{k}": np.asarray(z[f"{a}__{k}"], float if k == "devprobe_adult" else None)
                               for a in GRID_CONDS["G25"] for k in ("W_ff", "devprobe_adult")})
    with open(os.path.join(fake, "exp70_declared_tests.json"), "w") as fh:
        json.dump({"seeds": SMOKE_SEEDS, "records": drecs}, fh)
    # our jobs, all modes and grids, then the comparison and the summary
    _CTX["stored_root"] = fake
    _CTX["inputs0"] = input_hashes(fake)
    for g in SET_GRIDS["SMOKE"]:
        for m in MODES:
            run_piece("SMOKE", g, m, n_workers, None)
    for g in SET_GRIDS["SMOKE"]:
        c = compare("SMOKE", g, style="exp74", stored_root=fake)
        write_check("SMOKE", f"reproduction_{g}", c)
        res[f"compare_exp74_{g}_ok"] = c["ok"]
    c = compare("SMOKE", "G25", style="declared", stored_root=fake)
    res["compare_declared_G25_ok"] = c["ok"]
    # the comparison must fail on a record that differs (random-mode jobs put in the place of the coded ones)
    saved = job_dir
    globals()["job_dir"] = lambda set_name, grid_name, mode, root=None: saved(set_name, grid_name,
                                                                               "random" if mode == "coded" else mode,
                                                                               root)
    try:
        cb = compare("SMOKE", "G25", style="exp74", stored_root=fake)
        cd = compare("SMOKE", "G25", style="declared", stored_root=fake)
    finally:
        globals()["job_dir"] = saved
    res["compare_detects_difference"] = bool(not cb["ok"] and not cd["ok"])
    # the restart: a second run of a piece reuses every job
    again = run_piece_reuse_count("SMOKE", "G25", "none", n_workers)
    res["restart_reuses_all"] = again == len(SMOKE_SEEDS)
    s = summarize("SMOKE")
    res["summary_all_checks_ok"] = s["all_checks_ok"]
    ok = all(v for k, v in res.items() if not k.startswith(("calls_", "no_output_cells_")))
    print(json.dumps(res, indent=1))
    print(f"code test: {'PASS' if ok else 'FAIL'} in {time.time() - t0:.0f} s (no value is used)")
    with open(os.path.join(out_dir, f"exp76_smoke_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"), "w") as fh:
        json.dump(P74._san({"utc": utc(), "ok": ok, "tests": res, "scripts": P74.script_stamps()}), fh, indent=1)
    return ok


def run_piece_reuse_count(set_name, grid_name, mode, n_workers) -> int:
    smoke_flag = _CTX["smoke"]
    _CTX["smoke"] = True
    tasks = [(set_name, grid_name, mode, s, 1) for s in seeds_of(set_name)]
    res, _ = P74.pool_map_ordered(run_job, tasks, n_workers)
    _CTX["smoke"] = smoke_flag
    return sum(1 for _, r in res if r["status"] == "reused")


# ----------------------------------------------------------------------------------------------------------------- #
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    gx = ap.add_mutually_exclusive_group(required=True)
    gx.add_argument("--smoke", action="store_true")
    gx.add_argument("--run", action="store_true")
    gx.add_argument("--compare", action="store_true")
    gx.add_argument("--summarize", action="store_true")
    ap.add_argument("--set", choices=["F20", "D40"])
    ap.add_argument("--grid", choices=["G25", "U60"])
    ap.add_argument("--mode", choices=list(MODES))
    ap.add_argument("--out", metavar="DIR", help="output folder of --smoke (outside the project)")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--max-wall", type=float, default=420.0, help="stop submitting jobs after this many seconds")
    a = ap.parse_args()
    nw = max(1, min(int(a.workers), MAX_WORKERS))
    if not sys.dont_write_bytecode:
        sys.exit("REFUSED: run with python3 -B (PYTHONDONTWRITEBYTECODE)")
    if a.smoke:
        if not a.out or os.path.abspath(a.out).startswith(ROOT + os.sep):
            ap.error("--smoke needs --out DIR outside the project (scratch)")
        os.makedirs(a.out, exist_ok=True)
        _CTX["stored_root"] = RESULTS
        prepare(os.path.abspath(a.out), smoke=True, n_workers=nw)
        sys.exit(0 if smoke(os.path.abspath(a.out), nw) else 1)
    if not a.set:
        ap.error("--run, --compare and --summarize need --set")
    _CTX["stored_root"] = RESULTS
    prepare(RESULTS, smoke=False, n_workers=nw)
    if a.run:
        if not (a.grid and a.mode):
            ap.error("--run needs --grid and --mode")
        run_piece(a.set, a.grid, a.mode, nw, a.max_wall)
    elif a.compare:
        if not a.grid:
            ap.error("--compare needs --grid")
        c = compare(a.set, a.grid)
        p = write_check(a.set, f"reproduction_{a.grid}", c)
        log(f"reproduction check {a.set} {a.grid}: {'PASSED' if c['ok'] else 'FAILED'}; records equal "
            f"{c['n_records_equal']}/{c['n_records']}, arrays equal {c['n_arrays_equal']}/{c['n_arrays']}, missing "
            f"{c['missing']}; written to {os.path.relpath(p, ROOT)}")
        sys.exit(0 if c["ok"] else 2)
    else:
        summarize(a.set)
