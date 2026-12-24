"""Experiment 70f -- the Bono and Clopath (2019) part of Test 3 in DECLARATION_exp70.md (hypothesis H6): is the frozen
network's identity gap (exp57: 1 - identity, about 0.018) larger than the gap between two typical developments of the
same network?

exp57 set the typical network's identity to 1.0 by definition and measured the frozen (monocularly deprived) network
against it. Here each seed's typical network is developed again twice from the same build_state(seed) (same wiring
and initial weights) with new stimulus generators, through exactly exp57's typical protocol (N_DEV steps with the
published inhibitory homeostat on, then N_ADULT steps with it off), and read out with exp57's deterministic joint
probe and its own identity and scalar functions. Per seed the re-development ceiling is the mean identity of the two
re-developments to the original typical map. Every decision quantity is computed by analysis/exp70_reading.py.

Seeds: exp57's seeds 1-10, whose typical and frozen networks use exp57's stimulus generators RandomState(7919 s + tag)
and must reproduce its archived values, and the first ten declared seeds, whose generators come from stim_rng below
(7919 s overflows the 32-bit seed of RandomState for beacon-sized seeds). Re-developments always use stim_rng with
tags 100 + k (development) and 200 + k (adult), so they never share a stream with exp57.

Modes
  --checks             seeds 1-10, typical and frozen networks only: frz_identity, typ_scalar and frz_scalar must equal
                       results/exp57_foreign_bonoclopath.json bit for bit. No ceiling is computed. PASS/FAIL only.
  --run --beacon HEX   seeds 1-10 and the first ten declared seeds; refuses unless FREEZE_MANIFEST_exp70.json verifies.
  --smoke-out DIR      code test: two seeds from the fixed test value with 200 steps per phase, output to DIR only.
Output of --run: results/exp70f_foreign_ceilings.json.
"""
from __future__ import annotations

import argparse, hashlib, json, multiprocessing as mp, os, sys, time, traceback

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE, os.path.dirname(os.path.abspath(__file__)), os.path.join(HERE, "experiments")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

import exp57_foreign_bonoclopath as E57                    # exp57's own read-outs: map_identity, map_scalar, N_DEV
from foreign import bc2019 as B
from exp70_declared_tests import DECLARED, SMOKE_BEACON, seeds_from_beacon, verify_manifest

EXP57_JSON = os.path.join(HERE, "results", "exp57_foreign_bonoclopath.json")
OUT_JSON = os.path.join(HERE, "results", "exp70f_foreign_ceilings.json")
N_DECLARED_SEEDS = 10                   # the first ten declared seeds join exp57's seeds 1-10
N_REDEVELOP = 2


def stim_rng(seed: int, tag: int) -> np.random.RandomState:
    """exp57's stimulus generator for its seeds 1-10 and tags 1-2; otherwise a 32-bit hash of (seed, tag)."""
    if seed in E57.SEEDS and tag in (1, 2):
        return np.random.RandomState(seed * 7919 + tag)
    return np.random.RandomState(int(hashlib.sha256(f"exp70f:{seed}:{tag}".encode()).hexdigest()[:8], 16))


def one_seed(seed: int, n_dev: int, n_adult: int, ceilings: bool) -> dict:
    P = B.BCParams()
    st0 = B.build_state(seed, P)
    stT, _ = B.simulate(st0, P, n_dev, ei_homeostat="on", rng=stim_rng(seed, 1))
    stT, infoT = B.simulate(stT, P, n_adult, ei_homeostat="off", rng=stim_rng(seed, 2))
    R_typ, _ = B.probe_joint(stT, P)
    stF, _ = B.simulate(st0, P, n_dev, ei_homeostat="on", CL_mod=0.0, rng=stim_rng(seed, 1))
    R_frz, _ = B.probe_joint(stF, P)
    rec = {"seed": seed, "frz_identity": E57.map_identity(R_frz, R_typ), "typ_scalar": E57.map_scalar(R_typ),
           "frz_scalar": E57.map_scalar(R_frz), "broke_typical": bool(infoT["broke"])}
    if ceilings:
        R_rd = []
        for k in range(1, N_REDEVELOP + 1):
            st, _ = B.simulate(st0, P, n_dev, ei_homeostat="on", rng=stim_rng(seed, 100 + k))
            st, info = B.simulate(st, P, n_adult, ei_homeostat="off", rng=stim_rng(seed, 200 + k))
            R, _ = B.probe_joint(st, P)
            R_rd.append(R)
            rec[f"rd{k}_identity_to_typ"] = E57.map_identity(R, R_typ)
            rec[f"rd{k}_scalar"] = E57.map_scalar(R)
            rec[f"rd{k}_broke"] = bool(info["broke"])
        rec["rd1_identity_to_rd2"] = E57.map_identity(R_rd[0], R_rd[1])
    return rec


def job(args):
    seed, n_dev, n_adult, ceilings = args
    t0 = time.time()
    try:
        rec = one_seed(seed, n_dev, n_adult, ceilings)
    except Exception:
        rec = {"seed": seed, "failed": traceback.format_exc()}
    rec["wall_s"] = time.time() - t0
    return rec


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--checks", action="store_true"); g.add_argument("--run", action="store_true")
    g.add_argument("--smoke-out", metavar="DIR")
    ap.add_argument("--beacon", metavar="HEX", help="the public beacon output value (declared run only)")
    a = ap.parse_args()
    if a.checks:
        arch = {s["seed"]: s["reference"] for s in json.load(open(EXP57_JSON))["per_seed"]}
        with mp.get_context("fork").Pool(10) as pool:
            res = pool.map(job, [(s, E57.N_DEV, E57.N_ADULT, False) for s in E57.SEEDS], chunksize=1)
        ok = True
        for r in res:
            same = "failed" not in r and all(r[k] == arch[r["seed"]][k] for k in ("frz_identity", "typ_scalar", "frz_scalar"))
            ok &= same
            if not same:
                print(f"FAIL seed {r['seed']}: not bit-identical to exp57" + (" (run failed)" if "failed" in r else ""))
        print(f"seeds 1-10, Bono-Clopath typical and frozen read-outs bit-identical to exp57: {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)
    if a.smoke_out:
        man_hash, head, beacon, out_json = "code-test", "code-test", SMOKE_BEACON, os.path.join(a.smoke_out, "exp70f_foreign_ceilings.json")
        seeds, n_dev, n_adult = seeds_from_beacon(SMOKE_BEACON, 2), 200, 200
    else:
        man_hash, head = verify_manifest()
        if not a.beacon:
            sys.exit("REFUSED: the declared run needs --beacon (the public beacon output value)")
        beacon, out_json = a.beacon, OUT_JSON
        seeds = list(E57.SEEDS) + seeds_from_beacon(a.beacon, DECLARED["n_seeds"])[:N_DECLARED_SEEDS]
        n_dev, n_adult = E57.N_DEV, E57.N_ADULT
    t0 = time.time()
    with mp.get_context("fork").Pool(10) as pool:
        res = pool.map(job, [(s, n_dev, n_adult, True) for s in seeds], chunksize=1)
    failed = [r["seed"] for r in res if "failed" in r]
    json.dump({"experiment": "exp70f_foreign_ceilings", "model": "Bono and Clopath 2019 (ModelDB 249706)",
               "n_dev": n_dev, "n_adult": n_adult, "n_redevelop": N_REDEVELOP, "seeds": seeds, "beacon_value": beacon,
               "freeze_manifest_sha256": man_hash, "git_head": head, "n_failed": len(failed), "failed": failed,
               "wall_s": time.time() - t0, "records": res}, open(out_json, "w"), indent=1, allow_nan=False)
    print(f"[exp70f] {len(res)} seeds ({len(failed)} failed) in {time.time() - t0:.0f} s; wrote {out_json}")


if __name__ == "__main__":
    main()
