"""Proof that switching on additions A1 and A2 leaves every core arm of experiment 70 unchanged (declaration section 8).

Runs the 28 approved arms twice on two code-test seeds (the core harness's fixed test value, never a declared seed) on a
three-age grid: once with additions_enabled = [] and once with ["A1", "A2"] (36 arms). For each core arm it hashes the
whole record (apart from wall time) and every raw array, and requires the hashes to be identical in both runs. Prints
PASS/FAIL and counts only; nothing is saved.
"""
import hashlib, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import exp70_declared_tests as H


def arm_hash(rec, raw) -> str:
    h = hashlib.sha256(json.dumps({k: v for k, v in rec.items() if k != "wall_s"}, sort_keys=True).encode())
    h.update(H.content_sha256(raw).encode())
    return h.hexdigest()


def run(enabled, seeds, grid):
    H.DECLARED["additions_enabled"] = list(enabled)
    arms = H.arms_per_seed()
    res = H.run_jobs([(a, s, grid, True) for s in seeds for a in arms])
    return arms, {(r["arm"], r["seed"]): (arm_hash(r, raw) if "failed" not in r else "failed") for r, raw in res}


def main():
    declared = list(H.DECLARED["additions_enabled"])
    seeds = H.seeds_from_beacon(H.SMOKE_BEACON, 2)
    grid = np.array([H.GRID[0], H.GRID[6], H.GRID[-1]])
    core, A = run([], seeds, grid)
    allarms, B = run(declared, seeds, grid)
    H.DECLARED["additions_enabled"] = declared
    same = [A[(a, s)] == B[(a, s)] and A[(a, s)] != "failed" for a in core for s in seeds]
    ok = len(core) == 28 and set(core) <= set(allarms) and all(same)
    print(f"core arms: {len(core)}; arms with additions {declared}: {len(allarms)}; core arm x seed hashes identical: "
          f"{sum(same)} of {len(same)}; {'PASS' if ok else 'FAIL'}. No values printed.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
