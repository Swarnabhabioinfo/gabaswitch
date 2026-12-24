"""Experiment 70, clamp feasibility pilot (before the freeze): does the prenatal clamp hold firing rates?

Why. S1, the strongest outcome, needs a valid clamp (DECLARATION_exp70.md sections 5 and 7), and the panel put the
chance that the clamp fails its check at 20-35%. This pilot sets the one design constant that decides it, the number of
gain-0 settling bouts per prenatal age, before the freeze, without computing any outcome.

What it runs. Five pilot seeds from a fixed test value (never a declared seed; the declared seed rule applied to
SHA-256 of "exp70 clamp feasibility, not a beacon value"). The four clamped arms with delayed chloride (clock45_cl,
lag45_cl, mix45_cl, dose45_cl), developed through the seven prenatal grid ages only (< 46 pcw), with developmental
probes off and the weight-space read-out stubbed out. Nothing about the map is computed: no sharpness, no selectivity,
no identity, no decoding. Kept per seed and age: the excitatory and inhibitory plastic-bout rates and the fraction of
thresholds at a clip bound.

Ladder. 10, 20, then 40 settling bouts. An arm passes if at most 1 of its 35 seed-ages has either rate outside 25% of
its target (8 and 15 Hz) and no seed-age has more than 5% of thresholds at a bound; this is stricter than the declared
check (90% of seed-ages, 10% clip) to leave headroom for 40 seeds. The first rung at which all four arms pass becomes
DECLARED["clamp_settle_bouts"]. If none passes, K* is the rung with the highest smallest within-band share across the
four arms, among rungs whose bound fractions are all at most 0.10 (ties go to fewer bouts), or 10 if none qualifies; the
declaration then states, before registration, that S1 is probably out of reach (section 8, N2).

Output: results/exp70_clamp_pilot.json (counts, pass flags, the chosen rung and the per-seed-age rates). It is
reported in section 12 of the declaration with its hash.
"""
import hashlib, json, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]   # tools/ and experiments/ are both one level down
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import multiprocessing as mp
import numpy as np
import exp70_declared_tests as H

PILOT_VALUE = hashlib.sha256(b"exp70 clamp feasibility, not a beacon value").hexdigest()
N_PILOT_SEEDS = 5
LADDER = [10, 20, 40]
ARMS = list(H.DECLARED["clamp_check_arms"])
MAX_OUTSIDE = 1            # seed-ages outside 25% (of 35 per arm)
MAX_CLIP = 0.05
TOL = 0.25
OUT = os.path.join(ROOT, "results", "exp70_clamp_pilot.json")


def one(args):
    name, seed, K = args
    H.w_selectivity = lambda *a, **k: float("nan")          # no structure read-out in this pilot process
    pre = np.array([a for a in H.GRID if a < H.DECLARED["clamp_below_pcw"]])
    net, f = H.build(name, seed)
    net.clamp_K = K                                         # the rung under test (build sets the declared value)
    h = net.develop(pre, n_bouts=H.DECLARED["n_bouts"], probe=False, dev_fn=f)
    return {"arm": name, "seed": seed, "K": K, "pcw": [float(x) for x in pre],
            "rateE": [float(x) for x in h["rateE"]], "rateI": [float(x) for x in h["rateI"]],
            "theta_at_clip": [float(x) for x in net.extra["theta_at_clip"]]}


def judge(recs):
    tE, tI = H.DECLARED["clamp_targets_hz"]
    out = {}
    for arm in ARMS:
        rs = [r for r in recs if r["arm"] == arm]
        outside = sum(int(not (abs(e - tE) <= TOL * tE and abs(i - tI) <= TOL * tI))
                      for r in rs for e, i in zip(r["rateE"], r["rateI"]))
        clip = max(max(r["theta_at_clip"]) for r in rs)
        n = sum(len(r["rateE"]) for r in rs)
        out[arm] = {"seed_ages": n, "outside_25pct": outside, "min_share_within": 1.0 - outside / n,
                    "max_clip_fraction": clip, "pass": bool(outside <= MAX_OUTSIDE and clip <= MAX_CLIP)}
    return out


def main():
    assert all(H.arm_spec(a)[2] for a in ARMS), "pilot arms must be clamped arms"
    seeds = H.seeds_from_beacon(PILOT_VALUE, N_PILOT_SEEDS)
    t0, rungs, chosen, allrecs = time.time(), {}, None, []
    for K in LADDER:
        with mp.get_context("fork").Pool(10) as pool:
            recs = pool.map(one, [(a, s, K) for s in seeds for a in ARMS], chunksize=1)
        allrecs += recs
        rungs[str(K)] = judge(recs)
        ok = all(v["pass"] for v in rungs[str(K)].values())
        print(f"[pilot] settling bouts {K}: " + "; ".join(f"{a} outside {v['outside_25pct']}/{v['seed_ages']}, "
              f"max clip {v['max_clip_fraction']:.3f}" for a, v in rungs[str(K)].items()) + f" -> {'PASS' if ok else 'fail'}")
        if ok:
            chosen = K
            break
    fallback = None
    if chosen is None:                  # declared fallback: best smallest within-band share among rungs with clip <= 0.10
        ok_rungs = [int(k) for k, v in rungs.items() if all(a["max_clip_fraction"] <= 0.10 for a in v.values())]
        if ok_rungs:
            fallback = max(sorted(ok_rungs), key=lambda k: min(a["min_share_within"] for a in rungs[str(k)].values()))
    res = {"experiment": "exp70p_clamp_pilot", "pilot_value": PILOT_VALUE, "seeds": seeds, "arms": ARMS,
           "ladder": LADDER, "rule": {"max_outside_25pct_of_35": MAX_OUTSIDE, "max_clip_fraction": MAX_CLIP},
           "rungs": rungs, "chosen_settle_bouts": chosen if chosen is not None else (fallback or 10),
           "s1_probably_out_of_reach": chosen is None, "records": allrecs, "wall_s": time.time() - t0,
           "note": "manipulation check only: no map, selectivity, identity or decoding quantity was computed"}
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"[pilot] seeds {seeds}; chosen settling bouts: {res['chosen_settle_bouts']}"
          f"{' (none passed; S1 probably out of reach)' if chosen is None else ''}; wrote {OUT}")


if __name__ == "__main__":
    main()
