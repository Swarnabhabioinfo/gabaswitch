"""Experiment 70d -- Test 3(d) of DECLARATION_exp70.md: the exp50 controllers re-scored on probes they never saw.

exp50 scored every repaired network on the probes its own epochs drew, and scored the oracle (A5) against the very
response average it was given as a target. Here the published typical reference, the frozen delayed state and arms A1
(published homeostat), A3 (structure controller, matched actuation) and A5 (oracle target), pruning off, are re-run
exactly as exp50 runs them (same functions, same random stream). Every network is then read out on a deep copy with
its own random stream: three standard probes (16 stimuli x 9 repeats) and 960 single 50-ms trials for decoding.
For the controllers' identity ceiling, the reference is also developed again twice from the same wiring with new
developmental noise (default_rng([seed, 3000 + k]) right after construction) and given the same matched epochs.

Modes
  --checks  seeds 1-10: the end-of-repair selectivity of A1, A3 and A5 must equal results/exp50_observability.json
            bit for bit; no held-out read-out is computed. Prints PASS/FAIL only.
  --run --beacon HEX
            the 40 declared seeds (exp70_declared_tests.seeds_from_beacon) with the held-out read-outs; refuses unless
            FREEZE_MANIFEST_exp70.json verifies.
  --smoke-out DIR
            code test: three seeds from the fixed test value, a three-age grid and 4 repair epochs, output to DIR only.
Outputs of --run: results/exp70d_controller_rescoring.json and results/exp70_raw/ctl_seed<N>.npz.
"""
from __future__ import annotations

import argparse, json, multiprocessing as mp, os, sys, time, traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from _common import GRID, N_BOUTS, grounding
from gabaswitch import make_phenotype
from gabaswitch.network import NetworkConfig
import exp50_observability as E50
from exp70_declared_tests import (DECLARED, RAW_DIR, SMOKE_BEACON, content_sha256, seeds_from_beacon, single_trials,
                                  standard_probe, verify_manifest)

ARMS = ["A1_rate_radial", "A3_structure_matched", "A5_oracle_target"]
N_HELDOUT_PROBES = 3
REF_REDEVELOP_TAG = 3000                # reference re-development k: default_rng([seed, 3000 + k]) after construction
N_REF_REDEVELOP = 2
RES_JSON = os.path.join(ROOT, "results", "exp70d_controller_rescoring.json")


def heldout(net, seed, name, readouts, single=True):
    if not readouts:
        return {}
    out = {f"probe{k}": standard_probe(net, None, seed, name, k) for k in range(1, N_HELDOUT_PROBES + 1)}
    if single:
        out["st50_resp"], out["st50_order"] = single_trials(net, None, seed, name, DECLARED["decode_trials_per_stim"],
                                                            50.0, 1)
    return out


def reference(seed, g, cfg, rd_tag=0):
    """exp50's typical reference: typical development, then the matched A1 epochs with zero targets."""
    net_t = make_phenotype("typical", seed=seed, grounding=g, config=cfg)
    if rd_tag:
        net_t.rng = np.random.default_rng([seed, rd_tag])
    net_t.develop(GRID, n_bouts=N_BOUTS, probe=True)
    Xhat = E50.unit_patterns(net_t.env)
    R0 = np.zeros((cfg.N_E, cfg.n_patterns))
    tail = [E50.repair_epoch(net_t, "A1_rate_radial", R0, Xhat, 0.0, np.zeros_like(R0), prune=False)
            for _ in range(E50.N_REPAIR_EPOCHS)]
    return net_t, tail, Xhat


def _run_seed(seed, readouts):
    t0 = time.time()
    g = grounding(); cfg = NetworkConfig()
    net_t, tail, Xhat = reference(seed, g, cfg)
    feat = net_t.env.pattern_centers
    resp_typ = np.mean([e["resp"] for e in tail[-E50.N_ADULT:]], axis=0)
    tot = resp_typ.sum(1, keepdims=True)
    Q_target = resp_typ / np.where(tot > 1e-9, tot, 1.0)
    sel_target = float(np.mean(E50.raw_selectivity(resp_typ, feat)))
    raw = {f"typ_matched__{k}": v for k, v in heldout(net_t, seed, "ctl_typ_matched", readouts).items()}
    raw["typ_matched__target_resp"] = resp_typ

    net_a = make_phenotype("asd_kcc2_delay", seed=seed, grounding=g, config=cfg)
    net_a.develop(GRID, n_bouts=N_BOUTS, probe=True)
    snap = E50.snapshot(net_a)
    raw.update({f"frozen__{k}": v for k, v in heldout(net_a, seed, "ctl_frozen", readouts).items()})
    rec = {"seed": seed, "arms": {}}
    for arm in ARMS:
        E50.restore(net_a, snap)
        R_trace = np.zeros((cfg.N_E, cfg.n_patterns))
        traj = [E50.repair_epoch(net_a, arm, R_trace, Xhat, sel_target, Q_target, False)
                for _ in range(E50.N_REPAIR_EPOCHS)]
        rec["arms"][arm] = {"sel_end_exp50_protocol": float(np.mean([e["selectivity"] for e in traj[-E50.N_ADULT:]])),
                            "rateE": float(np.mean([e["rateE"] for e in traj[-E50.N_ADULT:]]))}
        raw.update({f"{arm}__{k}": v for k, v in heldout(net_a, seed, f"ctl_{arm}", readouts).items()})
    if readouts:                        # the reference's re-development ceiling (new networks; nothing above is touched)
        for k in range(1, N_REF_REDEVELOP + 1):
            net_r, _, _ = reference(seed, g, cfg, rd_tag=REF_REDEVELOP_TAG + k)
            raw.update({f"typ_matched_rd{k}__{key}": v
                        for key, v in heldout(net_r, seed, f"ctl_typ_matched_rd{k}", True, single=False).items()})
    rec["wall_s"] = time.time() - t0
    return rec, raw


def run_seed(args):
    seed, readouts = args[:2]
    if len(args) > 2:                   # code test only: short grid and few repair epochs
        global GRID
        GRID = args[2]; E50.N_REPAIR_EPOCHS = 4
    try:
        return _run_seed(seed, readouts)
    except Exception:                   # recorded and reported, never silently dropped
        return {"seed": seed, "failed": traceback.format_exc()}, {}


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--checks", action="store_true"); g.add_argument("--run", action="store_true")
    g.add_argument("--smoke-out", metavar="DIR")
    ap.add_argument("--beacon", metavar="HEX", help="the public beacon output value (declared run only)")
    a = ap.parse_args()
    assert not any(k.startswith("GABASWITCH_") for k in os.environ)
    assert not os.environ.get("EXP50_REUSE_PER_SEED") and not os.environ.get("EXP53_REUSE_PER_SEED")
    if a.checks:
        arch = {s["seed"]: s for s in json.load(open(os.path.join(ROOT, "results", "exp50_observability.json")))["per_seed"]}
        with mp.get_context("fork").Pool(10) as pool:
            res = pool.map(run_seed, [(s, False) for s in DECLARED["reproduction_seeds"]], chunksize=1)
        ok = True
        for rec, _ in res:
            for arm in ARMS:
                same = ("failed" not in rec and
                        rec["arms"][arm]["sel_end_exp50_protocol"] == arch[rec["seed"]]["arms"]["prune_off"][arm]["sel"])
                ok &= same
                if not same:
                    print(f"FAIL seed {rec['seed']} {arm}: not bit-identical to exp50")
        print(f"seeds 1-10, A1/A3/A5 end-of-repair selectivity bit-identical to exp50: {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)
    raw_dir, res_json = RAW_DIR, RES_JSON
    if a.smoke_out:
        man_hash, head, beacon = "code-test", "code-test", SMOKE_BEACON
        raw_dir, res_json = os.path.join(a.smoke_out, "exp70_raw"), os.path.join(a.smoke_out, "exp70d_controller_rescoring.json")
        seeds = seeds_from_beacon(SMOKE_BEACON, 3)
        jobs = [(s, True, np.array([GRID[0], GRID[6], GRID[-1]])) for s in seeds]
    else:
        man_hash, head = verify_manifest()
        if not a.beacon:
            sys.exit("REFUSED: the declared run needs --beacon (the public beacon output value)")
        beacon, seeds = a.beacon, seeds_from_beacon(a.beacon, DECLARED["n_seeds"])
        jobs = [(s, True) for s in seeds]
    os.makedirs(raw_dir, exist_ok=True)
    t0 = time.time()
    with mp.get_context("fork").Pool(10) as pool:
        res = pool.map(run_seed, jobs, chunksize=1)
    content = {}
    for rec, raw in res:
        np.savez_compressed(os.path.join(raw_dir, f"ctl_seed{rec['seed']}.npz"), **raw)
        content[str(rec["seed"])] = content_sha256(raw)
    failed = [r["seed"] for r, _ in res if "failed" in r]
    json.dump({"experiment": "exp70d_controller_rescoring", "arms": ARMS, "n_heldout_probes": N_HELDOUT_PROBES,
               "ref_redevelop_tag": REF_REDEVELOP_TAG, "n_ref_redevelop": N_REF_REDEVELOP, "seeds": seeds,
               "beacon_value": beacon, "freeze_manifest_sha256": man_hash, "git_head": head,
               "raw_content_sha256": content, "n_failed": len(failed), "failed": failed,
               "wall_s": time.time() - t0, "records": [r for r, _ in res]}, open(res_json, "w"), indent=1, allow_nan=False)
    print(f"[exp70d] {len(res)} seeds ({len(failed)} failed) in {time.time() - t0:.0f} s; wrote {res_json}")


if __name__ == "__main__":
    main()
