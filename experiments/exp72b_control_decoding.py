#!/usr/bin/env python3
"""Experiment 72b -- Control 5b: Removing the N_in < N_E input-channel bottleneck.

In exp70 and exp71 Control 5, every condition still
had N_in < N_E (std: 32 < 400; Nin64: 64 < 400; smallE: 32 < 100), so cortical E cells
oversampled a shared low-dimensional Poisson afferent pool whose Data Processing Inequality
ceiling masked/compressed decoding deficits (and induced shared information-limiting noise
correlations across E cells).

This script evaluates 20 confirmatory seeds across three N_in >= N_E configurations
(scaling ff_to_gI_frac = 6.4 / N_in and epsilon = 48.0 / N_E so inhibitory drive and
recurrent degree remain invariant to baseline):
  (a1) Nin128_NE100_p025  : N_in=128 > N_E=100, N_I=25, p_ff=0.25 (32 inputs/cell),
                            epsilon=0.48, ff_to_gI_frac=0.05.
  (a2) Nin128_NE100_p0125 : N_in=128 > N_E=100, N_I=25, p_ff=0.125 (16 inputs/cell,
                            exact baseline single-cell degree & E/I match),
                            epsilon=0.48, ff_to_gI_frac=0.05.
  (b)  Nin400_NE400       : N_in=400 == N_E=400, N_I=100, p_ff=0.04 (16 inputs/cell,
                            ~4% afferent overlap across E cells; afferent input
                            ceiling = 1.000 at 55 Hz, 50 ms), epsilon=0.12,
                            ff_to_gI_frac=0.016.

Outputs:
  results/exp72b_control_decoding.json

Usage:
  python3 experiments/exp72b_control_decoding.py --checks
  python3 experiments/exp72b_control_decoding.py --smoke --workers 4
  python3 experiments/exp72b_control_decoding.py --cond all --workers 16
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "analysis")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import scipy
from scipy import stats

from _common import GRID, N_BOUTS, grounding
from gabaswitch.network import NetworkConfig
from gabaswitch.stimuli import SensoryEnvironment
import exp70_reading as R70
import exp71_revision_controls as E71

OUT_JSON = os.path.join(ROOT, "results", "exp72b_control_decoding.json")
CHANCE_16 = 1.0 / 16.0
CHANCE_2 = 0.5
K3_DELTA_MIN = 0.10
ARMS = ("typ", "clock45", "lag45", "dose45")

# Configurations removing N_in < N_E while holding N_in * ff_to_gI_frac = 6.4
# and N_E * epsilon = 48.0 invariant.
CONDITIONS = {
    "Nin128_NE100_p025": {
        "description": "N_in=128 > N_E=100 (p_ff=0.25, 32 inputs/cell)",
        "cfg": dict(N_E=100, N_I=25, N_in=128, p_ff=0.25, epsilon=0.48, ff_to_gI_frac=0.05),
        "fisher_cells": (25, 50),
        "subsample_cells": (16, 32, 64, 100),
        "run_200ms_20hz": False,
        "run_110hz": True,
    },
    "Nin128_NE100_p0125": {
        "description": "N_in=128 > N_E=100 (p_ff=0.125, 16 inputs/cell = baseline degree & E/I)",
        "cfg": dict(N_E=100, N_I=25, N_in=128, p_ff=0.125, epsilon=0.48, ff_to_gI_frac=0.05),
        "fisher_cells": (25, 50),
        "subsample_cells": (16, 32, 64, 100),
        "run_200ms_20hz": False,
        "run_110hz": True,
    },
    "Nin400_NE400": {
        "description": "N_in=400 == N_E=400 (p_ff=0.04, 16 inputs/cell, ~4% pairwise overlap)",
        "cfg": dict(N_E=400, N_I=100, N_in=400, p_ff=0.04, epsilon=0.12, ff_to_gI_frac=0.016),
        "fisher_cells": (25, 50, 100),
        "subsample_cells": (16, 32, 64, 128, 400),
        "run_200ms_20hz": True,
        "run_110hz": False,
    },
}


def analytic_poisson_fisher(env: SensoryEnvironment, frame_ms: float, peak_rate_hz: float) -> float:
    """Exact theoretical Poisson Fisher information (deg^-2) summed over all N_in channels."""
    dur_s = frame_ms / 1000.0
    sig2 = env.tuning_width ** 2
    vals = []
    for c in env.pattern_centers:
        d = (env.input_features - c + 0.5 * env.period) % env.period - 0.5 * env.period
        g = np.exp(-0.5 * (d ** 2) / sig2)
        f = env.base_rate + peak_rate_hz * g
        df = peak_rate_hz * g * (d / sig2)
        vals.append(float(np.sum((df ** 2) / np.maximum(f, 1e-12)) * dur_s))
    return float(np.mean(vals))


def _build_arm_net(cond_name: str, arm: str, seed: int):
    spec = CONDITIONS[cond_name]
    cfg = NetworkConfig(**spec["cfg"])
    env = SensoryEnvironment(N_in=cfg.N_in, n_patterns=cfg.n_patterns)
    T = E71._make_sched(0.0)
    D = E71._make_sched(45.0)
    sched = T if arm == "typ" else D
    f = {
        "typ": None,
        "clock45": None,
        "lag45": E71._lag_fn_for_sched(T, D),
        "dose45": E71._dose_fn_for_sched(T, D),
    }[arm]
    net = E71.Exp71Network(config=cfg, schedule=sched, env=env, seed=seed)
    return net, f


def _seed_cond_job(args):
    cond_name, seed, grid, n_bouts, trials_50, trials_200 = args
    t0 = time.time()
    spec = CONDITIONS[cond_name]
    rng_sub = np.random.default_rng([seed, 7205, sum(ord(c) for c in cond_name)])
    n_e = spec["cfg"]["N_E"]
    dtheta = 180.0 / 16.0
    n_ad = 3 if len(grid) >= 3 else 1

    out = {"seed": int(seed), "condition": cond_name, "arms": {}, "ceilings": {}}
    try:
        for idx_arm, arm in enumerate(ARMS):
            net, f = _build_arm_net(cond_name, arm, seed)
            h = net.develop(grid, n_bouts=n_bouts, probe=True, dev_fn=f)

            tag_base = f"72b_{cond_name}_{arm}"
            X55, y55 = E71._single_trials_custom(net, f, seed, tag_base, trials_50, 50.0, 55.0, 1)
            X25, y25 = E71._single_trials_custom(net, f, seed, tag_base, trials_50, 50.0, 25.0, 2)

            sub55 = {}
            for nc in spec["subsample_cells"]:
                if nc == n_e:
                    sub55[str(nc)] = E71._decode_cv(X55, y55, seed)
                else:
                    vals = [
                        E71._decode_cv(X55[:, rng_sub.choice(n_e, size=nc, replace=False)], y55, seed)
                        for _ in range(5)
                    ]
                    sub55[str(nc)] = float(np.mean(vals))

            fisher55 = {
                str(nc): (R70.fisher_bc(X55, y55, nc, seed, dtheta) if (2 * trials_50 - nc - 3) > 0 else None)
                for nc in spec["fisher_cells"]
            }

            arm_rec = {
                "adult_selectivity": float(np.mean(h["mean_selectivity"][-n_ad:])),
                "adult_rateE": float(np.mean(h["rateE"][-n_ad:])),
                "adult_ei_ratio": float(np.mean(h["ei_ratio"][-n_ad:])),
                "mean_ff_degree": float(net.state["ff_mask"].sum(1).mean()),
                "acc_50ms_55hz": sub55[str(n_e)],
                "subsample_50ms_55hz": sub55,
                "acc_50ms_25hz": E71._decode_cv(X25, y25, seed),
                "acc_2way_adjacent_55hz": E71._adjacent_two_way(X55, y55, seed),
                "dprime_50ms_55hz": R70.adjacent_dprime(X55, y55, seed),
                "dprime_50ms_25hz": R70.adjacent_dprime(X25, y25, seed),
                "fisher_50ms_55hz": fisher55,
            }

            if spec["run_110hz"]:
                X110, y110 = E71._single_trials_custom(net, f, seed, tag_base, trials_50, 50.0, 110.0, 3)
                arm_rec["acc_50ms_110hz"] = E71._decode_cv(X110, y110, seed)

            if spec["run_200ms_20hz"]:
                X200, y200 = E71._single_trials_custom(net, f, seed, tag_base, trials_200, 200.0, 20.0, 4)
                arm_rec["acc_200ms_20hz"] = E71._decode_cv(X200, y200, seed)

            out["arms"][arm] = arm_rec

            if idx_arm == 0:
                Xa55, ya55 = E71._afferent_trials_custom(net.env, net.cfg.dt, seed, trials_50, 50.0, 55.0, 901)
                Xa25, ya25 = E71._afferent_trials_custom(net.env, net.cfg.dt, seed, trials_50, 50.0, 25.0, 902)
                ceil = {
                    "input_acc_50ms_55hz": E71._decode_cv(Xa55, ya55, seed),
                    "input_acc_50ms_25hz": E71._decode_cv(Xa25, ya25, seed),
                    "input_dprime_50ms_55hz": R70.adjacent_dprime(Xa55, ya55, seed),
                    "input_dprime_50ms_25hz": R70.adjacent_dprime(Xa25, ya25, seed),
                    "analytic_poisson_fisher_50ms_55hz": analytic_poisson_fisher(net.env, 50.0, 55.0),
                    "analytic_poisson_fisher_50ms_25hz": analytic_poisson_fisher(net.env, 50.0, 25.0),
                }
                if spec["run_110hz"]:
                    Xa110, ya110 = E71._afferent_trials_custom(net.env, net.cfg.dt, seed, trials_50, 50.0, 110.0, 903)
                    ceil["input_acc_50ms_110hz"] = E71._decode_cv(Xa110, ya110, seed)
                if spec["run_200ms_20hz"]:
                    Xa200, ya200 = E71._afferent_trials_custom(net.env, net.cfg.dt, seed, trials_200, 200.0, 20.0, 904)
                    ceil["input_acc_200ms_20hz"] = E71._decode_cv(Xa200, ya200, seed)
                out["ceilings"] = ceil

        out["wall_s"] = time.time() - t0
        return out
    except Exception:
        return {"seed": int(seed), "condition": cond_name, "failed": traceback.format_exc(), "wall_s": time.time() - t0}


def _paired_and_tost(typ_arr: np.ndarray, arm_arr: np.ndarray, chance: float, bound: float = K3_DELTA_MIN) -> dict:
    """Paired t, exact Wilcoxon, and TOST on fractional loss (typ - arm) / (typ - chance)."""
    n = len(typ_arr)
    denom = typ_arr - chance
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(np.abs(denom) > 1e-12, (typ_arr - arm_arr) / denom, np.nan)
    raw_diff = typ_arr - arm_arr
    valid_frac = bool(np.all(np.isfinite(frac)))
    out = {
        "n": int(n),
        "raw_diff_mean": float(np.mean(raw_diff)),
        "raw_diff_sd": float(np.std(raw_diff, ddof=1)) if n > 1 else 0.0,
        "per_seed_frac_mean": float(np.mean(frac)) if valid_frac else None,
        "per_seed_frac_sd": float(np.std(frac, ddof=1)) if (n > 1 and valid_frac) else None,
    }
    if n >= 2 and valid_frac:
        t_zero, p_zero = stats.ttest_rel(typ_arr, arm_arr)
        try:
            w_stat, p_w = stats.wilcoxon(typ_arr, arm_arr)
        except ValueError:
            w_stat, p_w = float("nan"), float("nan")
        # One-sided TOST testing H0: frac >= +bound (and frac <= -bound for symmetry)
        _, p_upper = stats.ttest_1samp(frac, bound, alternative="less")
        _, p_lower = stats.ttest_1samp(frac, -bound, alternative="greater")
        out.update({
            "paired_t": float(t_zero) if np.isfinite(t_zero) else None,
            "paired_t_p": float(p_zero) if np.isfinite(p_zero) else None,
            "wilcoxon_W": float(w_stat) if np.isfinite(w_stat) else None,
            "wilcoxon_p": float(p_w) if np.isfinite(p_w) else None,
            "tost_bound": float(bound),
            "p_less_than_bound": float(p_upper) if np.isfinite(p_upper) else None,
            "p_tost_symmetric": float(max(p_upper, p_lower)) if (np.isfinite(p_upper) and np.isfinite(p_lower)) else None,
        })
    return out


def summarize_condition(cond_name: str, per_seed: list[dict]) -> dict:
    spec = CONDITIONS[cond_name]
    seeds = [r["seed"] for r in per_seed]
    summary = {
        "description": spec["description"],
        "cfg": spec["cfg"],
        "n_seeds": len(seeds),
        "seeds": seeds,
        "ceilings": {},
        "metrics": {},
        "subsample_50ms_55hz": {},
        "fisher_50ms_55hz": {},
    }
    for ck in per_seed[0]["ceilings"]:
        vals = np.array([r["ceilings"][ck] for r in per_seed], float)
        if ck.startswith("analytic_"):
            summary["ceilings"][ck] = {"point": float(vals.mean())}
        else:
            summary["ceilings"][ck] = E71.boot(E71.mean_, vals, key=f"72b_{cond_name}_ceil_{ck}")

    scalar_metrics = [
        ("adult_selectivity", 0.0),
        ("adult_rateE", 0.0),
        ("adult_ei_ratio", 0.0),
        ("acc_50ms_55hz", CHANCE_16),
        ("acc_50ms_25hz", CHANCE_16),
        ("acc_2way_adjacent_55hz", CHANCE_2),
        ("dprime_50ms_55hz", 0.0),
        ("dprime_50ms_25hz", 0.0),
    ]
    if spec["run_110hz"]:
        scalar_metrics.append(("acc_50ms_110hz", CHANCE_16))
    if spec["run_200ms_20hz"]:
        scalar_metrics.append(("acc_200ms_20hz", CHANCE_16))

    for m, chance in scalar_metrics:
        blk = {}
        t_arr = np.array([r["arms"]["typ"][m] for r in per_seed], float)
        for arm in ARMS:
            a_arr = np.array([r["arms"][arm][m] for r in per_seed], float)
            blk[arm] = E71.boot(E71.mean_, a_arr, key=f"72b_{cond_name}_{m}_{arm}")
            if arm != "typ" and m not in ("adult_rateE", "adult_ei_ratio"):
                blk[f"delta_{arm}"] = E71.boot(
                    E71.ratio_sums_, t_arr - a_arr, t_arr - chance, key=f"72b_{cond_name}_{m}_d_{arm}"
                )
                blk[f"raw_diff_{arm}"] = E71.boot(
                    E71.mean_, t_arr - a_arr, key=f"72b_{cond_name}_{m}_raw_{arm}"
                )
                blk[f"tests_{arm}"] = _paired_and_tost(t_arr, a_arr, chance)
        summary["metrics"][m] = blk

    # Subsample curve
    for nc in map(str, spec["subsample_cells"]):
        t_arr = np.array([r["arms"]["typ"]["subsample_50ms_55hz"][nc] for r in per_seed], float)
        sub_blk = {"typ": E71.boot(E71.mean_, t_arr, key=f"72b_{cond_name}_sub_{nc}_typ")}
        for arm in ("clock45", "lag45", "dose45"):
            a_arr = np.array([r["arms"][arm]["subsample_50ms_55hz"][nc] for r in per_seed], float)
            sub_blk[arm] = E71.boot(E71.mean_, a_arr, key=f"72b_{cond_name}_sub_{nc}_{arm}")
            sub_blk[f"delta_{arm}"] = E71.boot(
                E71.ratio_sums_, t_arr - a_arr, t_arr - CHANCE_16, key=f"72b_{cond_name}_sub_{nc}_d_{arm}"
            )
        summary["subsample_50ms_55hz"][nc] = sub_blk

    # Linear Fisher information
    for nc in map(str, spec["fisher_cells"]):
        t_vals = [r["arms"]["typ"]["fisher_50ms_55hz"][nc] for r in per_seed]
        if any(v is None for v in t_vals):
            continue
        t_arr = np.array(t_vals, float)
        f_blk = {"typ": E71.boot(E71.mean_, t_arr, key=f"72b_{cond_name}_fish_{nc}_typ")}
        for arm in ("clock45", "lag45", "dose45"):
            a_vals = [r["arms"][arm]["fisher_50ms_55hz"][nc] for r in per_seed]
            if any(v is None for v in a_vals):
                continue
            a_arr = np.array(a_vals, float)
            f_blk[arm] = E71.boot(E71.mean_, a_arr, key=f"72b_{cond_name}_fish_{nc}_{arm}")
            f_blk[f"delta_{arm}"] = E71.boot(
                E71.ratio_sums_, t_arr - a_arr, t_arr, key=f"72b_{cond_name}_fish_{nc}_d_{arm}"
            )
        summary["fisher_50ms_55hz"][nc] = f_blk

    # Exp70 testability window check for 50-ms 55-Hz
    typ_acc = summary["metrics"]["acc_50ms_55hz"]["typ"]["point"]
    ceil_acc = summary["ceilings"]["input_acc_50ms_55hz"]["point"]
    hi_win = min(R70.DEC_HIGH_CAP, ceil_acc - R70.DEC_HIGH_MARGIN)
    typ_dp = summary["metrics"]["dprime_50ms_55hz"]["typ"]["point"]
    ceil_dp = summary["ceilings"]["input_dprime_50ms_55hz"]["point"]
    summary["exp70_testability_check_55hz"] = {
        "typical_acc": typ_acc,
        "input_ceiling_acc": ceil_acc,
        "acc_window": [R70.DEC_LOW, hi_win],
        "in_acc_window": bool(R70.DEC_LOW <= typ_acc <= hi_win),
        "typical_dprime_over_input": float(typ_dp / max(ceil_dp, 1e-12)),
        "in_dprime_window": bool(R70.DPRIME_RANGE[0] <= (typ_dp / max(ceil_dp, 1e-12)) <= R70.DPRIME_RANGE[1]),
    }
    summary["per_seed"] = per_seed
    return summary


def run_checks() -> bool:
    print("[exp72b] Running parameter-scaling and input-ceiling checks...")
    ok = True
    for cname, spec in CONDITIONS.items():
        cfg = NetworkConfig(**spec["cfg"])
        ff_gi_tot = cfg.N_in * cfg.ff_to_gI_frac
        rec_e_deg = cfg.N_E * cfg.epsilon
        rec_i_deg = cfg.N_I * cfg.epsilon
        ff_deg = cfg.N_in * cfg.p_ff
        ratio = cfg.N_in / cfg.N_E
        env = SensoryEnvironment(N_in=cfg.N_in, n_patterns=cfg.n_patterns)
        i_f = analytic_poisson_fisher(env, 50.0, 55.0)
        cond_ok = (
            cfg.N_in >= cfg.N_E
            and abs(ff_gi_tot - 6.4) < 1e-9
            and abs(rec_e_deg - 48.0) < 1e-9
            and abs(rec_i_deg - 12.0) < 1e-9
        )
        ok &= cond_ok
        print(
            f"  {cname:20s}: N_in/N_E={cfg.N_in}/{cfg.N_E}={ratio:.2f} | ff_deg={ff_deg:.1f} | "
            f"recE={rec_e_deg:.1f} | ff->I={ff_gi_tot:.2f} | I_F(55Hz,50ms)={i_f:.4f} deg^-2 -> "
            f"{'PASS' if cond_ok else 'FAIL'}"
        )
    return bool(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", action="store_true", help="verify invariants and exit")
    ap.add_argument("--smoke", action="store_true", help="2-seed short-grid smoke test -> /tmp/exp72b_smoke.json")
    ap.add_argument("--cond", default="all",
                    choices=["all", "Nin128", "Nin400"] + list(CONDITIONS.keys()),
                    help="which condition(s) to run")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=None, help="override output JSON path")
    args = ap.parse_args()

    if args.checks:
        sys.exit(0 if run_checks() else 1)

    t0 = time.time()
    out_path = args.out or ("/tmp/exp72b_smoke.json" if args.smoke else OUT_JSON)
    seeds = E71.declared_seeds(20)
    grid = GRID
    n_bouts = N_BOUTS
    trials_50 = 60
    trials_200 = 30
    if args.smoke:
        seeds = seeds[:2]
        grid = np.array([20.0, 42.0, 54.0, 70.0, 120.0, 500.0], float)
        n_bouts = 2
        trials_50 = 20
        trials_200 = 15

    if args.cond == "all":
        cond_list = list(CONDITIONS.keys())
    elif args.cond == "Nin128":
        cond_list = ["Nin128_NE100_p025", "Nin128_NE100_p0125"]
    elif args.cond == "Nin400":
        cond_list = ["Nin400_NE400"]
    else:
        cond_list = [args.cond]

    existing = json.load(open(out_path)) if (not args.smoke and os.path.exists(out_path)) else {
        "experiment": "exp72b_control_decoding",
        "question": "Does cortical population decoding degradation emerge or stay <0.10 when N_in >= N_E removes the 32-channel input-redundancy bottleneck?",
        "conditions": {},
    }
    existing["mode"] = "smoke" if args.smoke else "full"
    existing["seeds"] = [int(s) for s in seeds]
    existing["software"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }

    with mp.get_context("fork").Pool(min(args.workers, len(seeds))) as pool:
        for cname in cond_list:
            tc = time.time()
            print(f"[exp72b] Running {cname} across {len(seeds)} seeds (workers={min(args.workers, len(seeds))})...", flush=True)
            jobs = [(cname, s, grid, n_bouts, trials_50, trials_200) for s in seeds]
            recs = pool.map(_seed_cond_job, jobs, chunksize=1)
            fails = [r for r in recs if "failed" in r]
            if fails:
                raise RuntimeError(f"{cname} seed {fails[0]['seed']} failed:\n{fails[0]['failed']}")
            recs.sort(key=lambda r: r["seed"])
            existing["conditions"][cname] = summarize_condition(cname, recs)
            existing["wall_s"] = time.time() - t0
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            E71._atomic_dump(existing, out_path)
            cm = existing["conditions"][cname]["metrics"]
            d55 = cm["acc_50ms_55hz"]["delta_clock45"]
            d25 = cm["acc_50ms_25hz"]["delta_clock45"]
            _fmt = lambda v: f"{v:+.4f}" if v is not None else "None"
            print(
                f"[exp72b] {cname} done in {time.time() - tc:.1f}s: "
                f"55Hz typ={_fmt(cm['acc_50ms_55hz']['typ']['point'])} "
                f"clk={_fmt(cm['acc_50ms_55hz']['clock45']['point'])} "
                f"delta={_fmt(d55['point'])} [{_fmt(d55['lo'])}, {_fmt(d55['hi'])}] | "
                f"25Hz delta={_fmt(d25['point'])} [{_fmt(d25['lo'])}, {_fmt(d25['hi'])}]",
                flush=True,
            )

    print(f"[exp72b] Saved -> {out_path} (total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
