#!/usr/bin/env python3
"""Experiment 72c -- Out-of-Sample Identity Ceilings, LOO/Fourier Curve
Analysis (R2-A / R2-D), and Ongoing Adult STDP vs Radial Homeostasis (R2-B).

Part 1 (c4_oob_probe_ceilings):
  Re-runs the Control-4 SVD ladder (none, scalar, K=0,1,2,3,4,6,8,16, K16_low_noise,
  K16_weight_oracle) across SEEDS=1..10 while drawing TWO independent out-of-sample (OOB)
  probes per reference/arm network at 500 pcw (plasticity_gain=0):
    - 9-repeat single probes (matching exp70 readout_repeats=9 and the 3x3=9 repeats of
      exp50/exp53/Control-4 resp_typ),
    - 27-repeat low-noise probes.
  Directly separates in-sample target-noise overfitting (K=16 chasing noisy 9-rep resp_typ)
  from true out-of-sample map identity recovery (where K16_weight_oracle reaches ~100% of
  the empirical 9-rep probe ceiling while OOB K=16 drops below W_ff oracle), computes
  normalized R_sim against every achievable ceiling (sim_probe9_ceil, sim_probe27_ceil,
  sim_sqrt9_ceil, sim_sqrt27_ceil, sim_redev_oob9/27), reports clean recovery_wcos_raw
  (avoiding exp71:715's clipped negative-denominator bug), and replaces invalid n=8 AICc/BIC
  with cross-validated interior LOO RMSE (loo_int6_rmse) + circular Fourier spectrum.

Part 2 (adult_ongoing_stdp):
  Tests non-frozen adult plasticity across the exact same 10 seeds (120 adult epochs x
  5 bouts at 500 pcw, E_gaba ~ -70.3 mV, prune=False, hebb_rate=0): multiplicative radial
  scaling (A1, xi=0) + threshold homeostasis alongside weak ongoing adult STDP (eta_adult in {0.0, 0.05, 0.10})
  in both typical and delayed (asd_kcc2_delay) networks, plus eta_adult=0.10 paired with
  scalar-gated orthogonal Hebbian plasticity (A3), evaluated with independent 9-rep & 27-rep
  OOB probes against both baseline typical (eta=0.0) and STDP-matched typical (eta=eta_adult).

Usage:
  python3 experiments/exp72c_adult_stdp_and_ceilings.py --checks
  python3 experiments/exp72c_adult_stdp_and_ceilings.py --smoke --workers 4
  python3 experiments/exp72c_adult_stdp_and_ceilings.py --part all --workers 24
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import platform
import sys
import time
import traceback
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "analysis")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import scipy
from scipy import optimize, stats

from _common import GRID, N_BOUTS, grounding
from gabaswitch import NetworkConfig
from gabaswitch import metrics as M
from gabaswitch.neuron import run_bout
from gabaswitch.plasticity import (alive_ee_count, homeostatic_scale,
                                   recurrent_hebb, threshold_homeostasis)
import exp50_observability as E50
import exp53_information_ladder as E53
import exp70_declared_tests as H
import exp71_revision_controls as E71

OUT_JSON = os.path.join(ROOT, "results", "exp72c_adult_stdp_and_ceilings.json")
EXP71_JSON = os.path.join(ROOT, "results", "exp71_revision_controls.json")
CONTROL4_SEEDS = list(range(1, 11))
RUNGS_C4 = ["none", "scalar", 0, 1, 2, 3, 4, 6, 8, 16, "K16_low_noise", "K16_weight_oracle"]
KS_CURVE = [0, 1, 2, 3, 4, 6, 8, 16]
ETAS_ADULT = (0.0, 0.05, 0.10)


# --------------------------------------------------------------------------- #
# Probe & normalization helpers
# --------------------------------------------------------------------------- #
def _oob_probe(net, seed: int, tag_name: str, stream_idx: int, repeats: int) -> np.ndarray:
    """Independent frozen probe on a deep copy so net.rng stays untouched."""
    n = copy.deepcopy(net)
    n.rng = np.random.default_rng([int(seed), 7203, H.arm_code(tag_name), int(stream_idx), int(repeats)])
    dev0 = replace(n.schedule.state_at(E50.REPAIR_PCW), plasticity_gain=0.0)
    return n.probe_map(dev_override=dev0, repeats=int(repeats))["resp"]


def _r_of_sim(sim: float) -> float:
    return float(2.0 * sim - 1.0)


def _boot_ci(arr: np.ndarray, key: str) -> dict:
    a = np.asarray(arr, float)
    fin = a[np.isfinite(a)]
    if fin.size == 0:
        return {"point": None, "lo": None, "hi": None, "sem": None, "n": 0}
    b = E71.boot(E71.mean_, fin, key=key)
    b["sem"] = float(fin.std(ddof=1) / np.sqrt(fin.size)) if fin.size > 1 else 0.0
    b["sd"] = float(fin.std(ddof=1)) if fin.size > 1 else 0.0
    return b


def _ratio_of_means_boot(num: np.ndarray, den: np.ndarray, key: str) -> dict:
    n = np.asarray(num, float)
    d = np.asarray(den, float)
    return E71.boot(E71.ratio_sums_, n, d, key=key)


# --------------------------------------------------------------------------- #
# Dynamic-bounds curve models & interior LOO (no AICc/BIC claims)
# --------------------------------------------------------------------------- #
def _fit_and_loo_curve(ks: np.ndarray, y: np.ndarray) -> dict:
    """Fit linear, piecewise hinge, continuous hinge, exponential, and 4-param Hill curves
    with y-adaptive bounds so arbitrary ceiling normalizations (e.g. R_oob9 in [-7, +1.5])
    fit cleanly without bound clipping; return RSS, RMSE, R^2, loo8_rmse, and loo_int6_rmse.
    """
    ks = np.asarray(ks, float)
    y = np.asarray(y, float)
    n = float(len(y))
    tss = float(np.sum((y - y.mean()) ** 2))

    def _fit_one(x_tr: np.ndarray, y_tr: np.ndarray, name: str):
        ymin, ymax = float(np.min(y_tr)), float(np.max(y_tr))
        yspan = max(ymax - ymin, 0.5)
        if name == "linear":
            coef = np.polyfit(x_tr, y_tr, 1)
            return lambda xq: np.polyval(coef, xq), {"coef": [float(v) for v in coef]}
        if name in ("hinge_piecewise", "hinge_continuous"):
            xhs = (2.5, 3.0, 3.5, 4.0, 4.5, 5.0) if name == "hinge_piecewise" else np.linspace(0.5, 12.0, 231)
            best = None
            for xh in xhs:
                X = np.column_stack([np.ones_like(x_tr), x_tr, np.maximum(0.0, x_tr - xh)])
                coef, *_ = np.linalg.lstsq(X, y_tr, rcond=None)
                rss = float(np.sum((y_tr - X @ coef) ** 2))
                if best is None or rss < best[0]:
                    best = (rss, float(xh), coef)
            _, xh, coef = best
            return (
                lambda xq, _c=coef, _xh=xh: _c[0] + _c[1] * np.asarray(xq) + _c[2] * np.maximum(0.0, np.asarray(xq) - _xh),
                {"hinge_k": xh, "coef": [float(v) for v in coef]},
            )
        if name == "exp_saturation":
            lo = [ymin - 0.5 * yspan, 0.0, 0.05]
            hi = [ymax + 1.0 * yspan, 5.0 * yspan, 20.0]
            p0 = [float(y_tr[-1]), float(max(y_tr[-1] - y_tr[0], 0.1)), 1.3]
            p0 = [np.clip(p0[i], lo[i] + 1e-4, hi[i] - 1e-4) for i in range(3)]
            p, _ = optimize.curve_fit(
                lambda k, yinf, span, k0: yinf - span * np.exp(-k / np.maximum(k0, 0.05)),
                x_tr, y_tr, p0=p0, bounds=(lo, hi), maxfev=100000,
            )
            return (
                lambda xq, _p=p: _p[0] - _p[1] * np.exp(-np.asarray(xq) / _p[2]),
                {"params_yinf_span_k0": [float(v) for v in p]},
            )
        if name == "hill_saturation":
            lo = [ymin - 1.5 * yspan, ymin - 0.5 * yspan, 0.05, 0.2]
            hi = [ymax + 0.5 * yspan, ymax + 1.0 * yspan, 16.0, 12.0]
            p0 = [float(y_tr[0]), float(y_tr[-1]), 1.0, 2.2]
            p0 = [np.clip(p0[i], lo[i] + 1e-4, hi[i] - 1e-4) for i in range(4)]
            p, _ = optimize.curve_fit(
                lambda k, y0, yinf, k50, h: y0 + (yinf - y0) * (
                    (np.maximum(k, 0.0) ** h) / (np.maximum(k, 0.0) ** h + np.maximum(k50, 0.01) ** h)
                ),
                x_tr, y_tr, p0=p0, bounds=(lo, hi), maxfev=100000,
            )
            return (
                lambda xq, _p=p: _p[0] + (_p[1] - _p[0]) * (
                    (np.maximum(np.asarray(xq), 0.0) ** _p[3])
                    / (np.maximum(np.asarray(xq), 0.0) ** _p[3] + _p[2] ** _p[3])
                ),
                {"params_y0_yinf_k50_h": [float(v) for v in p]},
            )
        raise KeyError(name)

    models = ("linear", "hinge_piecewise", "hinge_continuous", "exp_saturation", "hill_saturation")
    out = {}
    for m in models:
        pred_fn, extra = _fit_one(ks, y, m)
        rss = float(np.sum((y - pred_fn(ks)) ** 2))
        sq_errs = []
        for i in range(len(ks)):
            mask = np.arange(len(ks)) != i
            fn_loo, _ = _fit_one(ks[mask], y[mask], m)
            sq_errs.append((float(y[i]) - float(fn_loo(ks[i : i + 1])[0])) ** 2)
        out[m] = {
            "rss": rss,
            "rmse": float(np.sqrt(rss / n)),
            "r2": float(1.0 - rss / max(tss, 1e-15)),
            "loo8_rmse": float(np.sqrt(np.mean(sq_errs))),
            "loo_int6_rmse": float(np.sqrt(np.mean(sq_errs[1:-1]))),
            **extra,
        }
    return out


def _summarize_curve_family(per_seed_curves: list[dict]) -> dict:
    models = ("linear", "hinge_piecewise", "hinge_continuous", "exp_saturation", "hill_saturation")
    metrics = ("rss", "rmse", "r2", "loo8_rmse", "loo_int6_rmse")
    n_s = len(per_seed_curves)
    summary = {}
    for m in models:
        summary[m] = {}
        for met in metrics:
            vals = np.array([c[m][met] for c in per_seed_curves], float)
            summary[m][met] = {
                "mean": float(vals.mean()),
                "sd": float(vals.std(ddof=1)) if n_s > 1 else 0.0,
                "sem": float(vals.std(ddof=1) / np.sqrt(n_s)) if n_s > 1 else 0.0,
                "median": float(np.median(vals)),
            }
    pairs = [
        ("hill_saturation", "linear"),
        ("hill_saturation", "hinge_piecewise"),
        ("hill_saturation", "hinge_continuous"),
        ("hill_saturation", "exp_saturation"),
        ("exp_saturation", "linear"),
        ("exp_saturation", "hinge_piecewise"),
        ("exp_saturation", "hinge_continuous"),
    ]
    paired = {}
    for m1, m2 in pairs:
        pkey = f"{m1}_vs_{m2}"
        paired[pkey] = {}
        for met in ("loo_int6_rmse", "loo8_rmse", "rmse", "r2"):
            a = np.array([c[m1][met] for c in per_seed_curves], float)
            b = np.array([c[m2][met] for c in per_seed_curves], float)
            diff = a - b
            n_wins = int(np.sum(diff > 0)) if met == "r2" else int(np.sum(diff < 0))
            if n_s >= 2:
                t_st, t_p = stats.ttest_rel(a, b)
                try:
                    w_st, w_p = stats.wilcoxon(a, b)
                except ValueError:
                    w_st, w_p = float("nan"), float("nan")
            else:
                t_st, t_p, w_st, w_p = float("nan"), float("nan"), float("nan"), float("nan")
            paired[pkey][met] = {
                "mean_diff": float(diff.mean()),
                "sem_diff": float(diff.std(ddof=1) / np.sqrt(n_s)) if n_s > 1 else 0.0,
                "n_first_better": n_wins,
                "n_seeds": int(n_s),
                "paired_t": float(t_st) if np.isfinite(t_st) else None,
                "paired_t_p": float(t_p) if np.isfinite(t_p) else None,
                "wilcoxon_W": float(w_st) if np.isfinite(w_st) else None,
                "wilcoxon_p": float(w_p) if np.isfinite(w_p) else None,
            }
    return {"summary": summary, "paired_comparisons": paired}


# --------------------------------------------------------------------------- #
# Part 1: Control 4 + Independent Out-of-Sample Probes & Ceilings
# --------------------------------------------------------------------------- #
def _prep_part1_seed(args) -> dict:
    seed, grid, n_bouts, n_repair_epochs = args
    t0 = time.time()
    cfg = NetworkConfig()
    g = grounding()

    net_t = E50.make_phenotype("typical", seed=seed, grounding=g, config=cfg)
    net_t.develop(grid, n_bouts=n_bouts, probe=True)
    Xhat = E50.unit_patterns(net_t.env)
    feat = net_t.env.pattern_centers
    feat_in = net_t.env.input_features
    R0 = np.zeros((cfg.N_E, cfg.n_patterns))
    tail_typ = [
        E50.repair_epoch(net_t, "A1_rate_radial", R0, Xhat, 0.0, np.zeros_like(R0), prune=False)
        for _ in range(n_repair_epochs)
    ]
    n_ad = min(E50.N_ADULT, len(tail_typ))
    resp_typ = np.mean([e["resp"] for e in tail_typ[-n_ad:]], axis=0)
    sel_typ = float(np.mean([e["selectivity"] for e in tail_typ[-n_ad:]]))
    W_typ = net_t.state["W_ff"].copy()
    mask_typ = net_t.state["ff_mask"].copy()
    tot = resp_typ.sum(1, keepdims=True)
    Q_full = resp_typ / np.where(tot > 1e-9, tot, 1.0)
    sel_target = float(np.mean(E50.raw_selectivity(resp_typ, feat)))

    # Two independent held-out 9-rep and 27-rep probes on net_t (using deep copy; net_t.rng untouched)
    typ_oob9_a = _oob_probe(net_t, seed, "typ_oob", 1, 9)
    typ_oob9_b = _oob_probe(net_t, seed, "typ_oob", 2, 9)
    typ_oob27_a = _oob_probe(net_t, seed, "typ_oob", 1, 27)
    typ_oob27_b = _oob_probe(net_t, seed, "typ_oob", 2, 27)
    sim_probe9_ceil = float(M.map_similarity(typ_oob9_a, typ_oob9_b))
    sim_probe27_ceil = float(M.map_similarity(typ_oob27_a, typ_oob27_b))
    r_probe9 = _r_of_sim(sim_probe9_ceil)
    r_probe27 = _r_of_sim(sim_probe27_ceil)
    sim_sqrt9_ceil = float(0.5 * (np.sqrt(max(r_probe9, 0.0)) + 1.0))
    sim_sqrt27_ceil = float(0.5 * (np.sqrt(max(r_probe27, 0.0)) + 1.0))
    sim_targ_vs_oob9 = float(0.5 * (M.map_similarity(resp_typ, typ_oob9_a) + M.map_similarity(resp_typ, typ_oob9_b)))

    # Delayed network (asd_kcc2_delay)
    net_a = E50.make_phenotype("asd_kcc2_delay", seed=seed, grounding=g, config=cfg)
    hist_a = net_a.develop(grid, n_bouts=n_bouts, probe=True)
    n_ad_g = min(E50.N_ADULT, len(grid))
    sel_del = float(np.mean(hist_a["mean_selectivity"][-n_ad_g:]))
    resp_del = np.mean([hist_a["snapshots"][float(p)] for p in grid[-n_ad_g:]], axis=0)
    sim_del_insample = float(M.map_similarity(resp_del, resp_typ))
    snap_a = E50.snapshot(net_a)
    snap_t = E50.snapshot(net_t)
    wcos_del = E71._weight_cos(snap_a["state"]["W_ff"], W_typ, mask_typ)

    del_oob9 = _oob_probe(net_a, seed, "del_oob", 1, 9)
    del_oob27 = _oob_probe(net_a, seed, "del_oob", 1, 27)
    sim_del_oob9 = float(0.5 * (M.map_similarity(del_oob9, typ_oob9_a) + M.map_similarity(del_oob9, typ_oob9_b)))
    sim_del_oob27 = float(0.5 * (M.map_similarity(del_oob27, typ_oob27_a) + M.map_similarity(del_oob27, typ_oob27_b)))

    # Circular Fourier decomposition of Q_full
    Qc = Q_full - Q_full.mean(0, keepdims=True)
    _, sv, Vh = np.linalg.svd(Qc, full_matrices=False)
    ve_sv = (sv ** 2) / np.sum(sv ** 2)
    angles_rad = np.deg2rad(feat)
    fourier_r2 = {}
    basis_m = {}
    for m in range(1, 5):
        c = np.cos(2.0 * m * angles_rad); c /= np.linalg.norm(c)
        s = np.sin(2.0 * m * angles_rad); s /= np.linalg.norm(s)
        basis_m[m] = (c, s)
    for r in range(min(8, Vh.shape[0])):
        v = Vh[r]
        fourier_r2[str(r + 1)] = {
            f"m{m}": float((v @ basis_m[m][0]) ** 2 + (v @ basis_m[m][1]) ** 2)
            for m in range(1, 5)
        }

    # Re-development baselines (2 fresh typical developments with same wiring)
    W_rd, resp_rd, rd_oob9, rd_oob27 = [], [], [], []
    for k in range(1, 3):
        nt_r = E50.make_phenotype("typical", seed=seed, grounding=g, config=cfg)
        nt_r.rng = np.random.default_rng([seed, 1000 + k])
        nt_r.develop(grid, n_bouts=n_bouts, probe=True)
        R0r = np.zeros((cfg.N_E, cfg.n_patterns))
        tt = [
            E50.repair_epoch(nt_r, "A1_rate_radial", R0r, Xhat, 0.0, np.zeros_like(R0r), prune=False)
            for _ in range(n_repair_epochs)
        ]
        W_rd.append(nt_r.state["W_ff"].copy())
        resp_rd.append(np.mean([e["resp"] for e in tt[-n_ad:]], axis=0))
        rd_oob9.append(_oob_probe(nt_r, seed, f"rd{k}_oob", 1, 9))
        rd_oob27.append(_oob_probe(nt_r, seed, f"rd{k}_oob", 1, 27))

    wcos_rd_to_typ = float(np.mean([E71._weight_cos(Wr, W_typ, mask_typ) for Wr in W_rd]))
    wcos_rd1_rd2 = E71._weight_cos(W_rd[0], W_rd[1], mask_typ)
    sim_redev_insample = float(np.mean([M.map_similarity(rr, resp_typ) for rr in resp_rd]))
    sim_redev_oob9 = float(np.mean([M.map_similarity(rr, tp) for rr in rd_oob9 for tp in (typ_oob9_a, typ_oob9_b)]))
    sim_redev_oob27 = float(np.mean([M.map_similarity(rr, tp) for rr in rd_oob27 for tp in (typ_oob27_a, typ_oob27_b)]))

    return {
        "seed": int(seed), "grid": grid, "n_bouts": int(n_bouts), "n_repair_epochs": int(n_repair_epochs),
        "Xhat": Xhat, "feat": feat, "feat_in": feat_in,
        "resp_typ": resp_typ, "W_typ": W_typ, "mask_typ": mask_typ, "Q_full": Q_full, "sel_target": sel_target,
        "typ_oob9_a": typ_oob9_a, "typ_oob9_b": typ_oob9_b,
        "typ_oob27_a": typ_oob27_a, "typ_oob27_b": typ_oob27_b,
        "del_oob9": del_oob9, "del_oob27": del_oob27,
        "snap_a": snap_a, "snap_t": snap_t,
        "sel_typ": sel_typ, "sel_del": sel_del,
        "wsel_typ": float(E50.weight_space_readouts(W_typ, mask_typ.astype(float), feat_in)["w_selectivity"]),
        "wsel_del": float(E50.weight_space_readouts(snap_a["state"]["W_ff"].copy(), mask_typ.astype(float), feat_in)["w_selectivity"]),
        "baselines": {
            "sel_typ": sel_typ,
            "sel_del": sel_del,
            "sim_del_insample": sim_del_insample,
            "sim_redev_insample": sim_redev_insample,
            "sim_del_oob9": sim_del_oob9,
            "sim_del_oob27": sim_del_oob27,
            "sim_probe9_ceil": sim_probe9_ceil,
            "sim_probe27_ceil": sim_probe27_ceil,
            "r_probe9": r_probe9,
            "r_probe27": r_probe27,
            "sim_sqrt9_ceil": sim_sqrt9_ceil,
            "sim_sqrt27_ceil": sim_sqrt27_ceil,
            "sim_targ_vs_oob9": sim_targ_vs_oob9,
            "sim_redev_oob9": sim_redev_oob9,
            "sim_redev_oob27": sim_redev_oob27,
            "wcos_del": wcos_del,
            "wcos_rd_to_typ": wcos_rd_to_typ,
            "wcos_rd1_rd2": wcos_rd1_rd2,
            "wcos_rd_minus_del": wcos_rd_to_typ - wcos_del,
        },
        "singular_ve": [float(x) for x in ve_sv[:10]],
        "fourier_r2": fourier_r2,
        "prep_wall_s": time.time() - t0,
    }


def _run_part1_arm(args) -> tuple[int, str, dict]:
    b, rung = args
    seed = b["seed"]
    n_ep = b["n_repair_epochs"]
    n_bouts = b["n_bouts"]
    n_ad = min(E50.N_ADULT, n_ep)
    cfg = NetworkConfig()
    net_a = E50.make_phenotype("asd_kcc2_delay", seed=seed, grounding=grounding(), config=cfg)
    E50.restore(net_a, b["snap_a"])

    Xhat, Q_full, W_typ, mask_typ = b["Xhat"], b["Q_full"], b["W_typ"], b["mask_typ"]
    feat, feat_in, resp_typ = b["feat"], b["feat_in"], b["resp_typ"]
    key = str(rung)

    if rung in ("none", "scalar") or isinstance(rung, int):
        R_trace = np.zeros((cfg.N_E, cfg.n_patterns))
        if rung in ("none", "scalar"):
            arm_n = "A1_rate_radial" if rung == "none" else "A3_structure_matched"
            traj = [E50.repair_epoch(net_a, arm_n, R_trace, Xhat, b["sel_target"], Q_full, prune=False)
                    for _ in range(n_ep)]
        else:
            Q_K = E53.rank_k_target(Q_full, int(rung))
            traj = [E53.ladder_epoch(net_a, R_trace, Xhat, Q_K) for _ in range(n_ep)]
        resp_end = np.mean([e["resp"] for e in traj[-n_ad:]], axis=0)
        sel_end = float(np.mean([e["selectivity"] for e in traj[-n_ad:]]))
    elif rung == "K16_low_noise":
        dev_ad = net_a.schedule.state_at(E50.REPAIR_PCW)
        traj_ln = []
        for ep in range(n_ep):
            W = net_a.state["W_ff"]; mask = net_a.state["ff_mask"].astype(float); stdp = net_a._stdp_dict()
            pr = net_a.probe_map(dev_override=dev_ad, repeats=3)["resp"]
            t_pr = pr.sum(1, keepdims=True)
            p_clean = pr / np.where(t_pr > 1e-9, t_pr, 1.0)
            tv = 0.5 * np.abs(Q_full - p_clean).sum(1)
            for _ in range(n_bouts):
                stim = net_a.env.bout(E50.REPAIR_PCW, cfg.dt, net_a.rng)
                res = run_bout(net_a.state, stim, dev_ad, net_a.bio, stdp, cfg.dt,
                               seed=int(net_a.rng.integers(2 ** 31 - 1)))
                threshold_homeostasis(net_a.state, res["spike_counts"], res["dur_s"],
                                      target_E=cfg.target_rate, target_I=cfg.target_rate_I, rate=cfg.theta_rate)
                Wnorm = np.sqrt((W * W).sum(1, keepdims=True) + 1e-12)
                homeostatic_scale(net_a.state, res["spike_counts"], res["dur_s"],
                                  target_rate=cfg.target_rate, rate=cfg.homeo_rate,
                                  wmax=cfg.wmax_ff, leak=0.0, rng=net_a.rng)
                U = E50.oracle_direction(pr, Q_full, W, mask, Xhat)
                W += (cfg.homeo_rate * E50.XI * tv)[:, None] * Wnorm * U
                np.clip(W, 0.0, cfg.wmax_ff, out=W)
            if ep >= n_ep - n_ad:
                traj_ln.append(net_a.probe_map(dev_override=dev_ad))
        resp_end = np.mean([e["resp"] for e in traj_ln], axis=0)
        sel_end = float(np.mean([e["mean_selectivity"] for e in traj_ln]))
    elif rung == "K16_weight_oracle":
        dev_ad = net_a.schedule.state_at(E50.REPAIR_PCW)
        traj_wo = []
        Wt_dir = W_typ * mask_typ
        Wt_dir /= (np.linalg.norm(Wt_dir, axis=1, keepdims=True) + 1e-12)
        for ep in range(n_ep):
            W = net_a.state["W_ff"]; mask = net_a.state["ff_mask"].astype(float); stdp = net_a._stdp_dict()
            for _ in range(n_bouts):
                stim = net_a.env.bout(E50.REPAIR_PCW, cfg.dt, net_a.rng)
                res = run_bout(net_a.state, stim, dev_ad, net_a.bio, stdp, cfg.dt,
                               seed=int(net_a.rng.integers(2 ** 31 - 1)))
                threshold_homeostasis(net_a.state, res["spike_counts"], res["dur_s"],
                                      target_E=cfg.target_rate, target_I=cfg.target_rate_I, rate=cfg.theta_rate)
                Wnorm = np.sqrt((W * W).sum(1, keepdims=True) + 1e-12)
                homeostatic_scale(net_a.state, res["spike_counts"], res["dur_s"],
                                  target_rate=cfg.target_rate, rate=cfg.homeo_rate,
                                  wmax=cfg.wmax_ff, leak=0.0, rng=net_a.rng)
                Wn = W * mask; Wn /= (np.linalg.norm(Wn, axis=1, keepdims=True) + 1e-12)
                U = E50._orthonormal_rows(Wt_dir - Wn, W, mask)
                w_err = 0.5 * np.linalg.norm(Wt_dir - Wn, axis=1)
                W += (cfg.homeo_rate * E50.XI * w_err)[:, None] * Wnorm * U
                np.clip(W, 0.0, cfg.wmax_ff, out=W)
            if ep >= n_ep - n_ad:
                traj_wo.append(net_a.probe_map(dev_override=dev_ad))
        resp_end = np.mean([e["resp"] for e in traj_wo], axis=0)
        sel_end = float(np.mean([e["mean_selectivity"] for e in traj_wo]))
    else:
        raise KeyError(rung)

    # Independent held-out 9-rep & 27-rep OOB probes
    post_oob9 = _oob_probe(net_a, seed, f"c4_{key}", 1, 9)
    post_oob27 = _oob_probe(net_a, seed, f"c4_{key}", 1, 27)
    sim_insample = float(M.map_similarity(resp_end, resp_typ))
    sim_oob9 = float(0.5 * (M.map_similarity(post_oob9, b["typ_oob9_a"]) + M.map_similarity(post_oob9, b["typ_oob9_b"])))
    sim_oob27 = float(0.5 * (M.map_similarity(post_oob27, b["typ_oob27_a"]) + M.map_similarity(post_oob27, b["typ_oob27_b"])))

    ws = E50.weight_space_readouts(net_a.state["W_ff"], net_a.state["ff_mask"], feat_in, W_typ)
    bl = b["baselines"]
    rec_sel = (sel_end - bl["sel_del"]) / max(bl["sel_typ"] - bl["sel_del"], 1e-9)
    rec_wsel = (float(ws["w_selectivity"]) - b["wsel_del"]) / max(b["wsel_typ"] - b["wsel_del"], 1e-9)
    rec_wcos_raw = (float(ws["w_dir_cos_typ"]) - bl["wcos_del"]) / max(1.0 - bl["wcos_del"], 1e-9)

    return int(seed), key, {
        "K": -1 if isinstance(rung, str) else int(rung),
        "selectivity_end": sel_end,
        "recovery_sharpness": float(rec_sel),
        "sim_insample": sim_insample,
        "sim_oob9": sim_oob9,
        "sim_oob27": sim_oob27,
        "r_oob9": _r_of_sim(sim_oob9),
        "r_oob27": _r_of_sim(sim_oob27),
        "R_insample_vs1": float((sim_insample - bl["sim_del_insample"]) / max(1.0 - bl["sim_del_insample"], 1e-9)),
        "R_oob9_vs1": float((sim_oob9 - bl["sim_del_oob9"]) / max(1.0 - bl["sim_del_oob9"], 1e-9)),
        "R_oob9_vs_probe9": float((sim_oob9 - bl["sim_del_oob9"]) / max(bl["sim_probe9_ceil"] - bl["sim_del_oob9"], 1e-9)),
        "R_oob9_vs_sqrt9": float((sim_oob9 - bl["sim_del_oob9"]) / max(bl["sim_sqrt9_ceil"] - bl["sim_del_oob9"], 1e-9)),
        "R_oob27_vs1": float((sim_oob27 - bl["sim_del_oob27"]) / max(1.0 - bl["sim_del_oob27"], 1e-9)),
        "R_oob27_vs_probe27": float((sim_oob27 - bl["sim_del_oob27"]) / max(bl["sim_probe27_ceil"] - bl["sim_del_oob27"], 1e-9)),
        "R_oob27_vs_sqrt27": float((sim_oob27 - bl["sim_del_oob27"]) / max(bl["sim_sqrt27_ceil"] - bl["sim_del_oob27"], 1e-9)),
        "w_dir_cos_typ": float(ws["w_dir_cos_typ"]),
        "w_selectivity": float(ws["w_selectivity"]),
        "recovery_wsel": float(rec_wsel),
        "recovery_wcos_raw": float(rec_wcos_raw),
    }


def summarize_part1(bundles: list[dict], arm_results: list[tuple[int, str, dict]], smoke: bool = False) -> dict:
    seeds = [b["seed"] for b in bundles]
    by_seed = {
        b["seed"]: {
            "seed": b["seed"],
            "baselines": b["baselines"],
            "singular_ve": b["singular_ve"],
            "fourier_r2": b["fourier_r2"],
            "arms": {},
        }
        for b in bundles
    }
    for s, key, rec in arm_results:
        by_seed[s]["arms"][key] = rec
    per_seed = [by_seed[s] for s in seeds]

    # Cross-check against archived exp71 Control 4 when running full GRID / 120 epochs
    xcheck_exp71 = {"available": False}
    if not smoke and os.path.exists(EXP71_JSON):
        e71_c4 = json.load(open(EXP71_JSON)).get("control4", {})
        if e71_c4.get("seeds") == seeds:
            diffs = {}
            for r_key in [str(r) for r in RUNGS_C4]:
                diffs[r_key] = float(max(
                    abs(per_seed[i]["arms"][r_key]["R_insample_vs1"] - e71_c4["per_seed"][i]["arms"][r_key]["recovery_identity"])
                    for i in range(len(seeds))
                ))
            xcheck_exp71 = {"available": True, "max_abs_diff_R_insample_vs1": float(max(diffs.values())), "per_rung": diffs}

    # Ceilings summary
    ceil_keys = list(per_seed[0]["baselines"].keys())
    ceilings = {
        k: _boot_ci(np.array([s["baselines"][k] for s in per_seed], float), key=f"72c_p1_ceil_{k}")
        for k in ceil_keys
    }

    # Rungs summary
    rung_keys = [str(r) for r in RUNGS_C4]
    metric_keys = (
        "selectivity_end", "recovery_sharpness",
        "sim_insample", "sim_oob9", "sim_oob27", "r_oob9", "r_oob27",
        "R_insample_vs1", "R_oob9_vs1", "R_oob9_vs_probe9", "R_oob9_vs_sqrt9",
        "R_oob27_vs1", "R_oob27_vs_probe27", "R_oob27_vs_sqrt27",
        "w_dir_cos_typ", "w_selectivity", "recovery_wsel", "recovery_wcos_raw",
    )
    summary = {}
    redev_num9 = lambda r_k: np.array([s["arms"][r_k]["sim_oob9"] - s["baselines"]["sim_del_oob9"] for s in per_seed], float)
    redev_den9 = np.array([s["baselines"]["sim_redev_oob9"] - s["baselines"]["sim_del_oob9"] for s in per_seed], float)
    redev_num27 = lambda r_k: np.array([s["arms"][r_k]["sim_oob27"] - s["baselines"]["sim_del_oob27"] for s in per_seed], float)
    redev_den27 = np.array([s["baselines"]["sim_redev_oob27"] - s["baselines"]["sim_del_oob27"] for s in per_seed], float)

    for r_k in rung_keys:
        blk = {}
        for mk in metric_keys:
            blk[mk] = _boot_ci(np.array([s["arms"][r_k][mk] for s in per_seed], float), key=f"72c_p1_{r_k}_{mk}")
        blk["R_oob9_vs_redev9_ratio_means"] = _ratio_of_means_boot(redev_num9(r_k), redev_den9, key=f"72c_p1_{r_k}_redev9")
        blk["R_oob27_vs_redev27_ratio_means"] = _ratio_of_means_boot(redev_num27(r_k), redev_den27, key=f"72c_p1_{r_k}_redev27")
        if r_k != "none" and len(seeds) >= 4:
            blk["vs_none_oob9"] = E53.paired_test(
                [s["arms"][r_k]["R_oob9_vs_probe9"] for s in per_seed],
                [s["arms"]["none"]["R_oob9_vs_probe9"] for s in per_seed],
            )
            blk["vs_none_oob27"] = E53.paired_test(
                [s["arms"][r_k]["R_oob27_vs_probe27"] for s in per_seed],
                [s["arms"]["none"]["R_oob27_vs_probe27"] for s in per_seed],
            )
        summary[r_k] = blk

    # Direct paired comparison: K=16 vs K16_weight_oracle (in-sample vs OOB9 vs OOB27)
    oracle_vs_k16 = {}
    if len(seeds) >= 4:
        for mk in ("sim_insample", "sim_oob9", "sim_oob27", "R_insample_vs1", "R_oob9_vs_probe9", "R_oob27_vs_probe27"):
            oracle_vs_k16[mk] = E53.paired_test(
                [s["arms"]["K16_weight_oracle"][mk] for s in per_seed],
                [s["arms"]["16"][mk] for s in per_seed],
            )

    # Curve fits + interior LOO RMSE on OOB9, OOB27, and in-sample curves (NO AICc/BIC)
    ks_arr = np.array(KS_CURVE, float)
    curve_analysis = {}
    for target_key in ("R_oob9_vs_probe9", "R_oob27_vs_probe27", "R_insample_vs1"):
        per_seed_c = []
        for s in per_seed:
            y = np.array([s["arms"][str(k)][target_key] for k in KS_CURVE], float)
            per_seed_c.append(_fit_and_loo_curve(ks_arr, y))
        curve_analysis[target_key] = _summarize_curve_family(per_seed_c)

    sv_mean = np.mean([s["singular_ve"] for s in per_seed], axis=0).tolist()
    fourier_mean = {
        sv_idx: {f"m{m}": float(np.mean([s["fourier_r2"][sv_idx][f"m{m}"] for s in per_seed])) for m in range(1, 5)}
        for sv_idx in ("1", "2", "3", "4", "5", "6")
    }

    return {
        "seeds": seeds,
        "exp71_cross_check": xcheck_exp71,
        "ceilings": ceilings,
        "summary": summary,
        "weight_oracle_vs_K16_paired": oracle_vs_k16,
        "curve_loo_analysis": curve_analysis,
        "singular_ve_mean": sv_mean,
        "fourier_r2_mean": fourier_mean,
        "per_seed": per_seed,
    }


# --------------------------------------------------------------------------- #
# Part 2: Ongoing Adult STDP + Radial Scaling vs Scalar-Gated Hebbian A3
# --------------------------------------------------------------------------- #
def _adult_epoch(net, arm: str, eta_adult: float, R_trace: np.ndarray, Xhat: np.ndarray, sel_target: float) -> dict:
    """Identical to E50.repair_epoch except dev.plasticity_gain is overridden to eta_adult."""
    cfg = net.cfg
    dev = replace(net.schedule.state_at(E50.REPAIR_PCW), plasticity_gain=float(eta_adult))
    stdp = net._stdp_dict()
    acc = {"rateE": [], "rateI": [], "gE": [], "gI": [], "radial": [], "perp": []}
    n_bouts = getattr(net, "_exp72c_n_bouts", N_BOUTS)
    Q_dummy = np.zeros((cfg.N_E, cfg.n_patterns))
    for _ in range(n_bouts):
        stim = net.env.bout(E50.REPAIR_PCW, cfg.dt, net.rng)
        res = run_bout(net.state, stim, dev, net.bio, stdp, cfg.dt,
                       seed=int(net.rng.integers(2 ** 31 - 1)))
        R_trace *= (1.0 - E50.EMA_BETA)
        R_trace += E50.EMA_BETA * res["resp"]
        threshold_homeostasis(net.state, res["spike_counts"], res["dur_s"],
                              target_E=cfg.target_rate, target_I=cfg.target_rate_I,
                              rate=cfg.theta_rate)
        step = E50.apply_controller(arm, net.state, cfg, net.rng, res["spike_counts"],
                                    res["dur_s"], R_trace, Xhat, sel_target, Q_dummy,
                                    net.env.pattern_centers)
        recurrent_hebb(net.state, res["resp"], eta=dev.plasticity_gain,
                       rate=cfg.hebb_rate, wmax=cfg.wmax_rec)
        acc["rateE"].append(res["rateE"]); acc["rateI"].append(res["rateI"])
        acc["gE"].append(res["mean_gE_E"]); acc["gI"].append(res["mean_gI_E"])
        acc["radial"].append(step["radial"]); acc["perp"].append(step["perp"])
    probe = net.probe_map(dev_override=dev)
    return {
        "rateE": float(np.mean(acc["rateE"])),
        "ei_ratio": M.ei_conductance_ratio(float(np.mean(acc["gE"])), float(np.mean(acc["gI"]))),
        "selectivity": float(probe["mean_selectivity"]),
        "resp": probe["resp"],
        "radial": float(np.mean(acc["radial"])),
        "perp": float(np.mean(acc["perp"])),
    }


def _run_part2_arm(args) -> tuple[int, str, dict]:
    b, tag, pheno, ctrl_arm, eta_adult = args
    seed = b["seed"]
    n_ep = b["n_repair_epochs"]
    n_ad = min(E50.N_ADULT, n_ep)
    cfg = NetworkConfig()
    net = E50.make_phenotype(pheno, seed=seed, grounding=grounding(), config=cfg)
    E50.restore(net, b["snap_t"] if pheno == "typical" else b["snap_a"])
    net._exp72c_n_bouts = b["n_bouts"]

    W_onset = net.state["W_ff"].copy()
    mask_f = net.state["ff_mask"].astype(float)
    Xhat = b["Xhat"]
    feat_in = b["feat_in"]
    R_trace = np.zeros((cfg.N_E, cfg.n_patterns))
    traj = [_adult_epoch(net, ctrl_arm, eta_adult, R_trace, Xhat, b["sel_target"]) for _ in range(n_ep)]

    W_end = net.state["W_ff"].copy()
    n0 = np.linalg.norm(W_onset, axis=1) + 1e-12
    n1 = np.linalg.norm(W_end, axis=1) + 1e-12
    cos_onset = np.sum(W_onset * W_end, axis=1) / (n0 * n1)
    ws_typ0 = E50.weight_space_readouts(W_end, mask_f, feat_in, b["W_typ"])

    oob9 = _oob_probe(net, seed, f"p2_{tag}", 1, 9)
    oob27 = _oob_probe(net, seed, f"p2_{tag}", 1, 27)
    oob9_b = _oob_probe(net, seed, f"p2_{tag}", 2, 9)
    oob27_b = _oob_probe(net, seed, f"p2_{tag}", 2, 27)

    sel_end = float(np.mean([e["selectivity"] for e in traj[-n_ad:]]))
    sim_oob9_typ0 = float(0.5 * (M.map_similarity(oob9, b["typ_oob9_a"]) + M.map_similarity(oob9, b["typ_oob9_b"])))
    sim_oob27_typ0 = float(0.5 * (M.map_similarity(oob27, b["typ_oob27_a"]) + M.map_similarity(oob27, b["typ_oob27_b"])))

    return int(seed), tag, {
        "pheno": pheno,
        "ctrl_arm": ctrl_arm,
        "eta_adult": float(eta_adult),
        "sel_end": sel_end,
        "rateE": float(np.mean([e["rateE"] for e in traj[-n_ad:]])),
        "ei_ratio": float(np.mean([e["ei_ratio"] for e in traj[-n_ad:]])),
        "w_selectivity": float(ws_typ0["w_selectivity"]),
        "w_dir_cos_typ0": float(ws_typ0["w_dir_cos_typ"]),
        "angle_moved_from_onset_deg_med": float(np.degrees(np.arccos(np.clip(np.median(cos_onset), -1, 1)))),
        "homeo_perp_path_rel": float(np.sum([e["perp"] for e in traj])),
        "homeo_radial_step_mean": float(np.mean([e["radial"] for e in traj])),
        "frac_w_clipped_wmax": float(np.mean(W_end[mask_f > 0] >= cfg.wmax_ff - 1e-6)),
        "frac_w_zero": float(np.mean(W_end[mask_f > 0] <= 1e-6)),
        "ee_alive_end": int(alive_ee_count(net.state)),
        "sel_trajectory": [float(e["selectivity"]) for e in traj],
        "sim_oob9_typ0": sim_oob9_typ0,
        "sim_oob27_typ0": sim_oob27_typ0,
        "sim_self_probe9": float(M.map_similarity(oob9, oob9_b)),
        "sim_self_probe27": float(M.map_similarity(oob27, oob27_b)),
        "W_end": W_end,
        "oob9": oob9,
        "oob9_b": oob9_b,
        "oob27": oob27,
        "oob27_b": oob27_b,
    }


def summarize_part2(bundles: list[dict], p2_results: list[tuple[int, str, dict]]) -> dict:
    by_seed_b = {b["seed"]: b for b in bundles}
    by_seed_r = {b["seed"]: {} for b in bundles}
    for s, tag, rec in p2_results:
        by_seed_r[s][tag] = rec

    seeds = [b["seed"] for b in bundles]
    tags = [
        "typ_eta0.00", "typ_eta0.05", "typ_eta0.10",
        "del_eta0.00", "del_eta0.05", "del_eta0.10", "del_A3_eta0.10",
    ]
    matched_typ_map = {
        "typ_eta0.00": "typ_eta0.00",
        "typ_eta0.05": "typ_eta0.05",
        "typ_eta0.10": "typ_eta0.10",
        "del_eta0.00": "typ_eta0.00",
        "del_eta0.05": "typ_eta0.05",
        "del_eta0.10": "typ_eta0.10",
        "del_A3_eta0.10": "typ_eta0.10",
    }

    per_seed = []
    for s in seeds:
        b = by_seed_b[s]
        bl = b["baselines"]
        mask_f = b["mask_typ"].astype(float)
        typ0 = by_seed_r[s]["typ_eta0.00"]
        sel_typ0 = typ0["sel_end"]
        wsel_typ0 = typ0["w_selectivity"]
        p9_ceil_typ0 = typ0["sim_self_probe9"]
        p27_ceil_typ0 = typ0["sim_self_probe27"]
        arms_clean = {}
        for tag in tags:
            r = dict(by_seed_r[s][tag])
            mtyp = by_seed_r[s][matched_typ_map[tag]]
            sim9_m = float(0.5 * (M.map_similarity(r["oob9"], mtyp["oob9"]) + M.map_similarity(r["oob9"], mtyp["oob9_b"])))
            sim27_m = float(0.5 * (M.map_similarity(r["oob27"], mtyp["oob27"]) + M.map_similarity(r["oob27"], mtyp["oob27_b"])))
            sim9_0 = float(0.5 * (M.map_similarity(r["oob9"], typ0["oob9"]) + M.map_similarity(r["oob9"], typ0["oob9_b"])))
            sim27_0 = float(0.5 * (M.map_similarity(r["oob27"], typ0["oob27"]) + M.map_similarity(r["oob27"], typ0["oob27_b"])))
            wcos_m = E71._weight_cos(r["W_end"], mtyp["W_end"], mask_f)
            wcos_del_m = E71._weight_cos(b["snap_a"]["state"]["W_ff"], mtyp["W_end"], mask_f)

            rec_sel_0 = (r["sel_end"] - bl["sel_del"]) / max(sel_typ0 - bl["sel_del"], 1e-9)
            rec_sel_m = (r["sel_end"] - bl["sel_del"]) / max(mtyp["sel_end"] - bl["sel_del"], 1e-9)
            rec_wsel_0 = (r["w_selectivity"] - b["wsel_del"]) / max(wsel_typ0 - b["wsel_del"], 1e-9)
            rec_wcos_0 = (r["w_dir_cos_typ0"] - bl["wcos_del"]) / max(1.0 - bl["wcos_del"], 1e-9)
            rec_wcos_m = (wcos_m - wcos_del_m) / max(1.0 - wcos_del_m, 1e-9)

            # Out-of-sample delayed baseline against typ0 & matched-eta typical
            del_oob9_0 = float(0.5 * (M.map_similarity(b["del_oob9"], typ0["oob9"]) + M.map_similarity(b["del_oob9"], typ0["oob9_b"])))
            del_oob27_0 = float(0.5 * (M.map_similarity(b["del_oob27"], typ0["oob27"]) + M.map_similarity(b["del_oob27"], typ0["oob27_b"])))
            del_oob9_m = float(0.5 * (M.map_similarity(b["del_oob9"], mtyp["oob9"]) + M.map_similarity(b["del_oob9"], mtyp["oob9_b"])))
            del_oob27_m = float(0.5 * (M.map_similarity(b["del_oob27"], mtyp["oob27"]) + M.map_similarity(b["del_oob27"], mtyp["oob27_b"])))
            R_sim_oob9_0 = (sim9_0 - del_oob9_0) / max(p9_ceil_typ0 - del_oob9_0, 1e-9)
            R_sim_oob27_0 = (sim27_0 - del_oob27_0) / max(p27_ceil_typ0 - del_oob27_0, 1e-9)
            R_sim_oob9_m = (sim9_m - del_oob9_m) / max(mtyp["sim_self_probe9"] - del_oob9_m, 1e-9)
            R_sim_oob27_m = (sim27_m - del_oob27_m) / max(mtyp["sim_self_probe27"] - del_oob27_m, 1e-9)

            for drop_k in ("W_end", "oob9", "oob9_b", "oob27", "oob27_b"):
                r.pop(drop_k, None)
            r.update({
                "sim_oob9_vs_typ0": sim9_0,
                "sim_oob27_vs_typ0": sim27_0,
                "R_sim_oob9_vs_typ0_probe9": float(R_sim_oob9_0),
                "R_sim_oob27_vs_typ0_probe27": float(R_sim_oob27_0),
                "sim_oob9_vs_typ_matched_eta": sim9_m,
                "sim_oob27_vs_typ_matched_eta": sim27_m,
                "R_sim_oob9_vs_typ_matched_eta_probe9": float(R_sim_oob9_m),
                "R_sim_oob27_vs_typ_matched_eta_probe27": float(R_sim_oob27_m),
                "typ_matched_eta_probe9_ceil": float(mtyp["sim_self_probe9"]),
                "typ_matched_eta_probe27_ceil": float(mtyp["sim_self_probe27"]),
                "w_dir_cos_typ_matched_eta": float(wcos_m),
                "w_dir_cos_del_vs_typ_matched_eta": float(wcos_del_m),
                "recovery_sel_vs_typ0": float(rec_sel_0),
                "recovery_sel_vs_typ_matched_eta": float(rec_sel_m),
                "recovery_wsel_vs_typ0": float(rec_wsel_0),
                "recovery_wcos_raw_vs_typ0": float(rec_wcos_0),
                "recovery_wcos_raw_vs_typ_matched_eta": float(rec_wcos_m),
            })
            arms_clean[tag] = r
        per_seed.append({"seed": int(s), "sel_del_onset": bl["sel_del"], "sim_del_oob9": bl["sim_del_oob9"],
                         "wcos_del": bl["wcos_del"], "arms": arms_clean, "typ_eta0_self_probe9": p9_ceil_typ0})

    summary = {}
    summary_keys = (
        "sel_end", "recovery_sel_vs_typ0", "recovery_sel_vs_typ_matched_eta",
        "sim_oob9_vs_typ0", "R_sim_oob9_vs_typ0_probe9",
        "sim_oob27_vs_typ0", "R_sim_oob27_vs_typ0_probe27",
        "sim_oob9_vs_typ_matched_eta", "R_sim_oob9_vs_typ_matched_eta_probe9",
        "sim_oob27_vs_typ_matched_eta", "R_sim_oob27_vs_typ_matched_eta_probe27",
        "w_selectivity", "recovery_wsel_vs_typ0",
        "w_dir_cos_typ0", "recovery_wcos_raw_vs_typ0",
        "w_dir_cos_typ_matched_eta", "recovery_wcos_raw_vs_typ_matched_eta",
        "angle_moved_from_onset_deg_med", "homeo_perp_path_rel",
        "rateE", "ei_ratio", "frac_w_clipped_wmax", "frac_w_zero",
    )
    for tag in tags:
        summary[tag] = {
            mk: _boot_ci(np.array([r["arms"][tag][mk] for r in per_seed], float), key=f"72c_p2_{tag}_{mk}")
            for mk in summary_keys
        }

    paired = {}
    if len(seeds) >= 4:
        contrasts = [
            ("del_eta0.05_vs_del_eta0.00", "del_eta0.05", "del_eta0.00"),
            ("del_eta0.10_vs_del_eta0.00", "del_eta0.10", "del_eta0.00"),
            ("del_A3_eta0.10_vs_del_eta0.10", "del_A3_eta0.10", "del_eta0.10"),
            ("del_A3_eta0.10_vs_del_eta0.00", "del_A3_eta0.10", "del_eta0.00"),
        ]
        for cname, a1, a2 in contrasts:
            paired[cname] = {
                mk: E53.paired_test([r["arms"][a1][mk] for r in per_seed], [r["arms"][a2][mk] for r in per_seed])
                for mk in ("sel_end", "recovery_sel_vs_typ0", "sim_oob9_vs_typ0", "R_sim_oob9_vs_typ0_probe9",
                           "w_selectivity", "w_dir_cos_typ0", "angle_moved_from_onset_deg_med")
            }

    return {"seeds": seeds, "etas_adult": list(ETAS_ADULT), "summary": summary, "paired_tests": paired, "per_seed": per_seed}


# --------------------------------------------------------------------------- #
# Sanity checks & CLI
# --------------------------------------------------------------------------- #
def run_checks() -> bool:
    print("[exp72c] Running fast checks (<5s)...")
    ok = True
    ok &= (CONTROL4_SEEDS == list(range(1, 11)))
    cfg = NetworkConfig()
    assert cfg.hebb_rate == 0.0, "expected default hebb_rate=0.0"

    # Check schedule at 500 pcw and dataclass eta override
    from gabaswitch import make_phenotype
    net = make_phenotype("asd_kcc2_delay", seed=1, grounding=grounding(), config=cfg)
    st_ad = net.schedule.state_at(E50.REPAIR_PCW)
    st_05 = replace(st_ad, plasticity_gain=0.05)
    assert st_ad.E_gaba < -68.0 and st_ad.plasticity_gain < 1e-4
    assert st_05.plasticity_gain == 0.05 and st_05.E_gaba == st_ad.E_gaba
    print(f"  Adult schedule @500pcw: E_gaba={st_ad.E_gaba:.2f} mV, default eta={st_ad.plasticity_gain:.2e}, override={st_05.plasticity_gain} -> PASS")

    # Check dynamic-bounds curve fitting & loo_int6_rmse on extreme OOB9-scaled synthetic curve + archived exp71
    ks = np.array(KS_CURVE, float)
    y_synth = np.array([-6.1, -2.5, 0.0, 0.66, 1.05, 1.08, 1.10, 0.74], float)
    res_synth = _fit_and_loo_curve(ks, y_synth)
    assert all(np.isfinite(res_synth[m]["loo_int6_rmse"]) for m in res_synth)
    print(f"  Synthetic OOB9-scale LOO check: Hill={res_synth['hill_saturation']['loo_int6_rmse']:.4f}, Hinge={res_synth['hinge_piecewise']['loo_int6_rmse']:.4f} -> PASS")

    if os.path.exists(EXP71_JSON):
        e71 = json.load(open(EXP71_JSON))
        if "control4" in e71 and "round2" in e71:
            ps = e71["control4"]["per_seed"]
            curves = [_fit_and_loo_curve(ks, np.array([s["arms"][str(k)]["recovery_identity"] for k in KS_CURVE], float)) for s in ps]
            fam = _summarize_curve_family(curves)
            arch_loo = e71["round2"]["control4_per_seed_aicc"]["summary"]["hill_saturation"]["loo_int6_rmse"]["mean"]
            new_loo = fam["summary"]["hill_saturation"]["loo_int6_rmse"]["mean"]
            diff = abs(new_loo - arch_loo)
            ok &= (diff < 0.01)
            print(f"  Cross-check vs archived exp71 Hill loo_int6_rmse: new={new_loo:.4f} vs archived={arch_loo:.4f} (diff={diff:.4e}) -> PASS")
    return bool(ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", action="store_true", help="run fast static/math checks and exit")
    ap.add_argument("--smoke", action="store_true", help="2-seed short-grid/short-epoch smoke test -> /tmp/exp72c_smoke.json")
    ap.add_argument("--part", default="all", choices=["all", "ceilings", "stdp"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.checks:
        sys.exit(0 if run_checks() else 1)

    t0 = time.time()
    out_path = args.out or ("/tmp/exp72c_smoke.json" if args.smoke else OUT_JSON)
    seeds = CONTROL4_SEEDS[:2] if args.smoke else CONTROL4_SEEDS
    grid = np.array([GRID[0], GRID[6], GRID[-1]], float) if args.smoke else GRID
    n_bouts = 2 if args.smoke else N_BOUTS
    if args.smoke:
        E50.N_BOUTS = n_bouts
    n_rep_ep = 4 if args.smoke else E50.N_REPAIR_EPOCHS

    existing = json.load(open(out_path)) if (not args.smoke and os.path.exists(out_path)) else {
        "experiment": "exp72c_adult_stdp_and_ceilings",
        "mode": "smoke" if args.smoke else "full",
    }
    existing["mode"] = "smoke" if args.smoke else "full"
    existing["seeds"] = list(seeds)
    existing["software"] = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}

    with mp.get_context("fork").Pool(args.workers) as pool:
        print(f"[exp72c] Preparing {len(seeds)} seeds (grid={len(grid)} ages, bouts={n_bouts}, repair_epochs={n_rep_ep})...", flush=True)
        bundles = pool.map(_prep_part1_seed, [(s, grid, n_bouts, n_rep_ep) for s in seeds], chunksize=1)
        bundles.sort(key=lambda b: b["seed"])

        if args.part in ("all", "ceilings"):
            tc = time.time()
            jobs_p1 = [(b, r) for b in bundles for r in RUNGS_C4]
            print(f"[exp72c] Running Part 1 ({len(jobs_p1)} arm jobs across {args.workers} workers)...", flush=True)
            res_p1 = pool.map(_run_part1_arm, jobs_p1, chunksize=1)
            existing["c4_oob_probe_ceilings"] = summarize_part1(bundles, res_p1, smoke=args.smoke)
            existing["wall_s"] = time.time() - t0
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            E71._atomic_dump(existing, out_path)
            sm1 = existing["c4_oob_probe_ceilings"]["summary"]
            c1 = existing["c4_oob_probe_ceilings"]["ceilings"]
            print(
                f"[exp72c] Part 1 done in {time.time() - tc:.1f}s: "
                f"probe9_ceil={c1['sim_probe9_ceil']['point']:.4f}, "
                f"K16_oob9={sm1['16']['sim_oob9']['point']:.4f} (R_p9={sm1['16']['R_oob9_vs_probe9']['point']:.3f}), "
                f"Wff_oob9={sm1['K16_weight_oracle']['sim_oob9']['point']:.4f} (R_p9={sm1['K16_weight_oracle']['R_oob9_vs_probe9']['point']:.3f})",
                flush=True,
            )

        if args.part in ("all", "stdp"):
            ts = time.time()
            arm_specs = [
                ("typ_eta0.00", "typical", "A1_rate_radial", 0.0),
                ("typ_eta0.05", "typical", "A1_rate_radial", 0.05),
                ("typ_eta0.10", "typical", "A1_rate_radial", 0.10),
                ("del_eta0.00", "asd_kcc2_delay", "A1_rate_radial", 0.0),
                ("del_eta0.05", "asd_kcc2_delay", "A1_rate_radial", 0.05),
                ("del_eta0.10", "asd_kcc2_delay", "A1_rate_radial", 0.10),
                ("del_A3_eta0.10", "asd_kcc2_delay", "A3_structure_matched", 0.10),
            ]
            jobs_p2 = [(b, tag, ph, arm, eta) for b in bundles for (tag, ph, arm, eta) in arm_specs]
            print(f"[exp72c] Running Part 2 ({len(jobs_p2)} arm jobs across {args.workers} workers)...", flush=True)
            res_p2 = pool.map(_run_part2_arm, jobs_p2, chunksize=1)
            existing["adult_ongoing_stdp"] = summarize_part2(bundles, res_p2)
            existing["wall_s"] = time.time() - t0
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            E71._atomic_dump(existing, out_path)
            sm2 = existing["adult_ongoing_stdp"]["summary"]
            print(
                f"[exp72c] Part 2 done in {time.time() - ts:.1f}s: "
                f"del_0.00 R_sel={sm2['del_eta0.00']['recovery_sel_vs_typ0']['point']:+.3f}, "
                f"del_0.05 R_sel={sm2['del_eta0.05']['recovery_sel_vs_typ0']['point']:+.3f} (sim_oob9={sm2['del_eta0.05']['sim_oob9_vs_typ0']['point']:.4f}), "
                f"del_0.10 R_sel={sm2['del_eta0.10']['recovery_sel_vs_typ0']['point']:+.3f} (sim_oob9={sm2['del_eta0.10']['sim_oob9_vs_typ0']['point']:.4f}), "
                f"del_A3_0.10 R_sel={sm2['del_A3_eta0.10']['recovery_sel_vs_typ0']['point']:+.3f}",
                flush=True,
            )

    print(f"[exp72c] Saved -> {out_path} (total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
