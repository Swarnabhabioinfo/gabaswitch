#!/usr/bin/env python3
"""Experiment 71 -- Non-destructive computational revision controls (Controls 1-5).

Additional computational controls without altering any frozen exp70* archives:
  Control 1A : Decouple V1b (2x discrete rate) overshoot vs true fast non-oscillatory
               homeostasis (substepped 20-bout integral 1x and 2x tracking).
  Control 1B : Non-oscillatory damped prenatal clamp (K=60 settling bouts at theta_rate=0.025
               held at 0.025 during <46 pcw plastic bouts) to render K4 genuinely testable.
  Control 2  : True subthreshold GABA caps (-58.5 mV below V_th+theta_min=-58.0 mV; -65.0 mV
               at E_L eliminating depolarising GABA) applied symmetrically to typ & delayed;
               PLUS clean temporal split (prenatal-only <46 pcw vs postnatal-only >=46 pcw) in
               both clock and matched-plasticity dose schedules.
  Control 3  : Postnatally-aligned critical period (onset ~50.3 pcw > 46, peak ~84.6 pcw) and
               early sensory onset (24 pcw) with untouched BrainSpan E_gaba/gaba_syn_scale;
               PLUS missing dose15 across all 40 declared seeds.
  Control 4  : exp53 SVD ladder filled at K=3 and K=6, typical weight-space re-development
               ceiling (W_typ_rd1 vs W_typ_rd2), K16_low_noise & K16_weight_oracle mechanism
               diagnostics, circular Fourier projections, and smooth saturation vs hinge fits.
  Control 5  : K3 decoding stress tests removing the 32-channel / 50-ms ceiling (110 Hz,
               100 ms, 200 ms @ 20 Hz, cell-subsample curve, N_in=64, N_E=100).

Usage:
  python3 experiments/exp71_revision_controls.py --checks
  python3 experiments/exp71_revision_controls.py --control all --workers 16
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "analysis")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy import optimize, stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

from _common import GRID, N_BOUTS, grounding
from gabaswitch import metrics as M
from gabaswitch.developmental import DevelopmentalSchedule, PHENOTYPES
from gabaswitch.network import DevelopmentalNetwork, NetworkConfig
from gabaswitch.neuron import run_bout
from gabaswitch.plasticity import (homeostatic_scale, recurrent_hebb,
                                   structural_prune, threshold_homeostasis)
from gabaswitch.stimuli import SensoryEnvironment
import exp70_declared_tests as H
import exp50_observability as E50
import exp53_information_ladder as E53

OUT_JSON = os.path.join(ROOT, "results", "exp71_revision_controls.json")
RAW_DIR = os.path.join(ROOT, "results", "exp71_raw")
EXP70_READ = os.path.join(ROOT, "results", "exp70_reading.json")
EXP53_JSON = os.path.join(ROOT, "results", "exp53_information_ladder.json")

BOOT_SEED = 20261130
N_BOOT = 10_000
N_WORKERS_DEFAULT = 16


# --------------------------------------------------------------------------- #
# Bootstrap & statistics helpers
# --------------------------------------------------------------------------- #
def _pct(b, q):
    b = b[np.isfinite(b)]
    return float(np.percentile(b, q)) if b.size else None


def boot(stat, *cols, key: str):
    cols = [np.asarray(c, float) for c in cols]
    n = cols[0].shape[0]
    rng = np.random.default_rng([BOOT_SEED, int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)])
    idx = rng.integers(0, n, size=(N_BOOT, n))
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.asarray(stat(*[c[idx] for c in cols]), float)
        point = float(np.asarray(stat(*[c[None] for c in cols]), float)[0])
    return {
        "point": point if np.isfinite(point) else None,
        "lo": _pct(b, 2.5),
        "hi": _pct(b, 97.5),
        "lo90": _pct(b, 5.0),
        "hi90": _pct(b, 95.0),
        "n_seeds": int(n),
    }


def mean_(x):
    return x.mean(1)


def loss_(arm, typ):
    return (typ - arm).sum(1) / typ.sum(1)


def ratio_sums_(num, den):
    return num.sum(1) / den.sum(1)


def ratio_mean_(num, den):
    return num.mean(1) / den.mean(1)


def declared_seeds(n: int) -> list[int]:
    beacon = json.load(open(EXP70_READ))["inputs"]["beacon_value"]
    return H.seeds_from_beacon(beacon, n)


# --------------------------------------------------------------------------- #
# Network helpers for Controls 1-3, 5
# --------------------------------------------------------------------------- #
class Exp71Network(H.Exp70Network):
    """Extends Exp70Network with optional damped prenatal clamp + gain/prune scaling."""
    damped_clamp = False
    damped_theta_rate = 0.025
    damped_settle_bouts = 60

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.extra = {"theta_at_clip": [], "w_sel": [], "dev_probe_resp": []}

    def run_epoch(self, pcw, n_bouts=3, learn=True, dev_override=None):
        c = self.cfg
        if learn and self.damped_clamp and pcw < H.DECLARED["clamp_below_pcw"]:
            dev0 = replace(dev_override or self.schedule.state_at(pcw), plasticity_gain=0.0)
            stdp = self._stdp_dict()
            for _ in range(self.damped_settle_bouts):
                stim = self.env.bout(pcw, c.dt, self.clamp_rng)
                res = run_bout(self.state, stim, dev0, self.bio, stdp, c.dt,
                               seed=int(self.clamp_rng.integers(2 ** 31 - 1)))
                threshold_homeostasis(self.state, res["spike_counts"], res["dur_s"],
                                      target_E=c.target_rate, target_I=c.target_rate_I,
                                      rate=self.damped_theta_rate)
            orig_rate = c.theta_rate
            c.theta_rate = self.damped_theta_rate
            try:
                out = DevelopmentalNetwork.run_epoch(self, pcw, n_bouts=n_bouts, learn=learn, dev_override=dev_override)
            finally:
                c.theta_rate = orig_rate
            th = self.state["theta"]
            self.extra["theta_at_clip"].append(float(np.mean((th <= -8.0 + 1e-9) | (th >= 30.0 - 1e-9))))
            self.extra["w_sel"].append(H.w_selectivity(self.state["W_ff"], self.state["ff_mask"], self.env.input_features))
            return out
        return super().run_epoch(pcw, n_bouts=n_bouts, learn=learn, dev_override=dev_override)


def _make_sched(delay: float, **sched_kw) -> DevelopmentalSchedule:
    params = dict(PHENOTYPES["typical"])
    params.update(sched_kw)
    params.update(kcc2_delay_weeks=float(delay))
    return DevelopmentalSchedule(grounding=grounding(), **params)


def _lag_fn_for_sched(T: DevelopmentalSchedule, D: DevelopmentalSchedule):
    onT = float(stats_brentq_onset(T))
    onD = float(stats_brentq_onset(D))
    shift = onD - onT
    def f(pcw):
        st = D.state_at(pcw)
        return replace(st, plasticity_gain=float(D.eta_peak * D.open_gate(pcw) * D.brake(pcw - shift)))
    return f


def _lagLR_fn_for_sched(T: DevelopmentalSchedule, D: DevelopmentalSchedule):
    onT = float(stats_brentq_onset(T))
    onD = float(stats_brentq_onset(D))
    ratio = onT / onD
    def f(pcw):
        st = D.state_at(pcw)
        return replace(st, plasticity_gain=float(D.eta_peak * D.open_gate(pcw) * D.brake(pcw * ratio)))
    return f


def stats_brentq_onset(s: DevelopmentalSchedule) -> float:
    from scipy.optimize import brentq
    return float(brentq(lambda t: float(s.open_gate(t)) - 0.5, 5.0, 300.0, xtol=1e-9))


def _dose_fn_for_sched(T: DevelopmentalSchedule, D: DevelopmentalSchedule):
    def f(pcw):
        return replace(D.state_at(pcw), plasticity_gain=float(T.plasticity_gain(pcw)))
    return f


def _gain_scale_fn(base_fn, sched: DevelopmentalSchedule, gain_mult: float):
    def f(pcw):
        st = base_fn(pcw) if base_fn is not None else sched.state_at(pcw)
        return replace(st, plasticity_gain=float(st.plasticity_gain * gain_mult))
    return f


def _run_dev_job(args):
    """Run one developmental configuration and return summary record."""
    tag, seed, spec = args
    t0 = time.time()
    try:
        kind = spec["kind"]
        base = spec["base"]
        delay = float(spec["delay"]) if "delay" in spec else {"typ": 0.0, "clock45": 45.0, "lag45": 45.0, "lagLR45": 45.0,
                 "dose45": 45.0, "splitDT45": 0.0, "dose15": 15.0}.get(base, 0.0)
        cfg = NetworkConfig(**spec.get("cfg", {}))
        env = SensoryEnvironment(N_in=cfg.N_in, n_patterns=cfg.n_patterns, **spec.get("env", {}))
        sched_kw = spec.get("sched", {})
        T = _make_sched(0.0, **sched_kw)
        D = _make_sched(45.0 if base == "splitDT45" else delay, **sched_kw)
        sched = T if base in ("typ", "splitDT45") else D

        if kind == "standard":
            net = Exp71Network(config=cfg, schedule=sched, env=env, seed=seed)
            net.extra = {"theta_at_clip": [], "w_sel": [], "dev_probe_resp": []}
            if base == "typ":
                f = None
            elif base == "clock45":
                f = None
            elif base == "lag45":
                f = _lag_fn_for_sched(T, D)
            elif base == "lagLR45":
                f = _lagLR_fn_for_sched(T, D)
            elif base in ("dose45", "dose15"):
                f = _dose_fn_for_sched(T, D)
            elif base == "splitDT45":
                f = lambda pcw, _T=T, _D=D: replace(_T.state_at(pcw), plasticity_gain=_D.plasticity_gain(pcw))
            else:
                raise KeyError(base)
        elif kind == "cap":
            net, f = H.build(base, seed)
            cap_mv = float(spec["cap_mv"])
            f_prev = f
            f = lambda pcw, _s=net.schedule, _fp=f_prev, _c=cap_mv: (
                lambda st: replace(st, E_gaba=float(min(st.E_gaba, _c)))
            )(_fp(pcw) if _fp is not None else _s.state_at(pcw))
        elif kind == "pre_cap":
            net, f = H.build(base, seed)
            cap_mv = float(spec["cap_mv"])
            max_pcw = float(spec.get("max_pcw", 46.0))
            f_prev = f
            f = lambda pcw, _s=net.schedule, _fp=f_prev, _c=cap_mv, _m=max_pcw: (
                lambda st: replace(st, E_gaba=float(min(st.E_gaba, _c)) if pcw < _m else float(st.E_gaba))
            )(_fp(pcw) if _fp is not None else _s.state_at(pcw))
        elif kind == "temporal_split":
            net = Exp71Network(config=cfg, schedule=T, env=env, seed=seed)
            net.extra = {"theta_at_clip": [], "w_sel": [], "dev_probe_resp": []}
            split_mode = spec["split_mode"]
            if split_mode == "pre_only_clock":
                f = lambda pcw, _T=T, _D=D: _D.state_at(pcw) if pcw < 46.0 else _T.state_at(pcw)
            elif split_mode == "post_only_clock":
                f = lambda pcw, _T=T, _D=D: _T.state_at(pcw) if pcw < 46.0 else _D.state_at(pcw)
            elif split_mode == "pre_only_dose":
                f = lambda pcw, _T=T, _D=D: (
                    replace(_D.state_at(pcw), plasticity_gain=_T.plasticity_gain(pcw)) if pcw < 46.0 else _T.state_at(pcw)
                )
            elif split_mode == "post_only_dose":
                f = lambda pcw, _T=T, _D=D: (
                    _T.state_at(pcw) if pcw < 46.0 else replace(_D.state_at(pcw), plasticity_gain=_T.plasticity_gain(pcw))
                )
            elif split_mode == "post_only_lag":
                lagf = _lag_fn_for_sched(T, D)
                f = lambda pcw, _T=T, _L=lagf: _T.state_at(pcw) if pcw < 46.0 else _L(pcw)
            else:
                raise KeyError(split_mode)
        elif kind == "damped_clamp":
            d_base, f_base, _, _ = H.arm_spec(base)
            sched_c = _make_sched(d_base)
            net = Exp71Network(config=cfg, schedule=sched_c, env=env, seed=seed)
            net.extra = {"theta_at_clip": [], "w_sel": [], "dev_probe_resp": []}
            net.damped_clamp = True
            net.damped_theta_rate = float(spec.get("damped_theta_rate", 0.04))
            net.damped_settle_bouts = int(spec.get("damped_settle_bouts", 40))
            net.clamp_rng = np.random.default_rng([seed, H.DECLARED["clamp_rng_tag"]])
            if "cap_mv" in spec and spec["cap_mv"] is not None:
                cap_mv = float(spec["cap_mv"])
                f = lambda pcw, _s=sched_c, _fb=f_base, _c=cap_mv: (
                    lambda st: replace(st, E_gaba=float(min(st.E_gaba, _c)))
                )(_fb(pcw) if _fb is not None else _s.state_at(pcw))
            else:
                f = f_base
        else:
            raise KeyError(kind)

        if "gain_mult" in spec:
            f = _gain_scale_fn(f, net.schedule, float(spec["gain_mult"]))

        grid = np.asarray(spec.get("grid", GRID), float)
        n_bouts = int(spec.get("n_bouts", N_BOUTS))
        h = net.develop(grid, n_bouts=n_bouts, probe=True, dev_fn=f)
        n_ad = H.DECLARED["n_adult"]
        pre_idx = [i for i, a in enumerate(grid) if a < 46.0]
        pre_rE = [float(h["rateE"][i]) for i in pre_idx]
        pre_rI = [float(h["rateI"][i]) for i in pre_idx]
        adult = {
            "mean_selectivity": float(np.mean(h["mean_selectivity"][-n_ad:])),
            "ei_ratio": float(np.mean(h["ei_ratio"][-n_ad:])),
            "rateE": float(np.mean(h["rateE"][-n_ad:])),
        }
        rec = {
            "tag": tag,
            "seed": int(seed),
            "adult": adult,
            "pre_rateE": pre_rE,
            "pre_rateI": pre_rI,
            "pre_max_rateE": float(max(pre_rE)) if pre_rE else 0.0,
            "pre_min_rateE": float(min(pre_rE)) if pre_rE else 0.0,
            "n_silent_pre_ages": int(sum(1 for x in pre_rE if x < 0.1)),
            "theta_at_clip_pre": [float(net.extra["theta_at_clip"][i]) for i in pre_idx],
            "traj_sel": [float(x) for x in h["mean_selectivity"]],
            "traj_rateE": [float(x) for x in h["rateE"]],
            "wall_s": time.time() - t0,
        }
        return rec
    except Exception:
        return {"tag": tag, "seed": int(seed), "failed": traceback.format_exc(), "wall_s": time.time() - t0}


def summarize_dev_group(by_tag: dict, seeds: list[int], prefix: str, typ_tag: str | None = None,
                        extra_typ_ref: list[float] | None = None):
    """Compute D_clock, F_lag, D_M, pre_rate summaries across seeds."""
    def arr(t, fn):
        return np.array([fn(by_tag[t][s]) for s in seeds], float)

    typ = np.array(extra_typ_ref, float) if extra_typ_ref is not None else arr(f"{prefix}typ", lambda r: r["adult"]["mean_selectivity"])
    out = {}
    for b in ("typ", "clock45", "lag45", "lagLR45", "dose45", "splitDT45"):
        t = f"{prefix}{b}" if (b != "typ" or typ_tag is None) else typ_tag
        if t in by_tag:
            sel = arr(t, lambda r: r["adult"]["mean_selectivity"])
            ei = arr(t, lambda r: r["adult"]["ei_ratio"])
            rE = arr(t, lambda r: r["adult"]["rateE"])
            pre_m = np.mean([by_tag[t][s]["pre_rateE"] for s in seeds], axis=0).tolist()
            n_sil = np.mean([by_tag[t][s]["n_silent_pre_ages"] for s in seeds])
            out[b] = {
                "selectivity": boot(mean_, sel, key=f"{t}_sel"),
                "ei_ratio": boot(mean_, ei, key=f"{t}_ei"),
                "rateE": boot(mean_, rE, key=f"{t}_rE"),
                "pre_rateE_mean": pre_m,
                "n_silent_pre_ages_mean": float(n_sil),
                "pre_max_rateE_mean": float(np.mean([by_tag[t][s]["pre_max_rateE"] for s in seeds])),
            }
    if f"{prefix}clock45" in by_tag:
        clk = arr(f"{prefix}clock45", lambda r: r["adult"]["mean_selectivity"])
        out["deficit_clock45"] = boot(loss_, clk, typ, key=f"{prefix}def_clk")
        if f"{prefix}lag45" in by_tag:
            lag = arr(f"{prefix}lag45", lambda r: r["adult"]["mean_selectivity"])
            out["F_lag45"] = boot(ratio_sums_, typ - lag, typ - clk, key=f"{prefix}F_lag")
            out["R_lag45"] = boot(loss_, lag, typ, key=f"{prefix}R_lag")
        if f"{prefix}lagLR45" in by_tag:
            laglr = arr(f"{prefix}lagLR45", lambda r: r["adult"]["mean_selectivity"])
            out["F_lagLR45"] = boot(ratio_sums_, typ - laglr, typ - clk, key=f"{prefix}F_lagLR")
            out["R_lagLR45"] = boot(loss_, laglr, typ, key=f"{prefix}R_lagLR")
        if f"{prefix}dose45" in by_tag:
            dos = arr(f"{prefix}dose45", lambda r: r["adult"]["mean_selectivity"])
            out["D_M45"] = boot(loss_, dos, typ, key=f"{prefix}D_M")
        if f"{prefix}splitDT45" in by_tag:
            sdt = arr(f"{prefix}splitDT45", lambda r: r["adult"]["mean_selectivity"])
            out["gate_share"] = boot(ratio_sums_, typ - sdt, typ - clk, key=f"{prefix}gate_share")
    return out


# --------------------------------------------------------------------------- #
# Control 1A & 1B
# --------------------------------------------------------------------------- #
def _bistability_diag(seed: int) -> dict:
    """Measure uncapped clock45 slow-threshold (rate=0.008, 120 bouts) prenatal bistability."""
    net, _ = H.build("clock45", seed)
    stdp = net._stdp_dict()
    ages = [a for a in GRID if a < 46.0]
    recs = {}
    for age in ages:
        dev0 = replace(net.schedule.state_at(age), plasticity_gain=0.0)
        tails = []
        for b in range(120):
            stim = net.env.bout(age, net.cfg.dt, net.rng)
            res = run_bout(net.state, stim, dev0, net.bio, stdp, net.cfg.dt, seed=int(net.rng.integers(2**31-1)))
            threshold_homeostasis(net.state, res["spike_counts"], res["dur_s"], target_E=8.0, target_I=15.0, rate=0.008)
            if b >= 110:
                tails.append(float(res["rateE"]))
        recs[str(age)] = {
            "E_gaba": float(dev0.E_gaba),
            "tail_min": float(min(tails)),
            "tail_max": float(max(tails)),
            "tail_mean": float(np.mean(tails)),
            "share_within_25pct": float(np.mean([(6.0 <= x <= 10.0) for x in tails])),
        }
    return recs


def run_control1(seeds: list[int], pool) -> dict:
    jobs = []
    variants_1a = {
        "C1_theta2x_": dict(kind="standard", cfg={"theta_rate": 0.24, "homeo_rate": 0.02}),
        "C1_homeo2x_": dict(kind="standard", cfg={"theta_rate": 0.12, "homeo_rate": 0.04}),
        "C1_sub1x_": dict(kind="standard", cfg={"theta_rate": 0.03, "homeo_rate": 0.005, "prune_base_fraction": 0.001},
                          n_bouts=20, gain_mult=0.25),
        "C1_fast2x_": dict(kind="standard", cfg={"theta_rate": 0.06, "homeo_rate": 0.01, "prune_base_fraction": 0.001},
                           n_bouts=20, gain_mult=0.25),
    }
    for pref, sp in variants_1a.items():
        for b in ("typ", "clock45", "lag45", "dose45"):
            sp_b = dict(sp, base=b)
            for s in seeds:
                jobs.append((f"{pref}{b}", s, sp_b))
    for b in ("typ", "clock45", "lag45", "dose45", "splitDT45"):
        sp_c = dict(kind="damped_clamp", base=b, damped_theta_rate=0.03, damped_settle_bouts=80, cap_mv=-60.0)
        for s in seeds:
            jobs.append((f"C1_clamp_{b}", s, sp_c))

    res = pool.map(_run_dev_job, jobs, chunksize=1)
    fails = [r for r in res if "failed" in r]
    if fails:
        raise RuntimeError(f"Control 1 failed: {fails[0]['failed'][:500]}")
    by_tag = {}
    for r in res:
        by_tag.setdefault(r["tag"], {})[r["seed"]] = r

    # Baseline 1x typ/clock45 from exp70 on same seeds
    exp70 = json.load(open(os.path.join(ROOT, "results", "exp70_declared_tests.json")))
    e70_map = {(r["arm"], r["seed"]): r for r in exp70["records"]}
    s_base_typ = [e70_map[("typ", s)]["adult"]["mean_selectivity"] for s in seeds]
    s_base_clk = [e70_map[("clock45", s)]["adult"]["mean_selectivity"] for s in seeds]

    summary_1a = {pref.rstrip("_"): summarize_dev_group(by_tag, seeds, pref) for pref in variants_1a}
    summary_1b = summarize_dev_group(by_tag, seeds, "C1_clamp_")

    # Check K4 clamp validity: both E and I within +/-25% of targets in >=90% of seed-ages
    clamp_check = {}
    for b in ("typ", "clock45", "lag45", "dose45", "splitDT45"):
        t = f"C1_clamp_{b}"
        rE = np.array([by_tag[t][s]["pre_rateE"] for s in seeds])
        rI = np.array([by_tag[t][s]["pre_rateI"] for s in seeds])
        clip = np.array([by_tag[t][s]["theta_at_clip_pre"] for s in seeds])
        within = (np.abs(rE - 8.0) <= 2.0) & (np.abs(rI - 15.0) <= 3.75)
        clamp_check[b] = {
            "share_within": float(within.mean()),
            "share_within_by_age": within.mean(0).tolist(),
            "max_theta_clip_fraction": float(clip.max()),
            "pre_rateE_mean": rE.mean(0).tolist(),
            "pre_rateI_mean": rI.mean(0).tolist(),
        }
    sel_cl_typ = np.array([by_tag["C1_clamp_typ"][s]["adult"]["mean_selectivity"] for s in seeds])
    sel_cl_clk = np.array([by_tag["C1_clamp_clock45"][s]["adult"]["mean_selectivity"] for s in seeds])
    summary_1b["F_clamp"] = boot(ratio_sums_, sel_cl_typ - sel_cl_clk,
                                 np.array(s_base_typ) - np.array(s_base_clk), key="C1_F_clamp")
    summary_1b["clamp_check"] = clamp_check
    bistab_seeds = seeds[:min(4, len(seeds))]
    bistab_raw = pool.map(_bistability_diag, bistab_seeds, chunksize=1)
    bistab_ages = list(bistab_raw[0].keys())
    summary_1b["uncapped_bistability_slow_theta"] = {
        a: {
            "E_gaba": float(bistab_raw[0][a]["E_gaba"]),
            "mean_tail_min_hz": float(np.mean([r[a]["tail_min"] for r in bistab_raw])),
            "mean_tail_max_hz": float(np.mean([r[a]["tail_max"] for r in bistab_raw])),
            "mean_share_within_25pct": float(np.mean([r[a]["share_within_25pct"] for r in bistab_raw])),
        }
        for a in bistab_ages
    }
    return {"seeds": seeds, "control_1a": summary_1a, "control_1b": summary_1b}


# --------------------------------------------------------------------------- #
# Control 2: True subthreshold caps + temporal split (<46 vs >=46 pcw)
# --------------------------------------------------------------------------- #
def run_control2(seeds: list[int], pool) -> dict:
    jobs = []
    for cap_tag, cap_mv in (("C2_cap585_", -58.5), ("C2_cap650_", -65.0)):
        for b in ("typ", "clock45", "lag45", "dose45"):
            sp = dict(kind="cap", base=b, cap_mv=cap_mv)
            for s in seeds:
                jobs.append((f"{cap_tag}{b}", s, sp))
    for split_mode in ("pre_only_clock", "post_only_clock", "pre_only_dose", "post_only_dose", "post_only_lag"):
        sp = dict(kind="temporal_split", base="typ", delay=45.0, split_mode=split_mode)
        for s in seeds:
            jobs.append((f"C2_split_{split_mode}", s, sp))

    res = pool.map(_run_dev_job, jobs, chunksize=1)
    fails = [r for r in res if "failed" in r]
    if fails:
        raise RuntimeError(f"Control 2 failed: {fails[0]['failed'][:500]}")
    by_tag = {}
    for r in res:
        by_tag.setdefault(r["tag"], {})[r["seed"]] = r

    exp70 = json.load(open(os.path.join(ROOT, "results", "exp70_declared_tests.json")))
    e70_map = {(r["arm"], r["seed"]): r for r in exp70["records"]}
    s_typ = np.array([e70_map[("typ", s)]["adult"]["mean_selectivity"] for s in seeds])
    s_clk = np.array([e70_map[("clock45", s)]["adult"]["mean_selectivity"] for s in seeds])
    s_lag = np.array([e70_map[("lag45", s)]["adult"]["mean_selectivity"] for s in seeds])
    s_dos = np.array([e70_map[("dose45", s)]["adult"]["mean_selectivity"] for s in seeds])

    caps = {}
    for cap_tag in ("C2_cap585_", "C2_cap650_"):
        k = cap_tag.rstrip("_")
        caps[k] = summarize_dev_group(by_tag, seeds, cap_tag)
        c_clk = np.array([by_tag[f"{cap_tag}clock45"][s]["adult"]["mean_selectivity"] for s in seeds])
        c_typ = np.array([by_tag[f"{cap_tag}typ"][s]["adult"]["mean_selectivity"] for s in seeds])
        caps[k]["C_cap_matched_typ"] = boot(ratio_sums_, c_typ - c_clk, s_typ - s_clk, key=f"{k}_Ccap_matched")
        caps[k]["C_cap_unmatched_typ"] = boot(ratio_sums_, s_typ - c_clk, s_typ - s_clk, key=f"{k}_Ccap_raw")

    splits = {}
    for sm in ("pre_only_clock", "post_only_clock", "pre_only_dose", "post_only_dose", "post_only_lag"):
        t = f"C2_split_{sm}"
        arr_s = np.array([by_tag[t][s]["adult"]["mean_selectivity"] for s in seeds])
        arr_ei = np.array([by_tag[t][s]["adult"]["ei_ratio"] for s in seeds])
        pre_m = np.mean([by_tag[t][s]["pre_rateE"] for s in seeds], axis=0).tolist()
        ref = s_dos if "dose" in sm else s_clk
        splits[sm] = {
            "selectivity": boot(mean_, arr_s, key=f"{t}_sel"),
            "ei_ratio": boot(mean_, arr_ei, key=f"{t}_ei"),
            "deficit_vs_typ": boot(loss_, arr_s, s_typ, key=f"{t}_def"),
            "share_of_full_clock45": boot(ratio_sums_, s_typ - arr_s, s_typ - s_clk, key=f"{t}_sh_clk"),
            "share_of_full_dose45": boot(ratio_sums_, s_typ - arr_s, s_typ - s_dos, key=f"{t}_sh_dos"),
            "pre_rateE_mean": pre_m,
            "pre_max_rateE_mean": float(np.mean([by_tag[t][s]["pre_max_rateE"] for s in seeds])),
        }
    return {
        "seeds": seeds,
        "unclamped_ref": {
            "deficit_clock45": boot(loss_, s_clk, s_typ, key="C2_ref_clk"),
            "D_M45": boot(loss_, s_dos, s_typ, key="C2_ref_dos"),
            "R_lag45": boot(loss_, s_lag, s_typ, key="C2_ref_lag"),
        },
        "caps": caps,
        "temporal_splits": splits,
    }


# --------------------------------------------------------------------------- #
# Control 3: Postnatal CP + Early Sensory + dose15 (40 seeds)
# --------------------------------------------------------------------------- #
def run_control3(seeds20: list[int], seeds40: list[int], pool) -> dict:
    jobs = []
    # dose15 across all 40 declared seeds
    sp_d15 = dict(kind="standard", base="dose15", delay=15.0)
    for s in seeds40:
        jobs.append(("dose15", s, sp_d15))

    post_kw = dict(m_open=0.71, k_open=30.0, brake_close_pcw=135.0, k_brake=4.5)
    for b in ("typ", "clock45", "lag45", "dose45"):
        for s in seeds20:
            jobs.append((f"C3_postCP_{b}", s, dict(kind="standard", base=b, sched=post_kw)))
            jobs.append((f"C3_earlyS_{b}", s, dict(kind="standard", base=b, env={"sensory_onset_pcw": 24.0})))

    res = pool.map(_run_dev_job, jobs, chunksize=1)
    fails = [r for r in res if "failed" in r]
    if fails:
        raise RuntimeError(f"Control 3 failed: {fails[0]['failed'][:500]}")
    by_tag = {}
    for r in res:
        by_tag.setdefault(r["tag"], {})[r["seed"]] = r

    exp70 = json.load(open(os.path.join(ROOT, "results", "exp70_declared_tests.json")))
    e70_map = {(r["arm"], r["seed"]): r for r in exp70["records"]}
    s40_typ = np.array([e70_map[("typ", s)]["adult"]["mean_selectivity"] for s in seeds40])
    s40_clk15 = np.array([e70_map[("clock15", s)]["adult"]["mean_selectivity"] for s in seeds40])
    s40_lag15 = np.array([e70_map[("lag15", s)]["adult"]["mean_selectivity"] for s in seeds40])
    s40_d15 = np.array([by_tag["dose15"][s]["adult"]["mean_selectivity"] for s in seeds40])

    # Exact schedule landmarks for C3_postnatal_CP
    T_p, D_p = _make_sched(0.0, **post_kw), _make_sched(45.0, **post_kw)
    onT_p, onD_p = stats_brentq_onset(T_p), stats_brentq_onset(D_p)
    post_sum = summarize_dev_group(by_tag, seeds20, "C3_postCP_")
    post_sum["schedule_landmarks"] = {
        "typical_onset_pcw": onT_p,
        "delayed45_onset_pcw": onD_p,
        "onset_shift_wk": onD_p - onT_p,
        "typical_peak_gain_pcw": float(GRID[np.argmax([T_p.plasticity_gain(a) for a in GRID])]),
        "delayed45_peak_gain_pcw": float(GRID[np.argmax([D_p.plasticity_gain(a) for a in GRID])]),
        "typical_brake_319pcw": float(T_p.brake(319.1)),
        "lag45_brake_319pcw": float(D_p.brake(319.1 - (onD_p - onT_p))),
    }
    early_sum = summarize_dev_group(by_tag, seeds20, "C3_earlyS_")

    return {
        "dose15_40seeds": {
            "selectivity_typ": boot(mean_, s40_typ, key="d15_typ"),
            "selectivity_clock15": boot(mean_, s40_clk15, key="d15_clk"),
            "selectivity_lag15": boot(mean_, s40_lag15, key="d15_lag"),
            "selectivity_dose15": boot(mean_, s40_d15, key="d15_dos"),
            "deficit_clock15": boot(loss_, s40_clk15, s40_typ, key="d15_D"),
            "D_M15": boot(loss_, s40_d15, s40_typ, key="d15_DM"),
            "F15_lag": boot(ratio_sums_, s40_typ - s40_lag15, s40_typ - s40_clk15, key="d15_F"),
            "chloride_share_15": boot(ratio_sums_, s40_typ - s40_d15, s40_typ - s40_clk15, key="d15_ch"),
        },
        "C3_postnatal_CP": post_sum,
        "C3_early_sensory": early_sum,
    }


# --------------------------------------------------------------------------- #
# Control 4: exp53 SVD (K=3,6), W_typ redev ceiling, K16 mechanism, Fourier
# --------------------------------------------------------------------------- #
def _weight_cos(W_a, W_b, mask):
    """Per-cell cosine between two weight matrices restricted to connected mask, mean over cells."""
    dots = np.sum(W_a * W_b * mask, axis=1)
    na = np.linalg.norm(W_a * mask, axis=1) + 1e-12
    nb = np.linalg.norm(W_b * mask, axis=1) + 1e-12
    return float(np.mean(dots / (na * nb)))


def _prep_c4_seed(seed: int) -> dict:
    """Develops typical, delayed, and typ_rd1/2 baselines once per seed for Control 4."""
    cfg = NetworkConfig()
    g = grounding()
    net_t = E50.make_phenotype("typical", seed=seed, grounding=g, config=cfg)
    net_t.develop(GRID, n_bouts=N_BOUTS, probe=True)
    Xhat = E50.unit_patterns(net_t.env)
    feat = net_t.env.pattern_centers
    feat_in = net_t.env.input_features
    R0 = np.zeros((cfg.N_E, cfg.n_patterns))
    tail_typ = [E50.repair_epoch(net_t, "A1_rate_radial", R0, Xhat, 0.0, np.zeros_like(R0), prune=False)
                for _ in range(E50.N_REPAIR_EPOCHS)]
    resp_typ = np.mean([e["resp"] for e in tail_typ[-E50.N_ADULT:]], axis=0)
    sel_typ = float(np.mean([e["selectivity"] for e in tail_typ[-E50.N_ADULT:]]))
    W_typ = net_t.state["W_ff"].copy()
    mask_typ = net_t.state["ff_mask"].copy()
    tot = resp_typ.sum(1, keepdims=True)
    Q_full = resp_typ / np.where(tot > 1e-9, tot, 1.0)
    sel_target = float(np.mean(E50.raw_selectivity(resp_typ, feat)))

    net_a = E50.make_phenotype("asd_kcc2_delay", seed=seed, grounding=g, config=cfg)
    hist_a = net_a.develop(GRID, n_bouts=N_BOUTS, probe=True)
    sel_del = float(np.mean(hist_a["mean_selectivity"][-E50.N_ADULT:]))
    resp_del = np.mean([hist_a["snapshots"][float(p)] for p in GRID[-E50.N_ADULT:]], axis=0)
    sim_del = float(M.map_similarity(resp_del, resp_typ))
    snap = E50.snapshot(net_a)
    denom_sim = max(1.0 - sim_del, 1e-9)
    denom_sel = max(sel_typ - sel_del, 1e-9)
    wcos_del = _weight_cos(snap["state"]["W_ff"], W_typ, mask_typ)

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

    W_rd, resp_rd = [], []
    for k in range(1, 3):
        nt_r = E50.make_phenotype("typical", seed=seed, grounding=g, config=cfg)
        nt_r.rng = np.random.default_rng([seed, 1000 + k])
        nt_r.develop(GRID, n_bouts=N_BOUTS, probe=True)
        R0r = np.zeros((cfg.N_E, cfg.n_patterns))
        tt = [E50.repair_epoch(nt_r, "A1_rate_radial", R0r, Xhat, 0.0, np.zeros_like(R0r), prune=False)
              for _ in range(E50.N_REPAIR_EPOCHS)]
        W_rd.append(nt_r.state["W_ff"].copy())
        resp_rd.append(np.mean([e["resp"] for e in tt[-E50.N_ADULT:]], axis=0))
    wcos_rd_to_typ = float(np.mean([_weight_cos(Wr, W_typ, mask_typ) for Wr in W_rd]))
    wcos_rd1_rd2 = _weight_cos(W_rd[0], W_rd[1], mask_typ)
    r_dev_mean = float(np.mean([M.map_similarity(rr, resp_typ) for rr in resp_rd]))
    r_dev_rd12 = M.map_similarity(resp_rd[0], resp_rd[1])

    return {
        "seed": seed, "Xhat": Xhat, "feat": feat, "feat_in": feat_in, "resp_typ": resp_typ,
        "W_typ": W_typ, "mask_typ": mask_typ, "Q_full": Q_full, "sel_target": sel_target,
        "snap": snap, "sel_typ": sel_typ, "sel_del": sel_del, "sim_del": sim_del,
        "denom_sim": denom_sim, "denom_sel": denom_sel, "wcos_del": wcos_del,
        "wcos_rd_to_typ": wcos_rd_to_typ, "wcos_rd1_rd2": wcos_rd1_rd2,
        "r_dev_mean": r_dev_mean, "r_dev_rd12": r_dev_rd12,
        "ve_sv": [float(x) for x in ve_sv[:10]], "fourier_r2": fourier_r2,
    }


def _run_c4_arm(args) -> tuple[int, str, dict]:
    """Runs a single (seed, rung) repair arm in parallel across workers."""
    b, rung = args
    seed = b["seed"]
    cfg = NetworkConfig()
    net_a = E50.make_phenotype("asd_kcc2_delay", seed=seed, grounding=grounding(), config=cfg)
    E50.restore(net_a, b["snap"])
    Xhat, Q_full, W_typ, mask_typ = b["Xhat"], b["Q_full"], b["W_typ"], b["mask_typ"]
    feat, feat_in, resp_typ = b["feat"], b["feat_in"], b["resp_typ"]
    sim_del, denom_sim = b["sim_del"], b["denom_sim"]
    sel_del, denom_sel = b["sel_del"], b["denom_sel"]
    key = str(rung)

    if rung in ("none", "scalar") or isinstance(rung, int):
        R_trace = np.zeros((cfg.N_E, cfg.n_patterns))
        if rung in ("none", "scalar"):
            arm_n = "A1_rate_radial" if rung == "none" else "A3_structure_matched"
            traj = [E50.repair_epoch(net_a, arm_n, R_trace, Xhat, b["sel_target"], Q_full, prune=False)
                    for _ in range(E50.N_REPAIR_EPOCHS)]
        else:
            Q_K = E53.rank_k_target(Q_full, int(rung))
            traj = [E53.ladder_epoch(net_a, R_trace, Xhat, Q_K) for _ in range(E50.N_REPAIR_EPOCHS)]
        resp_end = np.mean([e["resp"] for e in traj[-E50.N_ADULT:]], axis=0)
        sel_end = float(np.mean([e["selectivity"] for e in traj[-E50.N_ADULT:]]))
        sim_end = float(M.map_similarity(resp_end, resp_typ))
        ws = E50.weight_space_readouts(net_a.state["W_ff"], net_a.state["ff_mask"], feat_in, W_typ)
        res_arm = {
            "K": -1 if isinstance(rung, str) else int(rung),
            "sim_to_typical": sim_end,
            "selectivity_end": sel_end,
            "recovery_identity": (sim_end - sim_del) / denom_sim,
            "recovery_sharpness": (sel_end - sel_del) / denom_sel,
            "w_dir_cos_typ": float(ws["w_dir_cos_typ"]),
            "w_selectivity": float(ws["w_selectivity"]),
            "recovery_wcos_raw": (ws["w_dir_cos_typ"] - b["wcos_del"]) / max(1.0 - b["wcos_del"], 1e-9),
            "recovery_wcos_redev": (ws["w_dir_cos_typ"] - b["wcos_del"]) / max(b["wcos_rd_to_typ"] - b["wcos_del"], 1e-9)
                                   if abs(b["wcos_rd_to_typ"] - b["wcos_del"]) > 1e-6 else None,
        }
        return seed, key, res_arm

    dev_ad = net_a.schedule.state_at(GRID[-1])
    if rung == "K16_low_noise":
        traj_ln = []
        for ep in range(E50.N_REPAIR_EPOCHS):
            W = net_a.state["W_ff"]; mask = net_a.state["ff_mask"].astype(float); stdp = net_a._stdp_dict()
            pr = net_a.probe_map(dev_override=dev_ad, repeats=3)["resp"]
            t_pr = pr.sum(1, keepdims=True)
            p_clean = pr / np.where(t_pr > 1e-9, t_pr, 1.0)
            tv = 0.5 * np.abs(Q_full - p_clean).sum(1)
            for _ in range(N_BOUTS):
                stim = net_a.env.bout(GRID[-1], cfg.dt, net_a.rng)
                res = run_bout(net_a.state, stim, dev_ad, net_a.bio, stdp, cfg.dt, seed=int(net_a.rng.integers(2**31-1)))
                threshold_homeostasis(net_a.state, res["spike_counts"], res["dur_s"],
                                      target_E=cfg.target_rate, target_I=cfg.target_rate_I, rate=cfg.theta_rate)
                Wnorm = np.sqrt((W * W).sum(1, keepdims=True) + 1e-12)
                homeostatic_scale(net_a.state, res["spike_counts"], res["dur_s"],
                                  target_rate=cfg.target_rate, rate=cfg.homeo_rate,
                                  wmax=cfg.wmax_ff, leak=0.0, rng=net_a.rng)
                U = E50.oracle_direction(pr, Q_full, W, mask, Xhat)
                W += (cfg.homeo_rate * E50.XI * tv)[:, None] * Wnorm * U
                np.clip(W, 0.0, cfg.wmax_ff, out=W)
            if ep >= E50.N_REPAIR_EPOCHS - E50.N_ADULT:
                traj_ln.append(net_a.probe_map(dev_override=dev_ad)["resp"])
        resp_ln = np.mean(traj_ln, axis=0)
        ws_ln = E50.weight_space_readouts(net_a.state["W_ff"], net_a.state["ff_mask"], feat_in, W_typ)
        return seed, key, {
            "K": 16,
            "sim_to_typical": M.map_similarity(resp_ln, resp_typ),
            "selectivity_end": float(np.mean(E50.raw_selectivity(resp_ln, feat))),
            "recovery_identity": (M.map_similarity(resp_ln, resp_typ) - sim_del) / denom_sim,
            "w_dir_cos_typ": float(ws_ln["w_dir_cos_typ"]),
            "w_selectivity": float(ws_ln["w_selectivity"]),
        }

    # K16_weight_oracle
    traj_wo = []
    Wt_dir = W_typ * mask_typ; Wt_dir /= (np.linalg.norm(Wt_dir, axis=1, keepdims=True) + 1e-12)
    for ep in range(E50.N_REPAIR_EPOCHS):
        W = net_a.state["W_ff"]; mask = net_a.state["ff_mask"].astype(float); stdp = net_a._stdp_dict()
        for _ in range(N_BOUTS):
            stim = net_a.env.bout(GRID[-1], cfg.dt, net_a.rng)
            res = run_bout(net_a.state, stim, dev_ad, net_a.bio, stdp, cfg.dt, seed=int(net_a.rng.integers(2**31-1)))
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
        if ep >= E50.N_REPAIR_EPOCHS - E50.N_ADULT:
            traj_wo.append(net_a.probe_map(dev_override=dev_ad)["resp"])
    resp_wo = np.mean(traj_wo, axis=0)
    ws_wo = E50.weight_space_readouts(net_a.state["W_ff"], net_a.state["ff_mask"], feat_in, W_typ)
    return seed, key, {
        "K": 16,
        "sim_to_typical": M.map_similarity(resp_wo, resp_typ),
        "selectivity_end": float(np.mean(E50.raw_selectivity(resp_wo, feat))),
        "recovery_identity": (M.map_similarity(resp_wo, resp_typ) - sim_del) / denom_sim,
        "w_dir_cos_typ": float(ws_wo["w_dir_cos_typ"]),
        "w_selectivity": float(ws_wo["w_selectivity"]),
    }


def _fit_curve_models(per_seed: list[dict]) -> dict:
    ks_num = [0, 1, 2, 3, 4, 6, 8, 16]
    xs = np.concatenate([[float(k) for _ in per_seed] for k in ks_num])
    ys = np.concatenate([[s["arms"][str(k)]["recovery_identity"] for s in per_seed] for k in ks_num])
    n = float(len(xs))

    def _aicc(rss, p):
        ll = n * np.log(rss / n)
        return float(ll + 2 * p + (2 * p * (p + 1)) / max(n - p - 1, 1.0))

    # 1. Linear (2 params)
    b1 = np.polyfit(xs, ys, 1)
    rss_lin = float(np.sum((ys - np.polyval(b1, xs)) ** 2))

    # 2. Piecewise hinge at k*=4 (4 params, matching exp54b)
    def hinge(x, b0, b1_, xh, b2):
        return b0 + b1_ * x + b2 * np.maximum(0.0, x - xh)
    best_h = None
    for xh in (2.5, 3.0, 3.5, 4.0, 4.5, 5.0):
        X = np.column_stack([np.ones_like(xs), xs, np.maximum(0.0, xs - xh)])
        coef, *_ = np.linalg.lstsq(X, ys, rcond=None)
        rss = float(np.sum((ys - X @ coef) ** 2))
        if best_h is None or rss < best_h[0]:
            best_h = (rss, xh, coef.tolist())
    rss_hinge = best_h[0]

    # 3. Exponential saturation: y_inf - span * exp(-k / k0) (3 params)
    p_exp, _ = optimize.curve_fit(lambda k, yinf, span, k0: yinf - span * np.exp(-k / np.maximum(k0, 0.1)),
                                  xs, ys, p0=[0.50, 2.5, 2.0], maxfev=10000)
    rss_exp = float(np.sum((ys - (p_exp[0] - p_exp[1] * np.exp(-xs / p_exp[2]))) ** 2))

    # 4. 4-param sigmoidal Hill / logistic from K=0 baseline (4 params): y0 + (yinf - y0)*(k^h)/(k^h + k50^h)
    p_hill, _ = optimize.curve_fit(
        lambda k, y0, yinf, k50, h: y0 + (yinf - y0) * ((np.maximum(k, 0.0) ** h) / (np.maximum(k, 0.0) ** h + np.maximum(k50, 0.01) ** h)),
        xs, ys, p0=[-2.05, 0.46, 1.0, 2.0], bounds=([-3.0, 0.0, 0.05, 0.2], [0.0, 1.5, 16.0, 10.0]), maxfev=20000
    )
    rss_hill = float(np.sum((ys - (p_hill[0] + (p_hill[1] - p_hill[0]) * ((xs ** p_hill[3]) / (xs ** p_hill[3] + p_hill[2] ** p_hill[3])))) ** 2))

    return {
        "n_obs": int(n),
        "linear": {"k_params": 2, "rss": rss_lin, "aicc": _aicc(rss_lin, 2)},
        "hinge_piecewise": {"k_params": 4, "rss": rss_hinge, "hinge_k": best_h[1], "coef": best_h[2], "aicc": _aicc(rss_hinge, 4)},
        "exp_saturation": {"k_params": 3, "rss": rss_exp, "params_yinf_span_k0": p_exp.tolist(), "aicc": _aicc(rss_exp, 3)},
        "hill_saturation": {"k_params": 4, "rss": rss_hill, "params_y0_yinf_k50_h": p_hill.tolist(), "aicc": _aicc(rss_hill, 4)},
    }


def run_control4(pool, seeds: list[int] | None = None) -> dict:
    seeds = list(range(1, 11)) if seeds is None else list(seeds)
    n_s = len(seeds)
    t0 = time.time()
    bundles = pool.map(_prep_c4_seed, seeds, chunksize=1)
    by_seed = {
        b["seed"]: {
            "seed": b["seed"],
            "baselines": {
                "sel_typ": b["sel_typ"], "sel_del": b["sel_del"], "sim_del": b["sim_del"],
                "wcos_del": b["wcos_del"], "wcos_rd_to_typ": b["wcos_rd_to_typ"], "wcos_rd1_rd2": b["wcos_rd1_rd2"],
                "r_dev_to_typ": b["r_dev_mean"], "r_dev_rd12": b["r_dev_rd12"],
            },
            "singular_ve": b["ve_sv"],
            "fourier_r2": b["fourier_r2"],
            "arms": {},
        }
        for b in bundles
    }
    rungs = ["none", "scalar", 0, 1, 2, 3, 4, 6, 8, 16, "K16_low_noise", "K16_weight_oracle"]
    arm_jobs = [(b, r) for b in bundles for r in rungs]
    for s, key, res_arm in pool.map(_run_c4_arm, arm_jobs, chunksize=1):
        by_seed[s]["arms"][key] = res_arm
    per_seed = [by_seed[s] for s in seeds]
    # Cross-check against exp53
    e53 = json.load(open(EXP53_JSON))
    diffs = {}
    for rung in ("none", "scalar", "0", "1", "2", "4", "8", "16"):
        diffs[rung] = float(max(
            abs(s["arms"][rung]["recovery_identity"] - e53["per_seed"][i]["arms"][rung]["recovery_identity"])
            for i, s in enumerate(per_seed)
        ))
    rungs_all = list(per_seed[0]["arms"].keys())
    summary = {}
    for r in rungs_all:
        rec_id = np.array([s["arms"][r]["recovery_identity"] for s in per_seed])
        rec_sh = np.array([s["arms"][r]["recovery_sharpness"] for s in per_seed if "recovery_sharpness" in s["arms"][r]])
        wcos = np.array([s["arms"][r]["w_dir_cos_typ"] for s in per_seed])
        wsel = np.array([s["arms"][r]["w_selectivity"] for s in per_seed])
        sim = np.array([s["arms"][r]["sim_to_typical"] for s in per_seed])
        summary[r] = {
            "recovery_identity_mean": float(rec_id.mean()),
            "recovery_identity_sem": float(rec_id.std(ddof=1) / np.sqrt(n_s)) if n_s > 1 else 0.0,
            "recovery_sharpness_mean": float(rec_sh.mean()) if rec_sh.size else None,
            "sim_to_typical_mean": float(sim.mean()),
            "w_dir_cos_typ_mean": float(wcos.mean()),
            "w_selectivity_mean": float(wsel.mean()),
        }
        if r not in ("none", "K16_low_noise", "K16_weight_oracle") and n_s >= 4:
            summary[r]["vs_none_identity"] = E53.paired_test(
                rec_id, np.array([s["arms"]["none"]["recovery_identity"] for s in per_seed])
            )
    # Weight-space & response-space ceilings across typical redev
    base_keys = list(per_seed[0]["baselines"].keys())
    ceilings = {k: {"mean": float(np.mean([s["baselines"][k] for s in per_seed])),
                    "sem": float(np.std([s["baselines"][k] for s in per_seed], ddof=1) / np.sqrt(n_s)) if n_s > 1 else 0.0}
                for k in base_keys}
    # Cumulative SV and mean Fourier variance
    sv_mean = np.mean([s["singular_ve"] for s in per_seed], axis=0).tolist()
    fourier_mean = {}
    for sv_idx in ("1", "2", "3", "4", "5", "6"):
        fourier_mean[sv_idx] = {f"m{m}": float(np.mean([s["fourier_r2"][sv_idx][f"m{m}"] for s in per_seed]))
                                for m in range(1, 5)}
    curve_fits = _fit_curve_models(per_seed)
    return {
        "seeds": seeds,
        "exp53_cross_check_max_abs_diff": diffs,
        "ceilings": ceilings,
        "singular_ve_mean": sv_mean,
        "fourier_r2_mean": fourier_mean,
        "curve_fits": curve_fits,
        "summary": summary,
        "per_seed": per_seed,
    }


# --------------------------------------------------------------------------- #
# Control 5: Decoding Stress Tests
# --------------------------------------------------------------------------- #
def _single_trials_custom(net, f, seed: int, name: str, trials_per_stim: int,
                          frame_ms: float, peak_rate_hz: float, stream_tag: int):
    n = copy.deepcopy(net)
    rng = np.random.default_rng([seed, H.arm_code(name), 1000 + stream_tag])
    order = rng.permutation(np.repeat(np.arange(n.env.n_patterns), trials_per_stim))
    stim = {
        "stim_frames": np.stack([n.env._bump(n.env.pattern_centers[p], peak_rate_hz) for p in order]),
        "frame_steps": int(round(frame_ms / n.cfg.dt)),
        "pattern_of_frame": np.arange(order.size),
        "n_patterns": int(order.size),
    }
    dev0 = replace(f(500.0) if f is not None else n.schedule.state_at(500.0), plasticity_gain=0.0)
    n.reset_state()
    res = run_bout(n.state, stim, dev0, n.bio, n._stdp_dict(), n.cfg.dt, seed=int(rng.integers(2**31 - 1)))
    return res["resp"].T.astype(float), order.astype(int)


def _afferent_trials_custom(env: SensoryEnvironment, dt: float, seed: int, trials_per_stim: int,
                            frame_ms: float, peak_rate_hz: float, stream_tag: int):
    rng = np.random.default_rng([seed, stream_tag])
    order = rng.permutation(np.repeat(np.arange(env.n_patterns), trials_per_stim))
    steps = int(round(frame_ms / dt))
    rates = np.stack([env._bump(env.pattern_centers[p], peak_rate_hz) for p in order])
    p = np.clip(rates * dt / 1000.0, 0.0, 1.0)
    X = rng.binomial(steps, p).astype(float)
    return X, order.astype(int)


def _decode_cv(X, y, seed: int):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=seed)
    return float(cross_val_score(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"), X, y, cv=cv).mean())


def _adjacent_two_way(X, y, seed: int) -> float:
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=seed)
    accs = []
    for k in range(16):
        k2 = (k + 1) % 16
        m = (y == k) | (y == k2)
        yk = (y[m] == k2).astype(int)
        accs.append(float(cross_val_score(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
                                          X[m], yk, cv=cv).mean()))
    return float(np.mean(accs))


def _c5_seed_job(args):
    seed, = args
    t0 = time.time()
    rng_sub = np.random.default_rng([seed, 7105])
    out = {"seed": int(seed), "std": {}, "Nin64": {}, "smallE": {}}

    # 1. Standard N_E=400, N_in=32 across {typ, clock45, lag45, dose45}
    for base in ("typ", "clock45", "lag45", "dose45"):
        net, f = H.build(base, seed)
        net.develop(GRID, n_bouts=N_BOUTS, probe=False, dev_fn=f)
        X55, y55 = _single_trials_custom(net, f, seed, base, 60, 50.0, 55.0, 1)
        X110, y110 = _single_trials_custom(net, f, seed, base, 60, 50.0, 110.0, 2)
        X100m, y100m = _single_trials_custom(net, f, seed, base, 40, 100.0, 55.0, 3)
        X200_20, y200_20 = _single_trials_custom(net, f, seed, base, 30, 200.0, 20.0, 4)
        X25, y25 = _single_trials_custom(net, f, seed, base, 40, 50.0, 25.0, 5)
        clf_c = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(X55, y55)
        sub = {}
        for nc in (16, 32, 64, 128, 400):
            if nc == 400:
                sub[str(nc)] = _decode_cv(X55, y55, seed)
            else:
                vals = [_decode_cv(X55[:, rng_sub.choice(400, size=nc, replace=False)], y55, seed) for _ in range(5)]
                sub[str(nc)] = float(np.mean(vals))
        out["std"][base] = {
            "acc_50ms_55hz": sub["400"],
            "subsample_50ms_55hz": sub,
            "acc_50ms_110hz": _decode_cv(X110, y110, seed),
            "acc_100ms_55hz": _decode_cv(X100m, y100m, seed),
            "acc_200ms_20hz": _decode_cv(X200_20, y200_20, seed),
            "acc_contrast_55to25": float(clf_c.score(X25, y25)),
            "acc_2way_adjacent_55hz": _adjacent_two_way(X55, y55, seed),
        }
        if base == "typ":
            Xa110, ya110 = _afferent_trials_custom(net.env, net.cfg.dt, seed, 60, 50.0, 110.0, 91)
            Xa200, ya200 = _afferent_trials_custom(net.env, net.cfg.dt, seed, 30, 200.0, 20.0, 92)
            out["input_ceiling_110hz_50ms"] = _decode_cv(Xa110, ya110, seed)
            out["input_ceiling_20hz_200ms"] = _decode_cv(Xa200, ya200, seed)

    # 2. C5_Nin64 (N_in=64, p_ff=0.25, ff_to_gI_frac=0.10 -> 16 afferents/cell preserved)
    T = _make_sched(0.0); D = _make_sched(45.0)
    for base in ("typ", "clock45", "lag45", "dose45"):
        cfg = NetworkConfig(N_in=64, p_ff=0.25, ff_to_gI_frac=0.10)
        sched = T if base == "typ" else D
        f = {"typ": None, "clock45": None, "lag45": _lag_fn_for_sched(T, D), "dose45": _dose_fn_for_sched(T, D)}[base]
        net = Exp71Network(config=cfg, schedule=sched, env=SensoryEnvironment(N_in=64), seed=seed)
        net.develop(GRID, n_bouts=N_BOUTS, probe=False, dev_fn=f)
        X55, y55 = _single_trials_custom(net, f, seed, f"Nin64_{base}", 60, 50.0, 55.0, 11)
        X110, y110 = _single_trials_custom(net, f, seed, f"Nin64_{base}", 60, 50.0, 110.0, 12)
        out["Nin64"][base] = {
            "acc_50ms_55hz": _decode_cv(X55, y55, seed),
            "acc_50ms_110hz": _decode_cv(X110, y110, seed),
        }
        if base == "typ":
            Xa64_55, ya64_55 = _afferent_trials_custom(net.env, net.cfg.dt, seed, 60, 50.0, 55.0, 93)
            Xa64_110, ya64_110 = _afferent_trials_custom(net.env, net.cfg.dt, seed, 60, 50.0, 110.0, 94)
            out["Nin64_input_55hz"] = _decode_cv(Xa64_55, ya64_55, seed)
            out["Nin64_input_110hz"] = _decode_cv(Xa64_110, ya64_110, seed)

    # 3. C5_smallE (N_E=100, N_I=25, epsilon=0.48 -> 4x less cortical expansion)
    for base in ("typ", "clock45"):
        cfg = NetworkConfig(N_E=100, N_I=25, epsilon=0.48)
        sched = T if base == "typ" else D
        net = Exp71Network(config=cfg, schedule=sched, env=SensoryEnvironment(N_in=32), seed=seed)
        net.develop(GRID, n_bouts=N_BOUTS, probe=False, dev_fn=None)
        X55, y55 = _single_trials_custom(net, None, seed, f"smallE_{base}", 60, 50.0, 55.0, 21)
        X110, y110 = _single_trials_custom(net, None, seed, f"smallE_{base}", 60, 50.0, 110.0, 22)
        out["smallE"][base] = {
            "acc_50ms_55hz": _decode_cv(X55, y55, seed),
            "acc_50ms_110hz": _decode_cv(X110, y110, seed),
        }

    out["wall_s"] = time.time() - t0
    return out


def run_control5(seeds: list[int], pool) -> dict:
    per_seed = pool.map(_c5_seed_job, [(s,) for s in seeds], chunksize=1)
    chance = 1.0 / 16.0
    summary = {"seeds": seeds, "std": {}, "Nin64": {}, "smallE": {}, "ceilings": {}}
    for k in ("input_ceiling_110hz_50ms", "input_ceiling_20hz_200ms", "Nin64_input_55hz", "Nin64_input_110hz"):
        summary["ceilings"][k] = boot(mean_, np.array([r[k] for r in per_seed]), key=f"c5_{k}")
    for cond, bases in (("std", ("typ", "clock45", "lag45", "dose45")),
                        ("Nin64", ("typ", "clock45", "lag45", "dose45")),
                        ("smallE", ("typ", "clock45"))):
        metrics = list(per_seed[0][cond]["typ"].keys())
        for m in metrics:
            if m == "subsample_50ms_55hz":
                summary[cond][m] = {}
                for nc in ("16", "32", "64", "128", "400"):
                    vals_t = np.array([r[cond]["typ"][m][nc] for r in per_seed])
                    vals_c = np.array([r[cond]["clock45"][m][nc] for r in per_seed])
                    summary[cond][m][nc] = {
                        "typ": boot(mean_, vals_t, key=f"c5_sub_{nc}_t"),
                        "clock45": boot(mean_, vals_c, key=f"c5_sub_{nc}_c"),
                        "delta": boot(ratio_sums_, vals_t - vals_c, vals_t - chance, key=f"c5_sub_{nc}_d"),
                    }
                continue
            summary[cond][m] = {}
            t_arr = np.array([r[cond]["typ"][m] for r in per_seed])
            for b in bases:
                b_arr = np.array([r[cond][b][m] for r in per_seed])
                summary[cond][m][b] = boot(mean_, b_arr, key=f"c5_{cond}_{m}_{b}")
                if b != "typ":
                    base_c = 0.5 if m == "acc_2way_adjacent_55hz" else chance
                    summary[cond][m][f"delta_{b}"] = boot(
                        ratio_sums_, t_arr - b_arr, t_arr - base_c, key=f"c5_{cond}_{m}_d_{b}"
                    )
    summary["per_seed"] = per_seed
    return summary


# --------------------------------------------------------------------------- #
# Round 2 Revision Controls & Diagnostics
# --------------------------------------------------------------------------- #
def _postcp_schedule_diagnostics(grid: np.ndarray, post_kw: dict) -> dict:
    T_p, D_p = _make_sched(0.0, **post_kw), _make_sched(45.0, **post_kw)
    onT_p, onD_p = stats_brentq_onset(T_p), stats_brentq_onset(D_p)
    shift_p = onD_p - onT_p
    ratio_p = onT_p / onD_p
    lag_fn = _lag_fn_for_sched(T_p, D_p)
    lagLR_fn = _lagLR_fn_for_sched(T_p, D_p)
    dose_fn = _dose_fn_for_sched(T_p, D_p)

    g = np.asarray(grid, float)
    g_typ = float(np.sum([T_p.plasticity_gain(a) for a in g]))
    g_clk = float(np.sum([D_p.plasticity_gain(a) for a in g]))
    g_lag = float(np.sum([lag_fn(a).plasticity_gain for a in g]))
    g_lr = float(np.sum([lagLR_fn(a).plasticity_gain for a in g]))
    g_dos = float(np.sum([dose_fn(a).plasticity_gain for a in g]))
    close_typ = float(post_kw["brake_close_pcw"])
    close_lag = close_typ + shift_p
    close_lr = close_typ / ratio_p
    return {
        "n_ages": int(len(g)),
        "n_pre_ages_lt46": int(np.sum(g < 46.0)),
        "typical_onset_pcw": float(onT_p),
        "delayed45_onset_pcw": float(onD_p),
        "onset_shift_wk": float(shift_p),
        "logratio_scale": float(ratio_p),
        "typical_close_pcw": close_typ,
        "lag45_additive_close_pcw": float(close_lag),
        "lagLR45_close_pcw": float(close_lr),
        "typical_log_width": float(np.log(close_typ / onT_p)),
        "lag45_additive_log_width": float(np.log(close_lag / onD_p)),
        "lagLR45_log_width": float(np.log(close_lr / onD_p)),
        "n_ages_in_typ_window": int(np.sum((g >= onT_p) & (g <= close_typ))),
        "n_ages_in_lag45_window": int(np.sum((g >= onD_p) & (g <= close_lag))),
        "n_ages_in_lagLR45_window": int(np.sum((g >= onD_p) & (g <= close_lr))),
        "summed_plasticity_gain": {
            "typ": g_typ, "clock45": g_clk, "lag45": g_lag, "lagLR45": g_lr, "dose45": g_dos,
        },
        "summed_gain_ratio_to_typ": {
            "clock45": g_clk / g_typ, "lag45": g_lag / g_typ, "lagLR45": g_lr / g_typ, "dose45": g_dos / g_typ,
        },
        "lagLR45_brake_319pcw": float(D_p.brake(319.1 * ratio_p)),
        "lagLR45_brake_500pcw": float(D_p.brake(500.0 * ratio_p)),
    }


def run_round2_control3_dissection(seeds20: list[int], pool, smoke: bool = False,
                                   control3_ref: dict | None = None) -> dict:
    post_kw = dict(m_open=0.71, k_open=30.0, brake_close_pcw=135.0, k_brake=4.5)
    grid_dense = np.array([float(a) for a in GRID if a < 46.0] + list(np.arange(46.0, 246.0, 4.0)) + [319.1, 399.5, 500.0], float)
    n_bouts_dense = 1 if smoke else N_BOUTS

    jobs = []
    for b in ("typ", "clock45", "lag45", "lagLR45"):
        for s in seeds20:
            jobs.append((f"C3_postCP_{b}", s, dict(kind="standard", base=b, sched=post_kw, n_bouts=1 if smoke else N_BOUTS)))
    for b in ("typ", "clock45", "lag45", "lagLR45", "dose45"):
        for s in seeds20:
            jobs.append((f"C3_postCP_dense_{b}", s, dict(kind="standard", base=b, sched=post_kw,
                                                           grid=grid_dense.tolist(), n_bouts=n_bouts_dense)))

    res = pool.map(_run_dev_job, jobs, chunksize=1)
    fails = [r for r in res if "failed" in r]
    if fails:
        raise RuntimeError(f"Round2 Control 3 dissection failed: {fails[0]['failed'][:500]}")
    by_tag = {}
    for r in res:
        by_tag.setdefault(r["tag"], {})[r["seed"]] = r

    std_sum = summarize_dev_group(by_tag, seeds20, "C3_postCP_")
    std_sum["schedule_diagnostics"] = _postcp_schedule_diagnostics(GRID, post_kw)
    std_sum["per_seed_adult_selectivity"] = {
        b: [float(by_tag[f"C3_postCP_{b}"][s]["adult"]["mean_selectivity"]) for s in seeds20]
        for b in ("typ", "clock45", "lag45", "lagLR45")
    }
    if control3_ref and "C3_postnatal_CP" in control3_ref and not smoke:
        ref_p = control3_ref["C3_postnatal_CP"]
        std_sum["max_abs_diff_vs_control3"] = {
            k: float(abs(std_sum[k]["point"] - ref_p[k]["point"]))
            for k in ("deficit_clock45", "F_lag45", "R_lag45")
        }

    dense_sum = summarize_dev_group(by_tag, seeds20, "C3_postCP_dense_")
    dense_sum["n_bouts_per_age"] = int(n_bouts_dense)
    dense_sum["grid_pcw"] = [float(x) for x in grid_dense]
    dense_sum["schedule_diagnostics"] = _postcp_schedule_diagnostics(grid_dense, post_kw)
    dense_sum["per_seed_adult_selectivity"] = {
        b: [float(by_tag[f"C3_postCP_dense_{b}"][s]["adult"]["mean_selectivity"]) for s in seeds20]
        for b in ("typ", "clock45", "lag45", "lagLR45", "dose45")
    }
    return {
        "seeds": seeds20,
        "C3_postCP_lagLR45_std_grid": std_sum,
        "C3_postCP_dense": dense_sum,
    }


def _clamp_compliance_check(by_tag: dict, seeds: list[int], prefix: str, bases: tuple[str, ...]) -> dict:
    clamp_check = {}
    for b in bases:
        t = f"{prefix}{b}"
        rE = np.array([by_tag[t][s]["pre_rateE"] for s in seeds], float)
        rI = np.array([by_tag[t][s]["pre_rateI"] for s in seeds], float)
        clip = np.array([by_tag[t][s]["theta_at_clip_pre"] for s in seeds], float)
        within_E = np.abs(rE - 8.0) <= 2.0
        within_I = np.abs(rI - 15.0) <= 3.75
        within = within_E & within_I
        clamp_check[b] = {
            "share_within": float(within.mean()),
            "share_within_E": float(within_E.mean()),
            "share_within_I": float(within_I.mean()),
            "share_within_by_age": within.mean(0).tolist(),
            "max_theta_clip_fraction": float(clip.max()),
            "pre_rateE_mean": rE.mean(0).tolist(),
            "pre_rateI_mean": rI.mean(0).tolist(),
            "pre_rateE_min_across_seed_ages": float(rE.min()),
            "pre_rateE_max_across_seed_ages": float(rE.max()),
            "passes_90pct_bar": bool(within.mean() >= 0.90),
        }
    return clamp_check


def run_round2_control1_decomp(seeds20: list[int], pool, smoke: bool = False,
                               control1_ref: dict | None = None) -> dict:
    settle_b = 2 if smoke else 80
    n_bouts_run = 1 if smoke else N_BOUTS
    nocap_bases = ("typ", "clock45", "lag45", "dose45", "splitDT45")
    jobs = []
    for b in nocap_bases:
        for s in seeds20:
            jobs.append((f"C1_clamp_nocap_{b}", s, dict(
                kind="damped_clamp", base=b, damped_theta_rate=0.02, damped_settle_bouts=settle_b,
                cap_mv=None, n_bouts=n_bouts_run,
            )))
    for b in ("typ", "clock45", "dose45"):
        for s in seeds20:
            jobs.append((f"C1_pre_cap60_only_{b}", s, dict(
                kind="pre_cap", base=b, cap_mv=-60.0, max_pcw=46.0, n_bouts=n_bouts_run,
            )))
            jobs.append((f"C1_all_cap60_only_{b}", s, dict(
                kind="cap", base=b, cap_mv=-60.0, n_bouts=n_bouts_run,
            )))

    res = pool.map(_run_dev_job, jobs, chunksize=1)
    fails = [r for r in res if "failed" in r]
    if fails:
        raise RuntimeError(f"Round2 Control 1 decomp failed: {fails[0]['failed'][:500]}")
    by_tag = {}
    for r in res:
        by_tag.setdefault(r["tag"], {})[r["seed"]] = r

    exp70 = json.load(open(os.path.join(ROOT, "results", "exp70_declared_tests.json")))
    e70_map = {(r["arm"], r["seed"]): r for r in exp70["records"]}
    s_base_typ = np.array([e70_map[("typ", s)]["adult"]["mean_selectivity"] for s in seeds20], float)
    s_base_clk = np.array([e70_map[("clock45", s)]["adult"]["mean_selectivity"] for s in seeds20], float)
    s_base_dos = np.array([e70_map[("dose45", s)]["adult"]["mean_selectivity"] for s in seeds20], float)

    sum_nocap = summarize_dev_group(by_tag, seeds20, "C1_clamp_nocap_")
    sel_nc_typ = np.array([by_tag["C1_clamp_nocap_typ"][s]["adult"]["mean_selectivity"] for s in seeds20], float)
    sel_nc_clk = np.array([by_tag["C1_clamp_nocap_clock45"][s]["adult"]["mean_selectivity"] for s in seeds20], float)
    sum_nocap["F_clamp"] = boot(ratio_sums_, sel_nc_typ - sel_nc_clk, s_base_typ - s_base_clk, key="R2_C1_nocap_F_clamp")
    sum_nocap["clamp_check"] = _clamp_compliance_check(by_tag, seeds20, "C1_clamp_nocap_", nocap_bases)

    def _cap_block(pref: str, key_tag: str) -> dict:
        s_out = summarize_dev_group(by_tag, seeds20, pref)
        c_typ = np.array([by_tag[f"{pref}typ"][s]["adult"]["mean_selectivity"] for s in seeds20], float)
        c_clk = np.array([by_tag[f"{pref}clock45"][s]["adult"]["mean_selectivity"] for s in seeds20], float)
        c_dos = np.array([by_tag[f"{pref}dose45"][s]["adult"]["mean_selectivity"] for s in seeds20], float)
        s_out["C_cap_matched_typ"] = boot(ratio_sums_, c_typ - c_clk, s_base_typ - s_base_clk, key=f"{key_tag}_Ccap_m")
        s_out["C_cap_unmatched_typ"] = boot(ratio_sums_, s_base_typ - c_clk, s_base_typ - s_base_clk, key=f"{key_tag}_Ccap_u")
        s_out["D_M45_unclamped_ref"] = boot(loss_, s_base_dos, s_base_typ, key=f"{key_tag}_DM_ref")
        s_out["D_M45_reduction_vs_unclamped"] = boot(
            lambda du, tu, dc, tc: (1.0 - du.mean(1) / tu.mean(1)) - (1.0 - dc.mean(1) / tc.mean(1)),
            s_base_dos, s_base_typ, c_dos, c_typ, key=f"{key_tag}_DM_red",
        )
        if control1_ref and "control_1b" in control1_ref:
            dm_1b = float(control1_ref["control_1b"]["D_M45"]["point"])
            dm_u = float(s_out["D_M45_unclamped_ref"]["point"])
            dm_c = float(s_out["D_M45"]["point"])
            s_out["control1b_D_M45_ref"] = dm_1b
            s_out["reduction_share_of_control1b"] = float((dm_u - dm_c) / max(dm_u - dm_1b, 1e-12))
        return s_out

    return {
        "seeds": seeds20,
        "C1_clamp_nocap": sum_nocap,
        "C1_pre_cap60_only": _cap_block("C1_pre_cap60_only_", "R2_pre60"),
        "C1_all_cap60_only": _cap_block("C1_all_cap60_only_", "R2_all60"),
    }


def _fit_single_seed_models(x: np.ndarray, y: np.ndarray) -> dict:
    n = float(len(x))
    tss = float(np.sum((y - y.mean()) ** 2))

    def _aicc(rss: float, k_eff: int) -> float | None:
        if n - k_eff - 1 <= 0:
            return None
        rss_safe = max(float(rss), 1e-15)
        return float(n * np.log(rss_safe / n) + 2.0 * k_eff + (2.0 * k_eff * (k_eff + 1.0)) / (n - k_eff - 1.0))

    def _bic(rss: float, k_eff: int) -> float:
        rss_safe = max(float(rss), 1e-15)
        return float(n * np.log(rss_safe / n) + k_eff * np.log(n))

    def _pack(name: str, k_params: int, rss: float, extra: dict) -> dict:
        rss_f = float(rss)
        out = {
            "k_params": int(k_params),
            "rss": rss_f,
            "rmse": float(np.sqrt(rss_f / n)),
            "r2": float(1.0 - rss_f / max(tss, 1e-15)),
            "aicc_k_params": _aicc(rss_f, k_params),
            "aicc_k_plus1": _aicc(rss_f, k_params + 1),
            "bic_k_params": _bic(rss_f, k_params),
            "bic_k_plus1": _bic(rss_f, k_params + 1),
        }
        out.update(extra)
        return out

    # 1. Linear (2 params)
    b1 = np.polyfit(x, y, 1)
    rss_lin = float(np.sum((y - np.polyval(b1, x)) ** 2))

    # 2. Piecewise hinge (4 params: b0, b1, xh, b2) matching exp71 candidate knots
    best_h = None
    for xh in (2.5, 3.0, 3.5, 4.0, 4.5, 5.0):
        X = np.column_stack([np.ones_like(x), x, np.maximum(0.0, x - xh)])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        rss = float(np.sum((y - X @ coef) ** 2))
        if best_h is None or rss < best_h[0]:
            best_h = (rss, float(xh), [float(v) for v in coef])

    # 2b. Continuous-grid hinge check across [0.5, 12.0]
    best_hc = None
    for xh in np.linspace(0.5, 12.0, 231):
        X = np.column_stack([np.ones_like(x), x, np.maximum(0.0, x - xh)])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        rss = float(np.sum((y - X @ coef) ** 2))
        if best_hc is None or rss < best_hc[0]:
            best_hc = (rss, float(xh), [float(v) for v in coef])

    # 3. Exponential saturation (3 params)
    p_exp, _ = optimize.curve_fit(
        lambda k, yinf, span, k0: yinf - span * np.exp(-k / np.maximum(k0, 0.05)),
        x, y, p0=[0.48, 2.5, 1.3], bounds=([-1.0, 0.0, 0.05], [2.0, 10.0, 20.0]), maxfev=30000,
    )
    rss_exp = float(np.sum((y - (p_exp[0] - p_exp[1] * np.exp(-x / p_exp[2]))) ** 2))

    # 4. 4-param Hill saturation (4 params)
    p_hill, _ = optimize.curve_fit(
        lambda k, y0, yinf, k50, h: y0 + (yinf - y0) * ((np.maximum(k, 0.0) ** h) / (np.maximum(k, 0.0) ** h + np.maximum(k50, 0.01) ** h)),
        x, y, p0=[-2.05, 0.48, 1.0, 2.2], bounds=([-3.5, -0.5, 0.05, 0.2], [0.5, 1.5, 16.0, 12.0]), maxfev=50000,
    )
    pred_hill = p_hill[0] + (p_hill[1] - p_hill[0]) * ((x ** p_hill[3]) / (x ** p_hill[3] + p_hill[2] ** p_hill[3]))
    rss_hill = float(np.sum((y - pred_hill) ** 2))

    return {
        "linear": _pack("linear", 2, rss_lin, {"coef": [float(v) for v in b1]}),
        "hinge_piecewise": _pack("hinge_piecewise", 4, best_h[0], {"hinge_k": best_h[1], "coef": best_h[2]}),
        "hinge_continuous": _pack("hinge_continuous", 4, best_hc[0], {"hinge_k": best_hc[1], "coef": best_hc[2]}),
        "exp_saturation": _pack("exp_saturation", 3, rss_exp, {"params_yinf_span_k0": [float(v) for v in p_exp]}),
        "hill_saturation": _pack("hill_saturation", 4, rss_hill, {"params_y0_yinf_k50_h": [float(v) for v in p_hill]}),
    }


def _loo_predict_model(name: str, x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray) -> float:
    if name == "linear":
        return float(np.polyval(np.polyfit(x_tr, y_tr, 1), x_te)[0])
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
        return float(coef[0] + coef[1] * x_te[0] + coef[2] * max(0.0, float(x_te[0]) - xh))
    if name == "exp_saturation":
        p, _ = optimize.curve_fit(
            lambda k, yinf, span, k0: yinf - span * np.exp(-k / np.maximum(k0, 0.05)),
            x_tr, y_tr, p0=[0.48, 2.5, 1.3], bounds=([-1.0, 0.0, 0.05], [2.0, 10.0, 20.0]), maxfev=30000,
        )
        return float(p[0] - p[1] * np.exp(-x_te[0] / p[2]))
    if name == "hill_saturation":
        p, _ = optimize.curve_fit(
            lambda k, y0, yinf, k50, h: y0 + (yinf - y0) * ((np.maximum(k, 0.0) ** h) / (np.maximum(k, 0.0) ** h + np.maximum(k50, 0.01) ** h)),
            x_tr, y_tr, p0=[-2.05, 0.48, 1.0, 2.2], bounds=([-3.5, -0.5, 0.05, 0.2], [0.5, 1.5, 16.0, 12.0]), maxfev=50000,
        )
        return float(p[0] + (p[1] - p[0]) * ((max(float(x_te[0]), 0.0) ** p[3]) / (max(float(x_te[0]), 0.0) ** p[3] + p[2] ** p[3])))
    raise KeyError(name)


def run_round2_control4_per_seed_aicc(per_seed: list[dict]) -> dict:
    ks = np.array([0, 1, 2, 3, 4, 6, 8, 16], float)
    models = ("linear", "hinge_piecewise", "hinge_continuous", "exp_saturation", "hill_saturation")
    metrics = ("rss", "rmse", "r2", "aicc_k_params", "aicc_k_plus1", "bic_k_params", "bic_k_plus1", "loo8_rmse", "loo_int6_rmse")

    seed_records = []
    for s in per_seed:
        y = np.array([s["arms"][str(int(k))]["recovery_identity"] for k in ks], float)
        fits = _fit_single_seed_models(ks, y)
        for m in models:
            sq_errs = []
            for i in range(len(ks)):
                mask = np.arange(len(ks)) != i
                pred = _loo_predict_model(m, ks[mask], y[mask], ks[i:i + 1])
                sq_errs.append((float(y[i]) - pred) ** 2)
            fits[m]["loo8_rmse"] = float(np.sqrt(np.mean(sq_errs)))
            fits[m]["loo_int6_rmse"] = float(np.sqrt(np.mean(sq_errs[1:-1])))
        seed_records.append({"seed": int(s["seed"]), "models": fits})

    n_s = len(seed_records)
    summary = {}
    for m in models:
        summary[m] = {"k_params": int(seed_records[0]["models"][m]["k_params"])}
        for met in metrics:
            vals = np.array([r["models"][m][met] for r in seed_records], float)
            summary[m][met] = {
                "mean": float(vals.mean()),
                "sd": float(vals.std(ddof=1)) if n_s > 1 else 0.0,
                "sem": float(vals.std(ddof=1) / np.sqrt(n_s)) if n_s > 1 else 0.0,
                "median": float(np.median(vals)),
                "min": float(vals.min()),
                "max": float(vals.max()),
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
        for met in metrics:
            a = np.array([r["models"][m1][met] for r in seed_records], float)
            b = np.array([r["models"][m2][met] for r in seed_records], float)
            diff = a - b
            higher_better = (met == "r2")
            n_wins = int(np.sum(diff > 0)) if higher_better else int(np.sum(diff < 0))
            if n_s >= 2:
                t_stat, t_p = stats.ttest_rel(a, b)
                try:
                    w_stat, w_p = stats.wilcoxon(a, b)
                except ValueError:
                    w_stat, w_p = float("nan"), float("nan")
            else:
                t_stat, t_p, w_stat, w_p = float("nan"), float("nan"), float("nan"), float("nan")
            paired[pkey][met] = {
                "mean_diff": float(diff.mean()),
                "sem_diff": float(diff.std(ddof=1) / np.sqrt(n_s)) if n_s > 1 else 0.0,
                "n_first_better": n_wins,
                "n_seeds": int(n_s),
                "paired_t": float(t_stat) if np.isfinite(t_stat) else None,
                "paired_t_p": float(t_p) if np.isfinite(t_p) else None,
                "wilcoxon_W": float(w_stat) if np.isfinite(w_stat) else None,
                "wilcoxon_p": float(w_p) if np.isfinite(w_p) else None,
            }

    return {
        "n_seeds": int(n_s),
        "n_rungs_per_seed": int(len(ks)),
        "ks": [int(k) for k in ks],
        "summary": summary,
        "paired_comparisons": paired,
        "per_seed": seed_records,
    }


def run_round2_fig5_ratios(seeds20: list[int], pool=None, control1_ref: dict | None = None,
                           run_c1_sims: bool = True, smoke: bool = False) -> dict:
    exp70 = json.load(open(os.path.join(ROOT, "results", "exp70_declared_tests.json")))
    seeds40 = list(exp70["seeds"])
    e70_map = {(r["arm"], r["seed"]): r for r in exp70["records"]}

    exp70x = json.load(open(os.path.join(ROOT, "results", "exp70x_additions.json")))
    e70x_map = {(r["arm"], r["seed"]): r for r in exp70x["records"]}

    def _ratio_pair(rmap: dict, arm: str, ref: str, seeds: list[int], key_tag: str, source: str) -> dict:
        rE_a = np.array([rmap[(arm, s)]["adult"]["rateE"] for s in seeds], float)
        rE_b = np.array([rmap[(ref, s)]["adult"]["rateE"] for s in seeds], float)
        ei_a = np.array([rmap[(arm, s)]["adult"]["ei_ratio"] for s in seeds], float)
        ei_b = np.array([rmap[(ref, s)]["adult"]["ei_ratio"] for s in seeds], float)
        return {
            "arm": arm,
            "ref": ref,
            "source": source,
            "rateE_ratio": boot(ratio_sums_, rE_a, rE_b, key=f"r2_fig5_{key_tag}_rE"),
            "ei_ratio_ratio": boot(ratio_sums_, ei_a, ei_b, key=f"r2_fig5_{key_tag}_ei"),
        }

    out = {
        "lag45": _ratio_pair(e70_map, "lag45", "typ", seeds40, "lag45", "exp70_declared_tests.json"),
        "lagLR45": _ratio_pair(e70_map, "lagLR45", "typ", seeds40, "lagLR45", "exp70_declared_tests.json"),
        "lagKM45": _ratio_pair(e70_map, "lagKM45", "typ", seeds40, "lagKM45", "exp70_declared_tests.json"),
        "A4": _ratio_pair(e70x_map, "H_clock", "H_typ", seeds40, "A4_H_clock", "exp70x_additions.json"),
        "A4_H_lag": _ratio_pair(e70x_map, "H_lag", "H_typ", seeds40, "A4_H_lag", "exp70x_additions.json"),
        "N5": _ratio_pair(e70_map, "clock45", "typ", seeds40, "N5_clock45", "exp70_declared_tests.json"),
    }

    if run_c1_sims and pool is not None:
        settle_b = 2 if smoke else 80
        n_bouts_cl = 1 if smoke else N_BOUTS
        n_bouts_f2 = 2 if smoke else 20
        jobs = []
        for b in ("typ", "clock45"):
            sp_f2 = dict(kind="standard", base=b, cfg={"theta_rate": 0.06, "homeo_rate": 0.01, "prune_base_fraction": 0.001},
                         n_bouts=n_bouts_f2, gain_mult=0.25)
            sp_cl = dict(kind="damped_clamp", base=b, damped_theta_rate=0.03, damped_settle_bouts=settle_b,
                         cap_mv=-60.0, n_bouts=n_bouts_cl)
            for s in seeds20:
                jobs.append((f"C1_fast2x_{b}", s, sp_f2))
                jobs.append((f"C1_clamp_{b}", s, sp_cl))
        res = pool.map(_run_dev_job, jobs, chunksize=1)
        fails = [r for r in res if "failed" in r]
        if fails:
            raise RuntimeError(f"Round2 fig5 Control 1 sims failed: {fails[0]['failed'][:500]}")
        c1_map = {(r["tag"], r["seed"]): r for r in res}

        out["C1_fast2x"] = _ratio_pair(c1_map, "C1_fast2x_clock45", "C1_fast2x_typ", seeds20, "C1_fast2x", "control1_recomputed_seeds20")
        out["C1_clamp"] = _ratio_pair(c1_map, "C1_clamp_clock45", "C1_clamp_typ", seeds20, "C1_clamp", "control1_recomputed_seeds20")

        if control1_ref and not smoke:
            ref_f2 = control1_ref["control_1a"]["C1_fast2x"]
            ref_cl = control1_ref["control_1b"]
            checks_diff = {}
            for arm_b in ("typ", "clock45"):
                for field, ref_key in (("rateE", "rateE"), ("ei_ratio", "ei_ratio"), ("mean_selectivity", "selectivity")):
                    v_f2 = float(np.mean([c1_map[(f"C1_fast2x_{arm_b}", s)]["adult"][field] for s in seeds20]))
                    v_cl = float(np.mean([c1_map[(f"C1_clamp_{arm_b}", s)]["adult"][field] for s in seeds20]))
                    checks_diff[f"C1_fast2x_{arm_b}_{field}"] = abs(v_f2 - float(ref_f2[arm_b][ref_key]["point"]))
                    checks_diff[f"C1_clamp_{arm_b}_{field}"] = abs(v_cl - float(ref_cl[arm_b][ref_key]["point"]))
            out["control1_bit_identity_max_abs_diff"] = float(max(checks_diff.values()))
            out["control1_bit_identity_diffs"] = checks_diff
    return out


def run_round3(seeds20: list[int], pool, smoke: bool = False) -> dict:
    """Dense postnatal sampling check: C3_postCP_dense with 0.5x STDP step size (A_plus=0.0075, A_minus=0.00825)
    to test whether uniform dense postnatal sampling preserves Control 3 reversibility when integrated
    typical STDP exposure matches the sparse GRID (~10.27 vs 9.63) rather than doubling (~20.54)."""
    t0 = time.time()
    post_kw = dict(m_open=0.71, k_open=30.0, brake_close_pcw=135.0, k_brake=4.5)
    grid_dense = np.array([float(a) for a in GRID if a < 46.0] + list(np.arange(46.0, 246.0, 4.0)) + [319.1, 399.5, 500.0], float)
    n_bouts_dense = 1 if smoke else N_BOUTS
    stdp_cfg = {"A_plus": 0.0075, "A_minus": 0.00825}

    jobs = []
    for b in ("typ", "clock45", "lag45", "lagLR45", "dose45"):
        for s in seeds20:
            jobs.append((f"C3_postCP_dense_05x_{b}", s, dict(
                kind="standard", base=b, sched=post_kw, cfg=stdp_cfg,
                grid=grid_dense.tolist(), n_bouts=n_bouts_dense,
            )))

    res = pool.map(_run_dev_job, jobs, chunksize=1)
    fails = [r for r in res if "failed" in r]
    if fails:
        raise RuntimeError(f"Round3 C3_postCP_dense 0.5x STDP failed: {fails[0]['failed'][:500]}")
    by_tag = {}
    for r in res:
        by_tag.setdefault(r["tag"], {})[r["seed"]] = r

    out = summarize_dev_group(by_tag, seeds20, "C3_postCP_dense_05x_")
    out["stdp_scale"] = 0.5
    out["cfg"] = stdp_cfg
    out["n_bouts_per_age"] = int(n_bouts_dense)
    out["grid_description"] = "7 baseline prenatal (<46 pcw) + 50 uniform 4-wk postnatal (46-242 pcw) + 3 adult (319.1, 399.5, 500.0 pcw)"
    out["grid_pcw"] = [float(x) for x in grid_dense]
    out["schedule_diagnostics"] = _postcp_schedule_diagnostics(grid_dense, post_kw)
    out["effective_summed_plasticity_dose"] = {
        k: float(v * 0.5) for k, v in out["schedule_diagnostics"]["summed_plasticity_gain"].items()
    }
    out["per_seed_adult_selectivity"] = {
        b: [float(by_tag[f"C3_postCP_dense_05x_{b}"][s]["adult"]["mean_selectivity"]) for s in seeds20]
        for b in ("typ", "clock45", "lag45", "lagLR45", "dose45")
    }
    out["wall_s"] = float(time.time() - t0)
    return {"mode": "smoke" if smoke else "full", "seeds": seeds20, "C3_postCP_dense_stdp05x": out, "wall_s": out["wall_s"]}


def run_round2(seeds20: list[int], pool, existing: dict, smoke: bool = False, static_only: bool = False) -> dict:
    t0 = time.time()
    c1_ref = existing.get("control1")
    c3_ref = existing.get("control3")
    c4_ref = existing.get("control4")
    if (c1_ref is None or c3_ref is None or c4_ref is None) and os.path.exists(OUT_JSON):
        disk_ref = json.load(open(OUT_JSON))
        c1_ref = c1_ref or disk_ref.get("control1")
        c3_ref = c3_ref or disk_ref.get("control3")
        c4_ref = c4_ref or disk_ref.get("control4")

    out = {"mode": "static_only" if static_only else ("smoke" if smoke else "full")}
    if c4_ref and "per_seed" in c4_ref:
        print("[exp71-round2] Computing Control 4 per-seed paired AICc/LOO across 10 seeds...")
        out["control4_per_seed_aicc"] = run_round2_control4_per_seed_aicc(c4_ref["per_seed"])

    if not static_only:
        print("[exp71-round2] Running Control 3 log-ratio & dense-grid dissection...")
        out["control3_dissection"] = run_round2_control3_dissection(seeds20, pool, smoke=smoke, control3_ref=c3_ref)
        print("[exp71-round2] Running Control 1B uncapped clamp & -60 mV decomposition...")
        out["control1_decomp"] = run_round2_control1_decomp(seeds20, pool, smoke=smoke, control1_ref=c1_ref)

    print("[exp71-round2] Extracting & bootstrapping Fig. 5d adult ratios...")
    out["fig5_ratios"] = run_round2_fig5_ratios(
        seeds20, pool=pool, control1_ref=c1_ref, run_c1_sims=(not static_only), smoke=smoke,
    )
    out["wall_s"] = float(time.time() - t0)
    return out


# --------------------------------------------------------------------------- #
# Sanity checks & CLI
# --------------------------------------------------------------------------- #
def checks() -> bool:
    print("[exp71] Running pre-flight checks on C1 damped clamp (cap=-60.0 mV, seed 1) & C3 postnatal landmarks...")
    r_typ = _run_dev_job(("check_cl_typ", 1, dict(kind="damped_clamp", base="typ", damped_theta_rate=0.03, damped_settle_bouts=80, cap_mv=-60.0)))
    r_clk = _run_dev_job(("check_cl_clk", 1, dict(kind="damped_clamp", base="clock45", damped_theta_rate=0.03, damped_settle_bouts=80, cap_mv=-60.0)))
    w_typ = [(abs(e - 8.0) <= 2.0 and abs(i - 15.0) <= 3.75) for e, i in zip(r_typ["pre_rateE"], r_typ["pre_rateI"])]
    w_clk = [(abs(e - 8.0) <= 2.0 and abs(i - 15.0) <= 3.75) for e, i in zip(r_clk["pre_rateE"], r_clk["pre_rateI"])]
    print(f"  C1_clamp seed=1 typ within={sum(w_typ)}/7 preE={[round(x,2) for x in r_typ['pre_rateE']]} preI={[round(x,2) for x in r_typ['pre_rateI']]}")
    print(f"  C1_clamp seed=1 clk within={sum(w_clk)}/7 preE={[round(x,2) for x in r_clk['pre_rateE']]} preI={[round(x,2) for x in r_clk['pre_rateI']]}")
    ok = (sum(w_typ) >= 6 and sum(w_clk) >= 6)
    T_p, D_p = _make_sched(0.0, m_open=0.71, k_open=30.0, brake_close_pcw=135.0, k_brake=4.5), _make_sched(45.0, m_open=0.71, k_open=30.0, brake_close_pcw=135.0, k_brake=4.5)
    onT, onD = stats_brentq_onset(T_p), stats_brentq_onset(D_p)
    ok &= (onT > 46.0 and onD > onT and T_p.brake(319.1) < 0.02)
    print(f"  C3_postnatal_CP onset typ={onT:.2f}, del45={onD:.2f}, brake@319={T_p.brake(319.1):.4f} -> {'PASS' if ok else 'FAIL'}")
    return bool(ok)


def _sanitize_json(obj):
    import math
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    return obj


def _atomic_dump(obj, path: str):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(_sanitize_json(obj), fh, indent=2, allow_nan=False)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checks", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--control", default="all", choices=["1", "2", "3", "4", "5", "45", "245", "13", "round2", "round2_static", "round3", "all"])
    ap.add_argument("--workers", type=int, default=N_WORKERS_DEFAULT)
    args = ap.parse_args()

    if args.checks:
        sys.exit(0 if checks() else 1)

    t0 = time.time()
    os.makedirs(RAW_DIR, exist_ok=True)
    out_path = "/tmp/exp71_smoke.json" if args.smoke else OUT_JSON
    existing = json.load(open(out_path)) if os.path.exists(out_path) else {"experiment": "exp71_revision_controls"}

    seeds20 = declared_seeds(20)
    seeds40 = declared_seeds(40)
    seeds10 = list(range(1, 11))
    if args.smoke:
        seeds20 = seeds20[:2]
        seeds40 = seeds40[:2]
        seeds10 = seeds10[:2]

    if args.control == "round2_static":
        print("[exp71] Running Round 2 static JSON diagnostics (Control 4 per-seed AICc + archived Fig. 5d ratios)...")
        existing["round2"] = run_round2(seeds20, None, existing, smoke=args.smoke, static_only=True)
        _atomic_dump(existing, out_path)
        print(f"[exp71] ROUND 2 STATIC SAVED -> {out_path} in {existing['round2']['wall_s']:.2f}s")
        return

    with mp.get_context("fork").Pool(args.workers) as pool:
        if args.control in ("1", "13", "all"):
            print("[exp71] Running Control 1 (V1b decoupling + damped K4 clamp)...")
            existing["control1"] = run_control1(seeds20, pool)
            _atomic_dump(existing, out_path)
        if args.control in ("2", "245", "all"):
            print("[exp71] Running Control 2 (subthreshold -58.5/-65.0 caps + temporal split)...")
            existing["control2"] = run_control2(seeds20, pool)
            _atomic_dump(existing, out_path)
        if args.control in ("3", "13", "all"):
            print("[exp71] Running Control 3 (postnatal CP + early sensory + dose15 40 seeds)...")
            existing["control3"] = run_control3(seeds20, seeds40, pool)
            _atomic_dump(existing, out_path)
        if args.control in ("4", "45", "245", "all"):
            print("[exp71] Running Control 4 (exp53 K=3,6 + W_typ ceiling + K16 diagnostics)...")
            existing["control4"] = run_control4(pool, seeds10)
            _atomic_dump(existing, out_path)
        if args.control in ("5", "45", "245", "all"):
            print("[exp71] Running Control 5 (K3 decoding ceiling stress tests)...")
            existing["control5"] = run_control5(seeds20, pool)
            _atomic_dump(existing, out_path)
        if args.control == "round2":
            print("[exp71] Running Round 2 revision controls & diagnostics (stored under 'round2' only)...")
            existing["round2"] = run_round2(seeds20, pool, existing, smoke=args.smoke, static_only=False)
            _atomic_dump(existing, out_path)
            print(f"[exp71] ROUND 2 SAVED -> {out_path} in {existing['round2']['wall_s']:.1f}s")
            return
        if args.control == "round3":
            print("[exp71] Running Round 3 Control 3 dense-grid 0.5x STDP check (stored under 'round3' only)...")
            existing["round3"] = run_round3(seeds20, pool, smoke=args.smoke)
            _atomic_dump(existing, out_path)
            print(f"[exp71] ROUND 3 SAVED -> {out_path} in {existing['round3']['wall_s']:.1f}s")
            return

    existing["total_wall_s"] = time.time() - t0
    _atomic_dump(existing, out_path)
    print(f"[exp71] ALL REQUESTED CONTROLS SAVED -> {out_path} in {existing['total_wall_s']:.1f}s")


if __name__ == "__main__":
    main()
