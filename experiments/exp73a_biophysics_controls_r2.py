#!/usr/bin/env python3
"""Experiment 73a -- Extended Biophysics Diagnostics & Controls.

Non-destructive follow-up to exp72a testing three additional biophysical controls:
  1. r2_iso_diagnostic (20 seeds):
       Measures 46-pcw entry state (weights, thresholds, alive E->E, rates,
       E/I, selectivity) AND runs causal 46-pcw state-swap counterfactuals
       (W_ff, theta, rec_w) between post_only_dose and full dose45 under
       12.27 Hz isotropic prenatal noise (both GRID and GRID_UNIF) to diagnose
       why prenatal delay rescues the postnatal-only deficit.
  2. r2_stp_inh (20 seeds):
       Extends Tsodyks-Markram STP to I->E / I->I GABAergic synapses
       (U_inh=0.35, tau_inh=300 ms, r_ref_I=15 Hz) alongside E->E and aff->E
       under 20-substepped 2x homeostasis, plus the 20-seed no-STP 20-bout
       baseline (noSTP_20bout_fast2x).
  3. r2_nkcc1 (20 seeds):
       Single-factor SLC12A2 (NKCC1) controls with (a) prenatal-mean-matched
       flat NKCC1 (n0 = mean(g.nkcc1(GRID[:7])) = 0.37039) and (b) empirical
       rising BrainSpan SLC12A2 (n(pcw) = 0.30 + 0.40 * early_norm(pcw)).

Usage:
  python3 experiments/exp73a_biophysics_controls_r2.py --checks
  python3 experiments/exp73a_biophysics_controls_r2.py --smoke --workers 4
  python3 experiments/exp73a_biophysics_controls_r2.py --part all --workers 20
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
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from _common import GRID, N_BOUTS, grounding
from gabaswitch import metrics as M
from gabaswitch.network import DevelopmentalNetwork, NetworkConfig
from gabaswitch.neuron import BiophysConfig, run_bout
from gabaswitch.plasticity import (alive_ee_count, homeostatic_scale,
                                   structural_prune, threshold_homeostasis)
from gabaswitch.stimuli import SensoryEnvironment
from gabaswitch.utils import HAVE_NUMBA, minmax, seed_numba
import exp70_declared_tests as H
import exp72a_biophysics_controls as E72A

OUT_JSON = os.path.join(ROOT, "results", "exp73a_biophysics_controls_r2.json")
BOOT_SEED = 20261202
N_WORKERS_DEFAULT = 20

ISO_ARMS = (
    "typ", "clock45", "dose45",
    "pre_only_clock", "pre_only_dose",
    "post_only_clock", "post_only_dose",
)
SWAP_MODES = ("none", "Wff", "theta", "rec", "Wff_rec", "all")
STP_ARMS = ("typ", "clock45", "lag45", "dose45")
NK_ARMS = ("typ", "clock45", "lag45", "dose45")


def boot(stat, *cols, key: str) -> dict:
    return E72A.boot(stat, *cols, key=f"73a_{key}")


# --------------------------------------------------------------------------- #
# Part 2 kernel: _run_bout_stp_ei (adds inhibitory I->E/I->I STP)
# --------------------------------------------------------------------------- #
def _run_bout_stp_ei(N_E, N_I, N_in,
                     W_ff, ff_mask,
                     rec_indptr, rec_targets, rec_w, rec_src_exc,
                     stim_frames, frame_steps, pattern_of_frame,
                     V, gE, gI, ref, apre_in, apost, theta,
                     x_rec, x_ff, x_inh,
                     C, gL, EL, E_exc, E_gaba, V_th, V_reset,
                     ref_E, ref_I, decay_ampa, decay_gaba,
                     I_bg_E, I_bg_I, sigma_bg,
                     gaba_scale, exc_rec_gain, ff_to_gI_frac,
                     U_rec, decay_rec, scale_rec,
                     U_ff, decay_ff, scale_ff, depress_ei,
                     U_inh, decay_inh, scale_inh,
                     eta, A_plus, A_minus, decay_pre, decay_post, wmax_ff,
                     D_steps, dt, n_steps, n_patterns):
    """Exact replica of exp72a._run_bout_stp with added I->E / I->I inhibitory STP.

    Bit-identical to gabaswitch.neuron._run_bout at U_rec=U_ff=U_inh=0, and
    bit-identical to exp72a._run_bout_stp when U_inh=0.
    """
    N = N_E + N_I
    ring = np.zeros((D_steps, N), dtype=np.uint8)
    ring_x = np.ones((D_steps, N_E), dtype=np.float64)
    ring_x_I = np.ones((D_steps, N_I), dtype=np.float64)

    resp = np.zeros((N_E, n_patterns))
    popE = np.zeros(n_steps)
    popI = np.zeros(n_steps)
    gE_sum_E = 0.0
    gI_sum_E = 0.0
    spike_counts = np.zeros(N, dtype=np.int64)

    for k in range(n_steps):
        slot = k % D_steps
        frame = k // frame_steps
        if frame >= stim_frames.shape[0]:
            frame = stim_frames.shape[0] - 1
        pat = pattern_of_frame[frame]

        # (1) deliver recurrent spikes emitted D_steps ago
        for j in range(N):
            if ring[slot, j]:
                if rec_src_exc[j]:
                    if U_rec > 0.0:
                        eff_rec = scale_rec * ring_x[slot, j]
                        eff_ei = eff_rec if depress_ei != 0 else 1.0
                        for e in range(rec_indptr[j], rec_indptr[j + 1]):
                            tgt = rec_targets[e]
                            if tgt < N_E:
                                gE[tgt] += rec_w[e] * exc_rec_gain * eff_rec
                            else:
                                gE[tgt] += rec_w[e] * exc_rec_gain * eff_ei
                    else:
                        for e in range(rec_indptr[j], rec_indptr[j + 1]):
                            gE[rec_targets[e]] += rec_w[e] * exc_rec_gain
                else:
                    if U_inh > 0.0:
                        eff_inh = scale_inh * ring_x_I[slot, j - N_E]
                        for e in range(rec_indptr[j], rec_indptr[j + 1]):
                            gI[rec_targets[e]] += rec_w[e] * gaba_scale * eff_inh
                    else:
                        for e in range(rec_indptr[j], rec_indptr[j + 1]):
                            gI[rec_targets[e]] += rec_w[e] * gaba_scale
                ring[slot, j] = 0

        # (2) feedforward input spikes -> deliver conductance + STDP LTD
        for jj in range(N_in):
            rate = stim_frames[frame, jj]
            if rate > 0.0 and np.random.random() < rate * dt / 1000.0:
                apre_in[jj] += 1.0
                if U_ff > 0.0:
                    eff_ff = scale_ff * x_ff[jj]
                    x_ff[jj] *= (1.0 - U_ff)
                    for i in range(N_E):
                        if ff_mask[i, jj] == 0:
                            continue
                        gE[i] += W_ff[i, jj] * eff_ff
                        w = W_ff[i, jj] - eta * A_minus * apost[i]
                        if w < 0.0:
                            w = 0.0
                        W_ff[i, jj] = w
                    if ff_to_gI_frac > 0.0:
                        eff_ff_i = eff_ff if depress_ei != 0 else 1.0
                        for i in range(N_E, N):
                            gE[i] += ff_to_gI_frac * eff_ff_i
                else:
                    for i in range(N_E):
                        if ff_mask[i, jj] == 0:
                            continue
                        gE[i] += W_ff[i, jj]
                        w = W_ff[i, jj] - eta * A_minus * apost[i]
                        if w < 0.0:
                            w = 0.0
                        W_ff[i, jj] = w
                    if ff_to_gI_frac > 0.0:
                        for i in range(N_E, N):
                            gE[i] += ff_to_gI_frac

        # (3) membrane update + spike detection
        nE = 0
        nI = 0
        for i in range(N):
            is_E = i < N_E
            if is_E:
                gE_sum_E += gE[i]
                gI_sum_E += gI[i]
            if ref[i] > 0:
                ref[i] -= 1
                V[i] = V_reset
                continue
            I_bg = I_bg_E if is_E else I_bg_I
            noise = sigma_bg * np.sqrt(dt) * np.random.standard_normal()
            I_syn = (gL * (EL - V[i]) + gE[i] * (E_exc - V[i])
                     + gI[i] * (E_gaba - V[i]) + I_bg)
            V[i] += I_syn * dt / C + noise / C
            if V[i] >= V_th + theta[i]:
                V[i] = V_reset
                ref[i] = ref_E if is_E else ref_I
                ring[slot, i] = 1
                spike_counts[i] += 1
                if is_E:
                    nE += 1
                    if U_rec > 0.0:
                        ring_x[slot, i] = x_rec[i]
                        x_rec[i] *= (1.0 - U_rec)
                    apost[i] += 1.0
                    resp[i, pat] += 1.0
                    for jj in range(N_in):
                        if ff_mask[i, jj] == 0:
                            continue
                        w = W_ff[i, jj] + eta * A_plus * apre_in[jj]
                        if w > wmax_ff:
                            w = wmax_ff
                        W_ff[i, jj] = w
                else:
                    nI += 1
                    if U_inh > 0.0:
                        ii = i - N_E
                        ring_x_I[slot, ii] = x_inh[ii]
                        x_inh[ii] *= (1.0 - U_inh)

        # (4) decay conductances, STDP traces, and recover STP vesicle resources
        for i in range(N):
            gE[i] *= decay_ampa
            gI[i] *= decay_gaba
        for jj in range(N_in):
            apre_in[jj] *= decay_pre
        for i in range(N_E):
            apost[i] *= decay_post
        if U_rec > 0.0:
            for i in range(N_E):
                x_rec[i] = 1.0 - (1.0 - x_rec[i]) * decay_rec
        if U_ff > 0.0:
            for jj in range(N_in):
                x_ff[jj] = 1.0 - (1.0 - x_ff[jj]) * decay_ff
        if U_inh > 0.0:
            for ii in range(N_I):
                x_inh[ii] = 1.0 - (1.0 - x_inh[ii]) * decay_inh

        popE[k] = nE
        popI[k] = nI

    denomE = n_steps * N_E
    mean_gE_E = gE_sum_E / denomE
    mean_gI_E = gI_sum_E / denomE
    return resp, spike_counts, popE, popI, mean_gE_E, mean_gI_E


if HAVE_NUMBA:  # pragma: no cover
    import numba
    _run_bout_stp_ei = numba.njit(_run_bout_stp_ei, cache=True, fastmath=True)


def run_bout_stp_ei(net_state, stim, dev_state, bio: BiophysConfig,
                    stdp, dt: float, stp_cfg: dict, seed=None):
    """Wrapper around _run_bout_stp_ei with E and I Tsodyks-Markram STP."""
    if seed is not None:
        seed_numba(int(seed))
        np.random.seed(int(seed) % (2 ** 31 - 1))

    N_E = net_state["N_E"]
    N_I = net_state["N_I"]
    N_in = net_state["N_in"]
    stim_frames = np.ascontiguousarray(stim["stim_frames"], dtype=np.float64)
    frame_steps = int(stim["frame_steps"])
    pattern_of_frame = np.ascontiguousarray(stim["pattern_of_frame"], dtype=np.int64)
    n_patterns = int(stim["n_patterns"])
    n_steps = int(stim_frames.shape[0] * frame_steps)

    U_rec = float(stp_cfg.get("U_rec", 0.0))
    tau_rec = float(stp_cfg.get("tau_rec", 300.0))
    r_ref_E = float(stp_cfg.get("r_ref_E", 8.0))
    U_ff = float(stp_cfg.get("U_ff", 0.0))
    tau_ff = float(stp_cfg.get("tau_ff", 300.0))
    r_ref_ff = float(stp_cfg.get("r_ref_ff", 17.786))
    depress_ei = int(bool(stp_cfg.get("depress_ei", False)))
    U_inh = float(stp_cfg.get("U_inh", 0.0))
    tau_inh = float(stp_cfg.get("tau_inh", 300.0))
    r_ref_I = float(stp_cfg.get("r_ref_I", 15.0))

    x_ss_rec = E72A.stp_steady_state(U_rec, tau_rec, r_ref_E)
    x_ss_ff = E72A.stp_steady_state(U_ff, tau_ff, r_ref_ff)
    x_ss_inh = E72A.stp_steady_state(U_inh, tau_inh, r_ref_I)
    scale_rec = 1.0 / x_ss_rec if U_rec > 0.0 else 1.0
    scale_ff = 1.0 / x_ss_ff if U_ff > 0.0 else 1.0
    scale_inh = 1.0 / x_ss_inh if U_inh > 0.0 else 1.0
    decay_rec = float(np.exp(-dt / tau_rec)) if (U_rec > 0.0 and tau_rec > 0.0) else 1.0
    decay_ff = float(np.exp(-dt / tau_ff)) if (U_ff > 0.0 and tau_ff > 0.0) else 1.0
    decay_inh = float(np.exp(-dt / tau_inh)) if (U_inh > 0.0 and tau_inh > 0.0) else 1.0

    if net_state.get("x_rec") is None:
        net_state["x_rec"] = np.full(N_E, x_ss_rec, dtype=np.float64)
    if net_state.get("x_ff") is None:
        net_state["x_ff"] = np.full(N_in, x_ss_ff, dtype=np.float64)
    if net_state.get("x_inh") is None:
        net_state["x_inh"] = np.full(N_I, x_ss_inh, dtype=np.float64)

    ref_E = int(round(bio.tau_ref_E / dt))
    ref_I = int(round(bio.tau_ref_I / dt))
    decay_ampa = float(np.exp(-dt / bio.tau_ampa))
    decay_gaba = float(np.exp(-dt / bio.tau_gaba))
    decay_pre = float(np.exp(-dt / stdp["tau_pre"]))
    decay_post = float(np.exp(-dt / stdp["tau_post"]))
    D_steps = max(1, int(round(bio.delay / dt)))

    resp, spike_counts, popE, popI, mean_gE_E, mean_gI_E = _run_bout_stp_ei(
        N_E, N_I, N_in,
        net_state["W_ff"], net_state["ff_mask"],
        net_state["rec_indptr"], net_state["rec_targets"],
        net_state["rec_w"], net_state["rec_src_exc"],
        stim_frames, frame_steps, pattern_of_frame,
        net_state["V"], net_state["gE"], net_state["gI"], net_state["ref"],
        net_state["apre_in"], net_state["apost"], net_state["theta"],
        net_state["x_rec"], net_state["x_ff"], net_state["x_inh"],
        bio.C, bio.gL, bio.EL, bio.E_exc, float(dev_state.E_gaba),
        bio.V_th, bio.V_reset, ref_E, ref_I, decay_ampa, decay_gaba,
        bio.I_bg_E, bio.I_bg_I, bio.sigma_bg,
        float(dev_state.gaba_syn_scale), float(dev_state.exc_recurrent_gain),
        float(stdp["ff_to_gI_frac"]),
        U_rec, decay_rec, scale_rec,
        U_ff, decay_ff, scale_ff, depress_ei,
        U_inh, decay_inh, scale_inh,
        float(dev_state.plasticity_gain), float(stdp["A_plus"]),
        float(stdp["A_minus"]), decay_pre, decay_post, float(stdp["wmax_ff"]),
        D_steps, dt, n_steps, n_patterns,
    )

    dur_s = n_steps * dt / 1000.0
    rateE = float(spike_counts[:N_E].sum() / N_E / dur_s)
    rateI = float(spike_counts[N_E:].sum() / N_I / dur_s)
    return {
        "resp": resp, "spike_counts": spike_counts,
        "popE": popE, "popI": popI,
        "rateE": rateE, "rateI": rateI,
        "mean_gE_E": mean_gE_E, "mean_gI_E": mean_gI_E,
        "dur_s": dur_s, "fs": 1000.0 / dt,
    }


class BiophysicalNetworkEI(E72A.BiophysicalNetwork):
    """BiophysicalNetwork supporting inhibitory STP alongside E->E and aff->E STP."""

    def reset_state(self):
        super().reset_state()
        if self.stp_cfg is not None:
            U_inh = float(self.stp_cfg.get("U_inh", 0.0))
            tau_inh = float(self.stp_cfg.get("tau_inh", 300.0))
            r_ref_I = float(self.stp_cfg.get("r_ref_I", 15.0))
            self.state["x_inh"] = np.full(
                self.cfg.N_I, E72A.stp_steady_state(U_inh, tau_inh, r_ref_I), dtype=np.float64
            )

    def _exec_bout(self, stim, dev, stdp, seed: int):
        if self.stp_cfg is not None:
            return run_bout_stp_ei(self.state, stim, dev, self.bio, stdp, self.cfg.dt, self.stp_cfg, seed=seed)
        return run_bout(self.state, stim, dev, self.bio, stdp, self.cfg.dt, seed=seed)

    def probe_map(self, pcw=None, repeats: int = 3, dev_override=None):
        c = self.cfg
        if dev_override is not None:
            dev = dev_override
        elif pcw is not None:
            dev = self.schedule.state_at(pcw)
        else:
            dev = self.schedule.state_at(300.0)
        dev = replace(dev, plasticity_gain=0.0)
        stim = self.env.probe(c.dt, repeats=repeats, rng=self.rng)
        save_keys = ["V", "gE", "gI", "ref", "apre_in", "apost"]
        if self.stp_cfg is not None:
            save_keys.extend(["x_rec", "x_ff", "x_inh"])
        saved = {k: self.state[k].copy() for k in save_keys}
        self.reset_state()
        res = self._exec_bout(stim, dev, self._stdp_dict(), seed=int(self.rng.integers(2 ** 31 - 1)))
        for k, v in saved.items():
            self.state[k] = v
        resp = res["resp"]
        feat = self.env.pattern_centers
        return {
            "resp": resp,
            "mean_selectivity": M.mean_selectivity(resp, feat),
            "responsive_fraction": M.responsive_fraction(resp),
            "map_smoothness": M.map_smoothness(resp, self.positions, feature_deg=feat),
            "rateE": res["rateE"],
            "rateI": res["rateI"],
            "ei_ratio": M.ei_conductance_ratio(res["mean_gE_E"], res["mean_gI_E"]),
        }


# --------------------------------------------------------------------------- #
# Part 1: Isotropic prenatal noise rescue mechanism & 46-pcw swaps
# --------------------------------------------------------------------------- #
def _extract_state_metrics(net: DevelopmentalNetwork) -> dict:
    st = net.state
    N_E = st["N_E"]
    theta_E = st["theta"][:N_E]
    W_ff = st["W_ff"]
    mask = st["ff_mask"] > 0
    norms = np.linalg.norm(W_ff, axis=1)
    sums = W_ff.sum(axis=1)
    maxs = np.array([W_ff[i, mask[i]].max() if mask[i].any() else 0.0 for i in range(N_E)])
    cvs = []
    for i in range(N_E):
        w = W_ff[i, mask[i]]
        m = float(w.mean()) if w.size else 0.0
        cvs.append(float(w.std(ddof=0) / max(m, 1e-12)) if w.size else 0.0)
    # Recurrent E->E alive weights
    src_exc_mask = st["rec_src_exc"] > 0
    ee_ws = []
    indptr = st["rec_indptr"]
    targets = st["rec_targets"]
    rw = st["rec_w"]
    for j in range(N_E):
        s0, s1 = indptr[j], indptr[j + 1]
        tgts = targets[s0:s1]
        ws = rw[s0:s1][tgts < N_E]
        if ws.size:
            ee_ws.append(ws)
    ee_all = np.concatenate(ee_ws) if ee_ws else np.zeros(1)
    alive_frac = float(np.mean(ee_all > 0.0))
    ee_mean_alive = float(np.mean(ee_all[ee_all > 0.0])) if np.any(ee_all > 0.0) else 0.0
    return {
        "theta_E_mean": float(theta_E.mean()),
        "theta_E_sd": float(theta_E.std(ddof=1)),
        "theta_E_p90_minus_p10": float(np.percentile(theta_E, 90) - np.percentile(theta_E, 10)),
        "w_ff_norm_mean": float(norms.mean()),
        "w_ff_sum_mean": float(sums.mean()),
        "w_ff_max_mean": float(maxs.mean()),
        "w_ff_cv_mean": float(np.mean(cvs)),
        "w_ff_frac_clipped": float(np.mean(W_ff[mask] >= net.cfg.wmax_ff - 1e-9)),
        "w_ff_frac_zero": float(np.mean(W_ff[mask] <= 1e-9)),
        "alive_ee_frac": alive_frac,
        "w_rec_ee_alive_mean": ee_mean_alive,
        "alive_ee_count": int(alive_ee_count(st)),
    }


def _iso_diag_job(args) -> dict:
    grid_name, grid_list, cfg_over, seed, do_swaps, n_bouts = args
    t0 = time.time()
    try:
        grid = np.asarray(grid_list, dtype=float)
        pre_mask = grid < 46.0
        last_pre_idx = int(np.where(pre_mask)[0][-1]) if np.any(pre_mask) else 0
        post_start_idx = last_pre_idx + 1
        n_ad = min(H.DECLARED["n_adult"], len(grid))

        cfg = NetworkConfig(**cfg_over)
        arm_out = {}
        entry_states = {}  # saved state right at end of < 46 pcw for causal swaps

        for arm in ISO_ARMS:
            env = E72A.IsotropicPrenatalEnv(N_in=cfg.N_in, n_patterns=cfg.n_patterns)
            sched, dev_fn = E72A.build_arm_schedule(arm, grid)
            net = DevelopmentalNetwork(config=cfg, schedule=sched, env=env, seed=seed)

            traj_sel, traj_rE, traj_rI, traj_ei = [], [], [], []
            snap_46 = None
            snap_50 = None
            snap_ad = None

            for idx, pcw in enumerate(grid):
                dev = dev_fn(float(pcw)) if dev_fn is not None else sched.state_at(float(pcw))
                ep = net.run_epoch(float(pcw), n_bouts=n_bouts, learn=True, dev_override=dev)
                pr = net.probe_map(pcw=float(pcw), dev_override=dev)
                traj_sel.append(float(pr["mean_selectivity"]))
                traj_rE.append(float(ep["rateE"]))
                traj_rI.append(float(ep["rateI"]))
                ei_ep = float(ep.get("ei_ratio", pr["ei_ratio"]))
                traj_ei.append(ei_ep)

                if idx == last_pre_idx:
                    snap_46 = _extract_state_metrics(net)
                    snap_46["rateE"] = float(ep["rateE"])
                    snap_46["rateI"] = float(ep["rateI"])
                    snap_46["ei_ratio"] = ei_ep
                    snap_46["selectivity"] = float(pr["mean_selectivity"])
                    if do_swaps and arm in ("post_only_dose", "dose45"):
                        entry_states[arm] = {
                            "W_ff": net.state["W_ff"].copy(),
                            "theta": net.state["theta"].copy(),
                            "rec_w": net.state["rec_w"].copy(),
                            "V": net.state["V"].copy(),
                            "gE": net.state["gE"].copy(),
                            "gI": net.state["gI"].copy(),
                            "ref": net.state["ref"].copy(),
                            "apre_in": net.state["apre_in"].copy(),
                            "apost": net.state["apost"].copy(),
                            "rng_state": copy.deepcopy(net.rng.bit_generator.state),
                            "post_start_pcw": float(pcw),
                        }
                elif idx == last_pre_idx + 2 and snap_50 is None:
                    snap_50 = _extract_state_metrics(net)
                    snap_50["pcw"] = float(pcw)
                    snap_50["selectivity"] = float(pr["mean_selectivity"])
                    snap_50["rateE"] = float(ep["rateE"])

            snap_ad = _extract_state_metrics(net)
            arm_out[arm] = {
                "adult_selectivity": float(np.mean(traj_sel[-n_ad:])),
                "adult_rateE": float(np.mean(traj_rE[-n_ad:])),
                "adult_ei_ratio": float(np.mean(traj_ei[-n_ad:])),
                "pre_mean_rateE": float(np.mean(traj_rE[:last_pre_idx + 1])),
                "pre_max_rateE": float(np.max(traj_rE[:last_pre_idx + 1])),
                "pre_mean_ei": float(np.mean(traj_ei[:last_pre_idx + 1])),
                "snap_46": snap_46,
                "snap_post2": snap_50,
                "snap_adult": snap_ad,
                "traj_sel": traj_sel,
                "traj_rateE": traj_rE,
            }

        swaps_out = {}
        if do_swaps and "post_only_dose" in entry_states and "dose45" in entry_states and post_start_idx < len(grid):
            base_st = entry_states["post_only_dose"]
            del_st = entry_states["dose45"]
            # Also record cosine similarity between post_only_dose W_ff and dose45 W_ff at 46 pcw
            n_e = cfg.N_E
            wcos_46 = float(np.mean([
                np.dot(base_st["W_ff"][i], del_st["W_ff"][i])
                / max(np.linalg.norm(base_st["W_ff"][i]) * np.linalg.norm(del_st["W_ff"][i]), 1e-12)
                for i in range(n_e)
            ]))
            swaps_out["wcos_46_post_vs_dose45"] = wcos_46

            for mode in SWAP_MODES:
                env = E72A.IsotropicPrenatalEnv(N_in=cfg.N_in, n_patterns=cfg.n_patterns)
                sched, dev_fn = E72A.build_arm_schedule("dose45", grid)  # identical postnatal schedule >= 46 pcw
                net = DevelopmentalNetwork(config=cfg, schedule=sched, env=env, seed=seed)
                # Restore base_st (post_only_dose at end of < 46 pcw) then inject requested fields from dose45
                for k in ("W_ff", "theta", "rec_w", "V", "gE", "gI", "ref", "apre_in", "apost"):
                    net.state[k] = base_st[k].copy()
                net.rng.bit_generator.state = copy.deepcopy(base_st["rng_state"])
                if mode in ("Wff", "Wff_rec", "all"):
                    net.state["W_ff"] = del_st["W_ff"].copy()
                if mode in ("theta", "all"):
                    net.state["theta"] = del_st["theta"].copy()
                if mode in ("rec", "Wff_rec", "all"):
                    net.state["rec_w"] = del_st["rec_w"].copy()
                if mode == "all":
                    for k in ("V", "gE", "gI", "ref", "apre_in", "apost"):
                        net.state[k] = del_st[k].copy()

                sels_post = []
                rEs_post = []
                for pcw in grid[post_start_idx:]:
                    dev = dev_fn(float(pcw))
                    ep = net.run_epoch(float(pcw), n_bouts=n_bouts, learn=True, dev_override=dev)
                    pr = net.probe_map(pcw=float(pcw), dev_override=dev)
                    sels_post.append(float(pr["mean_selectivity"]))
                    rEs_post.append(float(ep["rateE"]))
                swaps_out[f"swap_{mode}"] = {
                    "adult_selectivity": float(np.mean(sels_post[-n_ad:])),
                    "adult_rateE": float(np.mean(rEs_post[-n_ad:])),
                    "post2_selectivity": float(sels_post[min(1, len(sels_post) - 1)]),
                    "post2_rateE": float(rEs_post[min(1, len(rEs_post) - 1)]),
                }

        return {
            "grid_name": grid_name,
            "seed": int(seed),
            "arms": arm_out,
            "swaps": swaps_out,
            "wall_s": time.time() - t0,
        }
    except Exception:
        return {"grid_name": grid_name, "seed": int(seed), "failed": traceback.format_exc(), "wall_s": time.time() - t0}


def _summarize_iso_grid(records: list[dict], grid: np.ndarray) -> dict:
    recs = sorted(records, key=lambda r: r["seed"])
    typ_ad = np.array([r["arms"]["typ"]["adult_selectivity"] for r in recs], float)
    out_arms = {}
    for arm in ISO_ARMS:
        ad_sel = np.array([r["arms"][arm]["adult_selectivity"] for r in recs], float)
        ad_rE = np.array([r["arms"][arm]["adult_rateE"] for r in recs], float)
        ad_ei = np.array([r["arms"][arm]["adult_ei_ratio"] for r in recs], float)
        pre_rE = np.array([r["arms"][arm]["pre_mean_rateE"] for r in recs], float)
        pre_max = np.array([r["arms"][arm]["pre_max_rateE"] for r in recs], float)

        s46 = [r["arms"][arm]["snap_46"] for r in recs]
        s_ad = [r["arms"][arm]["snap_adult"] for r in recs]
        snap46_sum = {
            k: boot(E72A.mean_, np.array([d[k] for d in s46], float), key=f"iso_{arm}_46_{k}")
            for k in s46[0] if isinstance(s46[0][k], (int, float))
        }
        snapad_sum = {
            k: boot(E72A.mean_, np.array([d[k] for d in s_ad], float), key=f"iso_{arm}_ad_{k}")
            for k in s_ad[0] if isinstance(s_ad[0][k], (int, float))
        }
        out_arms[arm] = {
            "adult_selectivity": boot(E72A.mean_, ad_sel, key=f"iso_{arm}_sel"),
            "deficit_vs_typ": boot(E72A.loss_, ad_sel, typ_ad, key=f"iso_{arm}_def"),
            "adult_rateE": boot(E72A.mean_, ad_rE, key=f"iso_{arm}_rE"),
            "adult_ei_ratio": boot(E72A.mean_, ad_ei, key=f"iso_{arm}_ei"),
            "pre_mean_rateE": boot(E72A.mean_, pre_rE, key=f"iso_{arm}_prE"),
            "pre_max_rateE": boot(E72A.mean_, pre_max, key=f"iso_{arm}_pmax"),
            "snap_46": snap46_sum,
            "snap_adult": snapad_sum,
            "mean_traj_sel": [float(x) for x in np.mean([r["arms"][arm]["traj_sel"] for r in recs], axis=0)],
            "mean_traj_rateE": [float(x) for x in np.mean([r["arms"][arm]["traj_rateE"] for r in recs], axis=0)],
        }

    swaps_sum = {}
    if recs and recs[0].get("swaps"):
        if "wcos_46_post_vs_dose45" in recs[0]["swaps"]:
            arr_w = np.array([r["swaps"]["wcos_46_post_vs_dose45"] for r in recs], float)
            swaps_sum["wcos_46_post_vs_dose45"] = boot(E72A.mean_, arr_w, key="iso_swap_wcos46")
        base_post_only = np.array([r["arms"]["post_only_dose"]["adult_selectivity"] for r in recs], float)
        for mode in SWAP_MODES:
            sk = f"swap_{mode}"
            arr = np.array([r["swaps"][sk]["adult_selectivity"] for r in recs], float)
            def_typ = boot(E72A.loss_, arr, typ_ad, key=f"iso_{sk}_def")
            rescued_share = boot(E72A.ratio_sums_, arr - base_post_only, typ_ad - base_post_only, key=f"iso_{sk}_resc")
            swaps_sum[sk] = {
                "adult_selectivity": boot(E72A.mean_, arr, key=f"iso_{sk}_sel"),
                "deficit_vs_typ": def_typ,
                "rescued_share_vs_post_only_dose": rescued_share,
            }

    return {
        "n_seeds": len(recs),
        "grid_pcw": [float(x) for x in grid],
        "arms": out_arms,
        "swaps": swaps_sum,
    }


def run_iso_diagnostic(seeds: list[int], pool, smoke: bool = False) -> dict:
    t0 = time.time()
    norm = E72A.unif_stdp_norm()
    c0 = NetworkConfig()
    unif_cfg = {"A_plus": c0.A_plus * norm, "A_minus": c0.A_minus * norm}
    grid_std = np.array([GRID[0], GRID[3], GRID[6], GRID[9], GRID[-1]], float) if smoke else GRID
    grid_unif = np.array([E72A.GRID_UNIF[0], E72A.GRID_UNIF[3], E72A.GRID_UNIF[6], E72A.GRID_UNIF[9], E72A.GRID_UNIF[-1]], float) if smoke else E72A.GRID_UNIF
    n_bouts = 1 if smoke else N_BOUTS

    jobs = []
    for s in seeds:
        jobs.append(("GRID", grid_std.tolist(), {}, s, True, n_bouts))
        jobs.append(("GRID_UNIF_norm", grid_unif.tolist(), unif_cfg, s, True, n_bouts))

    res = pool.map(_iso_diag_job, jobs) if pool is not None else [_iso_diag_job(j) for j in jobs]
    bad = [r for r in res if "failed" in r]
    if bad:
        raise RuntimeError(f"iso_diag failure:\n{bad[0]['failed']}")

    by_g = {"GRID": [], "GRID_UNIF_norm": []}
    for r in res:
        by_g[r["grid_name"]].append(r)

    return {
        "seeds": seeds,
        "GRID": _summarize_iso_grid(by_g["GRID"], grid_std),
        "GRID_UNIF_norm": _summarize_iso_grid(by_g["GRID_UNIF_norm"], grid_unif),
        "wall_s": float(time.time() - t0),
    }


# --------------------------------------------------------------------------- #
# Part 2: Inhibitory I->E STP & 20-bout no-STP baseline (20 seeds)
# --------------------------------------------------------------------------- #
def _run_stp_ei_job(args) -> dict:
    tag, seed, spec = args
    t0 = time.time()
    try:
        grid = np.asarray(spec["grid"], dtype=float)
        arm = spec["arm"]
        cfg = NetworkConfig(**spec.get("cfg", {}))
        env = SensoryEnvironment(N_in=cfg.N_in, n_patterns=cfg.n_patterns)
        sched, dev_fn = E72A.build_arm_schedule(arm, grid)
        dev_fn = E72A.scale_gain_fn(dev_fn, sched, float(spec["gain_mult"]))

        net = BiophysicalNetworkEI(config=cfg, schedule=sched, env=env, seed=seed, stp_cfg=spec.get("stp_cfg"))
        n_bouts = int(spec["n_bouts"])
        h = net.develop(grid, n_bouts=n_bouts, probe=True, dev_fn=dev_fn)

        n_ad = H.DECLARED["n_adult"]
        pre_idx = [i for i, a in enumerate(grid) if a < 46.0]
        pre_rE = [float(h["rateE"][i]) for i in pre_idx]
        pre_rI = [float(h["rateI"][i]) for i in pre_idx]
        pre_sel = [float(h["mean_selectivity"][i]) for i in pre_idx]
        pre_bouts = [net.diag["bout_rates_E"][i] for i in pre_idx]
        pre_20max = [net.diag["bout_20ms_max_E"][i] for i in pre_idx]
        pre_20amp = [net.diag["bout_20ms_amp_E"][i] for i in pre_idx]
        within_amps = [float(max(b) - min(b)) for b in pre_bouts] if pre_bouts else [0.0]

        return {
            "tag": tag,
            "arm": arm,
            "seed": int(seed),
            "adult": {
                "mean_selectivity": float(np.mean(h["mean_selectivity"][-n_ad:])),
                "ei_ratio": float(np.mean(h["ei_ratio"][-n_ad:])),
                "rateE": float(np.mean(h["rateE"][-n_ad:])),
                "rateI": float(np.mean(h["rateI"][-n_ad:])),
            },
            "pre_rateE": pre_rE,
            "pre_rateI": pre_rI,
            "pre_sel": pre_sel,
            "pre_sel_last": float(pre_sel[-1]) if pre_sel else 0.0,
            "pre_min_rateE": float(min(pre_rE)) if pre_rE else 0.0,
            "pre_max_rateE": float(max(pre_rE)) if pre_rE else 0.0,
            "pre_min_rateI": float(min(pre_rI)) if pre_rI else 0.0,
            "pre_max_rateI": float(max(pre_rI)) if pre_rI else 0.0,
            "n_silent_pre_ages": int(sum(1 for x in pre_rE if x < 0.1)),
            "pre_age_osc_amp": float(max(pre_rE) - min(pre_rE)) if pre_rE else 0.0,
            "pre_bout_min_rateE": float(min(x for b in pre_bouts for x in b)) if pre_bouts else 0.0,
            "pre_bout_max_rateE": float(max(x for b in pre_bouts for x in b)) if pre_bouts else 0.0,
            "pre_within_osc_amp_mean": float(np.mean(within_amps)),
            "pre_within_osc_amp_max": float(max(within_amps)),
            "pre_20ms_max_rateE": float(max(x for b in pre_20max for x in b)) if pre_20max else 0.0,
            "pre_20ms_amp_mean": float(np.mean([x for b in pre_20amp for x in b])) if pre_20amp else 0.0,
            "wall_s": time.time() - t0,
        }
    except Exception:
        return {"tag": tag, "seed": int(seed), "failed": traceback.format_exc(), "wall_s": time.time() - t0}


def _summarize_group(by_tag: dict, seeds: list[int], prefix: str, arms: tuple[str, ...]) -> dict:
    s = E72A.summarize_group(by_tag, seeds, prefix, arms)
    # Add rateI ratio for arms
    typ_rI = np.array([by_tag[f"{prefix}typ"][seed]["adult"].get("rateI", np.nan) for seed in seeds], float)
    if np.all(np.isfinite(typ_rI)):
        for a in arms:
            rI = np.array([by_tag[f"{prefix}{a}"][seed]["adult"]["rateI"] for seed in seeds], float)
            s["arms"][a]["rateI"] = boot(E72A.mean_, rI, key=f"{prefix}{a}_rI")
            s["arms"][a]["rateI_ratio"] = boot(E72A.ratio_sums_, rI, typ_rI, key=f"{prefix}{a}_rIrat")
    return s


def run_stp_inh(seeds: list[int], pool, smoke: bool = False) -> dict:
    t0 = time.time()
    mean_ff_post = float(np.mean(SensoryEnvironment()._bump(0.0, 55.0)))
    fast2x_cfg = {"theta_rate": 0.06, "homeo_rate": 0.01, "prune_base_fraction": 0.001}
    n_bouts = 2 if smoke else 20
    grid = np.array([GRID[0], GRID[6], GRID[-1]], float) if smoke else GRID

    variants = {
        "noSTP_20bout_fast2x": None,
        "STP_ee_ie_fast2x": {
            "U_rec": 0.45, "tau_rec": 400.0, "r_ref_E": 8.0,
            "U_ff": 0.0, "tau_ff": 300.0, "r_ref_ff": mean_ff_post,
            "U_inh": 0.35, "tau_inh": 300.0, "r_ref_I": 15.0,
            "depress_ei": False,
        },
        "STP_ee_ff_ie_fast2x": {
            "U_rec": 0.35, "tau_rec": 300.0, "r_ref_E": 8.0,
            "U_ff": 0.35, "tau_ff": 300.0, "r_ref_ff": mean_ff_post,
            "U_inh": 0.35, "tau_inh": 300.0, "r_ref_I": 15.0,
            "depress_ei": False,
        },
    }

    jobs = [
        (f"{vname}_{arm}", s, {
            "arm": arm,
            "grid": grid.tolist(),
            "cfg": fast2x_cfg,
            "n_bouts": n_bouts,
            "gain_mult": 0.25,
            "stp_cfg": stp_cfg,
        })
        for vname, stp_cfg in variants.items()
        for arm in STP_ARMS
        for s in seeds
    ]

    res = pool.map(_run_stp_ei_job, jobs) if pool is not None else [_run_stp_ei_job(j) for j in jobs]
    bad = [r for r in res if "failed" in r]
    if bad:
        raise RuntimeError(f"r2_stp_inh failure:\n{bad[0]['failed']}")
    by_tag = {}
    for r in res:
        by_tag.setdefault(r["tag"], {})[r["seed"]] = r

    out = {
        "seeds": seeds,
        "n_bouts_per_age": int(n_bouts),
        "gain_mult": 0.25,
        "fast2x_homeo_cfg": fast2x_cfg,
        "variants": {},
    }
    for vname, stp_cfg in variants.items():
        s_out = _summarize_group(by_tag, seeds, f"{vname}_", STP_ARMS)
        s_out["stp_cfg"] = stp_cfg
        if stp_cfg is not None:
            s_out["scale_rec"] = float(1.0 / E72A.stp_steady_state(stp_cfg["U_rec"], stp_cfg["tau_rec"], stp_cfg["r_ref_E"]))
            s_out["scale_ff"] = float(1.0 / E72A.stp_steady_state(stp_cfg["U_ff"], stp_cfg["tau_ff"], stp_cfg["r_ref_ff"]))
            s_out["scale_inh"] = float(1.0 / E72A.stp_steady_state(stp_cfg["U_inh"], stp_cfg["tau_inh"], stp_cfg["r_ref_I"]))
        out["variants"][vname] = s_out
    out["wall_s"] = float(time.time() - t0)
    return out


# --------------------------------------------------------------------------- #
# Part 3: Normalized flat (prenatal-mean matched) & empirical rising SLC12A2
# --------------------------------------------------------------------------- #
class RisingBrainSpanNKCC1Grounding:
    """Empirical BrainSpan SLC12A2 (rising with age) + fitted SLC12A5 (KCC2)."""
    provenance = "brainspan-kcc2-empirical-rising-nkcc1"

    def __init__(self, base, n_floor: float = 0.30, n_span: float = 0.40):
        self.base = base
        self.n_floor = float(n_floor)
        self.n_span = float(n_span)
        self.ages = np.asarray(base.ages, dtype=float)
        self.early_norm = minmax(np.asarray(base.early_archetype, dtype=float), 0.0, 1.0)
        self.kcc2_midpoint_pcw = float(base.kcc2_midpoint_pcw)
        self.kcc2_slope = float(base.kcc2_slope)
        self.switch_pcw = float(base.switch_pcw)
        self.nkcc1_midpoint_pcw = float(base.nkcc1_midpoint_pcw)
        self.nkcc1_slope = float(base.nkcc1_slope)

    def kcc2(self, pcw, delay_weeks: float = 0.0):
        return self.base.kcc2(pcw, delay_weeks=delay_weeks)

    def nkcc1(self, pcw):
        p = np.asarray(pcw, dtype=float)
        return self.n_floor + self.n_span * np.interp(p, self.ages, self.early_norm)

    def chloride_maturation(self, pcw, delay_weeks: float = 0.0):
        k = self.kcc2(pcw, delay_weeks=delay_weeks)
        n = self.nkcc1(pcw)
        return k / (k + n + 1e-9)


def _run_nk_job(args) -> dict:
    tag, seed, arm, grid_list, n_bouts, cg_kind, n_premean = args
    t0 = time.time()
    try:
        grid = np.asarray(grid_list, dtype=float)
        cfg = NetworkConfig()
        env = SensoryEnvironment(N_in=cfg.N_in, n_patterns=cfg.n_patterns)
        base_g = grounding()
        if cg_kind == "flat_premean":
            cg = E72A.FlatNKCC1Grounding(base_g, n_premean)
        elif cg_kind == "rising_brainspan":
            cg = RisingBrainSpanNKCC1Grounding(base_g, n_floor=0.30, n_span=0.40)
        else:
            cg = None
        sched, dev_fn = E72A.build_arm_schedule(arm, grid, custom_grounding=cg)
        net = E72A.BiophysicalNetwork(config=cfg, schedule=sched, env=env, seed=seed)
        h = net.develop(grid, n_bouts=n_bouts, probe=True, dev_fn=dev_fn)
        n_ad = H.DECLARED["n_adult"]
        pre_idx = [i for i, a in enumerate(grid) if a < 46.0]
        pre_rE = [float(h["rateE"][i]) for i in pre_idx]
        pre_rI = [float(h["rateI"][i]) for i in pre_idx]
        pre_sel = [float(h["mean_selectivity"][i]) for i in pre_idx]
        return {
            "tag": tag,
            "arm": arm,
            "seed": int(seed),
            "adult": {
                "mean_selectivity": float(np.mean(h["mean_selectivity"][-n_ad:])),
                "ei_ratio": float(np.mean(h["ei_ratio"][-n_ad:])),
                "rateE": float(np.mean(h["rateE"][-n_ad:])),
                "rateI": float(np.mean(h["rateI"][-n_ad:])),
            },
            "pre_rateE": pre_rE,
            "pre_rateI": pre_rI,
            "pre_sel": pre_sel,
            "pre_sel_last": float(pre_sel[-1]) if pre_sel else 0.0,
            "pre_min_rateE": float(min(pre_rE)) if pre_rE else 0.0,
            "pre_max_rateE": float(max(pre_rE)) if pre_rE else 0.0,
            "n_silent_pre_ages": int(sum(1 for x in pre_rE if x < 0.1)),
            "pre_age_osc_amp": float(max(pre_rE) - min(pre_rE)) if pre_rE else 0.0,
            "pre_bout_min_rateE": 0.0,
            "pre_bout_max_rateE": 0.0,
            "pre_within_osc_amp_mean": 0.0,
            "pre_within_osc_amp_max": 0.0,
            "pre_20ms_max_rateE": 0.0,
            "pre_20ms_amp_mean": 0.0,
            "wall_s": time.time() - t0,
        }
    except Exception:
        return {"tag": tag, "seed": int(seed), "failed": traceback.format_exc(), "wall_s": time.time() - t0}


def run_nkcc1_controls(seeds: list[int], pool, smoke: bool = False) -> dict:
    t0 = time.time()
    g = grounding()
    n_premean = float(np.mean(g.nkcc1(GRID[:7])))  # 0.370393
    grid = np.array([GRID[0], GRID[6], GRID[-1]], float) if smoke else GRID
    n_bouts = 1 if smoke else N_BOUTS

    jobs = []
    for kind in ("flat_premean", "rising_brainspan"):
        for arm in NK_ARMS:
            for s in seeds:
                jobs.append((f"{kind}_{arm}", s, arm, grid.tolist(), n_bouts, kind, n_premean))

    res = pool.map(_run_nk_job, jobs) if pool is not None else [_run_nk_job(j) for j in jobs]
    bad = [r for r in res if "failed" in r]
    if bad:
        raise RuntimeError(f"r2_nkcc1 failure:\n{bad[0]['failed']}")
    by_tag = {}
    for r in res:
        by_tag.setdefault(r["tag"], {})[r["seed"]] = r

    cg_flat = E72A.FlatNKCC1Grounding(g, n_premean)
    cg_rise = RisingBrainSpanNKCC1Grounding(g, 0.30, 0.40)

    def _landmarks(cg_obj):
        T, D = E72A.make_sched(0.0, custom_grounding=cg_obj), E72A.make_sched(45.0, custom_grounding=cg_obj)
        return {
            "onset_typ_pcw": E72A.sched_onset(T),
            "onset_del45_pcw": E72A.sched_onset(D),
            "onset_shift_wk": E72A.sched_onset(D) - E72A.sched_onset(T),
            "nkcc1_pre_mean": float(np.mean(cg_obj.nkcc1(GRID[:7]))),
            "nkcc1_500pcw": float(cg_obj.nkcc1(500.0)),
            "typ_Egaba_pre": [float(x) for x in T.E_gaba(GRID[:7])],
            "typ_Egaba_500": float(T.E_gaba(500.0)),
            "del45_Egaba_pre": [float(x) for x in D.E_gaba(GRID[:7])],
            "del45_Egaba_500": float(D.E_gaba(500.0)),
            "sum_gain_typ": float(T.plasticity_gain(GRID).sum()),
            "sum_gain_clock45": float(D.plasticity_gain(GRID).sum()),
        }

    return {
        "seeds": seeds,
        "flat_premean_n0": n_premean,
        "rising_brainspan_formula": "0.30 + 0.40 * minmax(BrainSpan smoothed SLC12A2)",
        "schedule_landmarks": {
            "flat_NKCC1_premean": _landmarks(cg_flat),
            "rising_NKCC1_brainspan": _landmarks(cg_rise),
        },
        "flat_NKCC1_premean": _summarize_group(by_tag, seeds, "flat_premean_", NK_ARMS),
        "rising_NKCC1_brainspan": _summarize_group(by_tag, seeds, "rising_brainspan_", NK_ARMS),
        "wall_s": float(time.time() - t0),
    }


# --------------------------------------------------------------------------- #
# Verification checks
# --------------------------------------------------------------------------- #
def checks() -> bool:
    ok = True
    cfg = NetworkConfig()
    grid_s = np.array([GRID[0], GRID[6], GRID[-1]], float)
    sched = E72A.make_sched(0.0)
    env = SensoryEnvironment(N_in=cfg.N_in, n_patterns=cfg.n_patterns)
    dev = sched.state_at(float(grid_s[0]))

    # 1. Bit-identity vs gabaswitch.neuron.run_bout at U=0
    n1 = DevelopmentalNetwork(config=cfg, schedule=sched, env=env, seed=11)
    n2 = BiophysicalNetworkEI(config=cfg, schedule=sched, env=env, seed=11,
                              stp_cfg={"U_rec": 0.0, "U_ff": 0.0, "U_inh": 0.0})
    stim = env.bout(float(grid_s[0]), cfg.dt, np.random.default_rng(123))
    r1 = run_bout(n1.state, stim, dev, n1.bio, n1._stdp_dict(), cfg.dt, seed=999)
    r2 = run_bout_stp_ei(n2.state, stim, dev, n2.bio, n2._stdp_dict(), cfg.dt,
                         {"U_rec": 0.0, "U_ff": 0.0, "U_inh": 0.0}, seed=999)
    diff_u0 = float(np.max(np.abs(r1["resp"] - r2["resp"])))
    diff_g = float(abs(r1["mean_gI_E"] - r2["mean_gI_E"]))
    ok &= (diff_u0 == 0.0 and diff_g == 0.0)
    print(f"[CHECK] 1. Bit-identity at U=0: max_resp_diff={diff_u0:.1e}, gI_diff={diff_g:.1e} -> {'PASS' if ok else 'FAIL'}")

    # 2. Exact match with exp72a.run_bout_stp when U_inh == 0
    n3 = BiophysicalNetworkEI(config=cfg, schedule=sched, env=env, seed=11,
                              stp_cfg={"U_rec": 0.35, "tau_rec": 300.0, "U_ff": 0.35, "tau_ff": 300.0})
    n4 = BiophysicalNetworkEI(config=cfg, schedule=sched, env=env, seed=11,
                              stp_cfg={"U_rec": 0.35, "tau_rec": 300.0, "U_ff": 0.35, "tau_ff": 300.0, "U_inh": 0.0})
    r3 = E72A.run_bout_stp(n3.state, stim, dev, n3.bio, n3._stdp_dict(), cfg.dt,
                           {"U_rec": 0.35, "tau_rec": 300.0, "U_ff": 0.35, "tau_ff": 300.0}, seed=999)
    r4 = run_bout_stp_ei(n4.state, stim, dev, n4.bio, n4._stdp_dict(), cfg.dt,
                         {"U_rec": 0.35, "tau_rec": 300.0, "U_ff": 0.35, "tau_ff": 300.0, "U_inh": 0.0}, seed=999)
    diff_72a = float(np.max(np.abs(r3["resp"] - r4["resp"])))
    ok &= (diff_72a == 0.0)
    print(f"[CHECK] 2. Exact identity with exp72a STP at U_inh=0: diff={diff_72a:.1e} -> {'PASS' if diff_72a == 0.0 else 'FAIL'}")

    # 3. Inhibitory STP active effect at U_inh=0.35 vs U_inh=0
    n5 = BiophysicalNetworkEI(config=cfg, schedule=sched, env=env, seed=11,
                              stp_cfg={"U_rec": 0.45, "tau_rec": 400.0, "U_inh": 0.35, "tau_inh": 300.0, "r_ref_I": 15.0})
    r5 = run_bout_stp_ei(n5.state, stim, dev, n5.bio, n5._stdp_dict(), cfg.dt,
                         {"U_rec": 0.45, "tau_rec": 400.0, "U_inh": 0.35, "tau_inh": 300.0, "r_ref_I": 15.0}, seed=999)
    has_inh_diff = (r5["mean_gI_E"] != r4["mean_gI_E"])
    ok &= has_inh_diff
    print(f"[CHECK] 3. I->E STP active: x_inh_min={n5.state['x_inh'].min():.3f}, gI_E={r5['mean_gI_E']:.4f} -> {'PASS' if has_inh_diff else 'FAIL'}")

    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["all", "iso", "stp", "nkcc1"])
    ap.add_argument("--workers", type=int, default=N_WORKERS_DEFAULT)
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--checks", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.checks:
        sys.exit(0 if checks() else 1)

    seeds = E72A.declared_seeds(2 if args.smoke else args.n_seeds)
    out = json.load(open(OUT_JSON)) if (os.path.exists(OUT_JSON) and not args.smoke) else {}
    out["experiment"] = "exp73a_biophysics_controls_r2"
    out["have_numba"] = bool(HAVE_NUMBA)

    t0 = time.time()
    n_workers = min(args.workers, max(1, os.cpu_count() or 1))
    with mp.get_context("fork").Pool(n_workers) as pool:
        if args.part in ("all", "iso"):
            print(f"[exp73a] Running Part 1: iso_diagnostic ({len(seeds)} seeds)...", flush=True)
            out["r2_iso_diagnostic"] = run_iso_diagnostic(seeds, pool, smoke=args.smoke)
            if not args.smoke:
                E72A._atomic_dump(out, OUT_JSON)
            print(f"[exp73a] Part 1 done in {out['r2_iso_diagnostic']['wall_s']:.1f}s", flush=True)
        if args.part in ("all", "stp"):
            print(f"[exp73a] Running Part 2: stp_inh ({len(seeds)} seeds)...", flush=True)
            out["r2_stp_inh"] = run_stp_inh(seeds, pool, smoke=args.smoke)
            if not args.smoke:
                E72A._atomic_dump(out, OUT_JSON)
            print(f"[exp73a] Part 2 done in {out['r2_stp_inh']['wall_s']:.1f}s", flush=True)
        if args.part in ("all", "nkcc1"):
            print(f"[exp73a] Running Part 3: nkcc1 ({len(seeds)} seeds)...", flush=True)
            out["r2_nkcc1"] = run_nkcc1_controls(seeds, pool, smoke=args.smoke)
            if not args.smoke:
                E72A._atomic_dump(out, OUT_JSON)
            print(f"[exp73a] Part 3 done in {out['r2_nkcc1']['wall_s']:.1f}s", flush=True)

    out["total_wall_s"] = float(time.time() - t0)
    if args.smoke:
        print(f"[exp73a] SMOKE PASSED in {out['total_wall_s']:.2f}s (JSON not written)")
    else:
        E72A._atomic_dump(out, OUT_JSON)
        print(f"[exp73a] WROTE {OUT_JSON} in {out['total_wall_s']:.1f}s")


if __name__ == "__main__":
    main()
