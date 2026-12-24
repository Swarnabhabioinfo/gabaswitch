#!/usr/bin/env python3
"""Experiment 72a -- Developmental Neurobiology & Biophysical Controls.

Self-contained, non-destructive controls addressing each
developmental neurobiology and biophysical modeling critique without touching any
frozen exp70*/exp71* archives or core gabaswitch/ modules:

  Control R1-A (baseline_uniform_grid):
      Re-runs the primary Fig. 2 comparison (typ, clock20, clock45, clock60,
      lag20, lag45, lag60, lagLR45, mix45, dose45, clockDM45, pre_only_dose,
      post_only_clock, post_only_dose) on a uniform 4-week chronological age
      grid (20.0-244.0 pcw in 4-wk steps + adult 319.1, 399.5, 500.0 pcw; 60
      ages) with STDP step sizes (A_plus, A_minus) normalized so typical
      integrated plasticity gain matches baseline GRID (8.42802). Explicitly
      quantifies the STDP dose fraction (summed_gain) and the decomposition of
      deficit_clock45 -> T_DM (dose deprivation vs. prenatal burst excitation).

  Control R1-B (unstructured_prenatal):
      Replaces < 46 pcw 18-deg Gaussian spontaneous bumps with spatially uniform /
      isotropic Poisson prenatal drive across all 32 afferents (rate matched to
      the 18-deg bump spatial mean = 12.27187 Hz) across typ, clock45, lag45,
      dose45, pre_only_clock, pre_only_dose, post_only_clock, post_only_dose on
      both baseline GRID and the dose-normalized uniform chronological grid.
      Checks whether prenatal tuning disappears, whether typ still forms a
      mature adult orientation map postnatally, and whether postnatal-only delay
      causes a genuine deficit once prenatal orientation waves are removed.

  Control R1-C (stp_bursts):
      Implements Tsodyks-Markram short-term synaptic depression (STP) via a
      self-contained Numba/NumPy _run_bout_stp helper and STPNetwork subclass
      acting on excitatory synapses (both E->E + ff->E [U=0.35, tau_rec=300 ms]
      and E->E-only [U=0.45, tau_rec=400 ms], calibrated to match typical
      steady-state adult rateE ~ 8 Hz and selectivity), paired with
      20-substepped continuous homeostasis (C1_fast2x style: 20 bouts/age at
      theta_rate=0.06, homeo_rate=0.01, prune=0.001, gain_mult=0.25) across
      typ, clock45, lag45, dose45. Reports prenatal min/max rate, silent ages,
      across-age/within-age/20-ms oscillation amplitudes, D_M45, deficit_clock45,
      and F_lag45 alongside a non-STP C1_fast2x oscillation benchmark.

  Control R1-D (nkcc1_single_ablation):
      Clean single-factor ablation of flat vs. declining SLC12A2 (NKCC1) holding
      BrainSpan SLC12A5 midpoint (25.69 pcw), slope (1.412), and delay (45 wk)
      identical across typ, clock45, lag45, dose45 and *_flatNKCC1 (n0 fixed at
      BrainSpan 500-pcw level 0.15169, matching exp70x N0_PCW=500.0).

Usage:
  python3 experiments/exp72a_biophysics_controls.py --checks
  python3 experiments/exp72a_biophysics_controls.py --smoke
  python3 experiments/exp72a_biophysics_controls.py --control all --workers 16
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.optimize import brentq

from _common import GRID, N_BOUTS, grounding
from gabaswitch import metrics as M
from gabaswitch.developmental import DevelopmentalSchedule, PHENOTYPES
from gabaswitch.network import DevelopmentalNetwork, NetworkConfig
from gabaswitch.neuron import BiophysConfig, run_bout
from gabaswitch.plasticity import (homeostatic_scale, recurrent_hebb,
                                   structural_prune, threshold_homeostasis)
from gabaswitch.stimuli import SensoryEnvironment
from gabaswitch.utils import HAVE_NUMBA, seed_numba
import exp70_declared_tests as H

OUT_JSON = os.path.join(ROOT, "results", "exp72a_biophysics_controls.json")
EXP70_READ = os.path.join(ROOT, "results", "exp70_reading.json")
EXP70_DECL = os.path.join(ROOT, "results", "exp70_declared_tests.json")
EXP70S_READ = os.path.join(ROOT, "results", "exp70s_secondary_reading.json")

BOOT_SEED = 20261130
N_BOOT = 10_000
N_WORKERS_DEFAULT = 16

# Uniform 4-week chronological grid across 20.0-244.0 pcw (7 prenatal <46 + 50 postnatal) + 3 adult readout ages
GRID_UNIF = np.array(list(np.arange(20.0, 246.0, 4.0)) + [319.1, 399.5, 500.0], dtype=float)

R1A_ARMS = (
    "typ", "clock20", "clock45", "clock60",
    "lag20", "lag45", "lag60", "lagLR45", "mix45", "dose45", "clockDM45",
    "pre_only_dose", "post_only_clock", "post_only_dose",
)
R1B_ARMS = (
    "typ", "clock45", "lag45", "dose45",
    "pre_only_clock", "pre_only_dose", "post_only_clock", "post_only_dose",
)
R1C_ARMS = ("typ", "clock45", "lag45", "dose45")
R1D_BASES = ("typ", "clock45", "lag45", "dose45")


# --------------------------------------------------------------------------- #
# Bootstrap, seed, and JSON helpers (identical conventions to exp71)
# --------------------------------------------------------------------------- #
def _pct(b: np.ndarray, q: float):
    b = b[np.isfinite(b)]
    return float(np.percentile(b, q)) if b.size else None


def boot(stat, *cols, key: str) -> dict:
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
        "n_boot_nonfinite": int(np.sum(~np.isfinite(b))),
    }


def mean_(x: np.ndarray) -> np.ndarray:
    return x.mean(1)


def loss_(arm: np.ndarray, typ: np.ndarray) -> np.ndarray:
    return 1.0 - arm.mean(1) / typ.mean(1)


def ratio_sums_(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return num.sum(1) / den.sum(1)


def declared_seeds(n: int) -> list[int]:
    beacon = json.load(open(EXP70_READ))["inputs"]["beacon_value"]
    return H.seeds_from_beacon(beacon, n)


def _sanitize_json(obj):
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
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


def _atomic_dump(obj: dict, path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(_sanitize_json(obj), fh, indent=2, allow_nan=False)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# Schedules, groundings, and unstructured prenatal environment
# --------------------------------------------------------------------------- #
class FlatNKCC1Grounding:
    """Single-factor NKCC1 ablation keeping BrainSpan KCC2 midpoint/slope identical."""
    provenance = "brainspan-kcc2-flat-nkcc1"

    def __init__(self, base, n0: float):
        self.base = base
        self.n0 = float(n0)
        self.kcc2_midpoint_pcw = float(base.kcc2_midpoint_pcw)
        self.kcc2_slope = float(base.kcc2_slope)
        self.switch_pcw = float(base.switch_pcw)
        self.nkcc1_midpoint_pcw = float(base.nkcc1_midpoint_pcw)
        self.nkcc1_slope = 0.0

    def kcc2(self, pcw, delay_weeks: float = 0.0):
        return self.base.kcc2(pcw, delay_weeks=delay_weeks)

    def nkcc1(self, pcw):
        return np.full_like(np.asarray(pcw, dtype=float), self.n0)

    def chloride_maturation(self, pcw, delay_weeks: float = 0.0):
        k = self.kcc2(pcw, delay_weeks=delay_weeks)
        return k / (k + self.n0 + 1e-9)


class IsotropicPrenatalEnv(SensoryEnvironment):
    """Replaces < sensory_onset_pcw 18-deg Gaussian bumps with spatially uniform Poisson drive."""

    def __init__(self, *args, iso_rate_hz: float | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        if iso_rate_hz is None:
            b = self._bump(0.0, self.peak_rate * self.spont_rate_frac)
            iso_rate_hz = float(np.mean(b))
        self.iso_rate_hz = float(iso_rate_hz)

    def bout(self, pcw: float, dt: float, rng=None, structured: bool = None) -> dict:
        if structured is None:
            structured = pcw >= self.sensory_onset_pcw
        if structured:
            return super().bout(pcw, dt, rng=rng, structured=True)
        n_frames = self.frames_per_bout
        return {
            "stim_frames": np.full((n_frames, self.N_in), self.iso_rate_hz, dtype=float),
            "frame_steps": int(round(self.frame_dur_ms / dt)),
            "pattern_of_frame": np.zeros(n_frames, dtype=np.int64),
            "n_patterns": self.n_patterns,
        }


def make_sched(delay: float, custom_grounding=None, **sched_kw) -> DevelopmentalSchedule:
    params = dict(PHENOTYPES["typical"])
    params.update(sched_kw)
    params["kcc2_delay_weeks"] = float(delay)
    return DevelopmentalSchedule(grounding=custom_grounding or grounding(), **params)


def sched_onset(s: DevelopmentalSchedule) -> float:
    return float(brentq(lambda t: float(s.open_gate(t)) - 0.5, 1.0, 300.0, xtol=1e-9))


def make_lag_fn(T: DevelopmentalSchedule, D: DevelopmentalSchedule, w_age: float = 0.0):
    shift = sched_onset(D) - sched_onset(T)
    def f(pcw):
        B = w_age * D.brake(pcw) + (1.0 - w_age) * D.brake(pcw - shift)
        return replace(D.state_at(pcw), plasticity_gain=float(D.eta_peak * D.open_gate(pcw) * B))
    return f


def make_lagLR_fn(T: DevelopmentalSchedule, D: DevelopmentalSchedule):
    ratio = sched_onset(T) / sched_onset(D)
    def f(pcw):
        st = D.state_at(pcw)
        return replace(st, plasticity_gain=float(D.eta_peak * D.open_gate(pcw) * D.brake(pcw * ratio)))
    return f


def make_dose_fn(T: DevelopmentalSchedule, D: DevelopmentalSchedule):
    def f(pcw):
        return replace(D.state_at(pcw), plasticity_gain=float(T.plasticity_gain(pcw)))
    return f


def make_clockDM_fn(T: DevelopmentalSchedule, D: DevelopmentalSchedule, grid: np.ndarray):
    kappa = float(np.sum([T.plasticity_gain(a) for a in grid]) / np.sum([D.plasticity_gain(a) for a in grid]))
    def f(pcw):
        st = D.state_at(pcw)
        return replace(st, plasticity_gain=float(st.plasticity_gain * kappa))
    f.kappa = kappa
    return f


def make_split_fn(T: DevelopmentalSchedule, D: DevelopmentalSchedule, mode: str):
    if mode == "pre_only_clock":
        return lambda pcw: D.state_at(pcw) if pcw < 46.0 else T.state_at(pcw)
    if mode == "post_only_clock":
        return lambda pcw: T.state_at(pcw) if pcw < 46.0 else D.state_at(pcw)
    if mode == "pre_only_dose":
        return lambda pcw: replace(D.state_at(pcw), plasticity_gain=float(T.plasticity_gain(pcw))) if pcw < 46.0 else T.state_at(pcw)
    if mode == "post_only_dose":
        return lambda pcw: T.state_at(pcw) if pcw < 46.0 else replace(D.state_at(pcw), plasticity_gain=float(T.plasticity_gain(pcw)))
    raise KeyError(mode)


def scale_gain_fn(base_fn, sched: DevelopmentalSchedule, gain_mult: float):
    def f(pcw):
        st = base_fn(pcw) if base_fn is not None else sched.state_at(pcw)
        return replace(st, plasticity_gain=float(st.plasticity_gain * gain_mult))
    return f


def build_arm_schedule(arm: str, grid: np.ndarray, custom_grounding=None, sched_kw: dict | None = None):
    """Return (primary_schedule, dev_fn) for any arm name on a given grid and grounding."""
    skw = sched_kw or {}
    T = make_sched(0.0, custom_grounding=custom_grounding, **skw)
    if arm == "typ":
        return T, None
    if arm in ("pre_only_clock", "post_only_clock", "pre_only_dose", "post_only_dose"):
        D = make_sched(45.0, custom_grounding=custom_grounding, **skw)
        return T, make_split_fn(T, D, arm)
    for prefix in ("clockDM", "lagLR", "clock", "lag", "mix", "dose"):
        if arm.startswith(prefix) and arm[len(prefix):].isdigit():
            d = float(arm[len(prefix):])
            D = make_sched(d, custom_grounding=custom_grounding, **skw)
            if prefix == "clock":
                return D, None
            if prefix == "lag":
                return D, make_lag_fn(T, D, w_age=0.0)
            if prefix == "mix":
                return D, make_lag_fn(T, D, w_age=0.5)
            if prefix == "lagLR":
                return D, make_lagLR_fn(T, D)
            if prefix == "dose":
                return D, make_dose_fn(T, D)
            if prefix == "clockDM":
                return D, make_clockDM_fn(T, D, grid)
    raise KeyError(f"Unknown arm: {arm}")


def unif_stdp_norm() -> float:
    """Factor normalizing GRID_UNIF typical integrated plasticity gain to baseline GRID."""
    T = make_sched(0.0)
    return float(np.sum([T.plasticity_gain(a) for a in GRID]) / np.sum([T.plasticity_gain(a) for a in GRID_UNIF]))


# --------------------------------------------------------------------------- #
# Tsodyks-Markram short-term synaptic depression (STP) kernel & network
# --------------------------------------------------------------------------- #
def stp_steady_state(U: float, tau_ms: float, rate_hz: float) -> float:
    """Mean steady-state available synaptic resource <x> under Poisson firing at rate_hz."""
    if U <= 0.0 or tau_ms <= 0.0 or rate_hz <= 0.0:
        return 1.0
    return float(1.0 / (1.0 + U * (rate_hz / 1000.0) * tau_ms))


def _run_bout_stp(N_E, N_I, N_in,
                  W_ff, ff_mask,
                  rec_indptr, rec_targets, rec_w, rec_src_exc,
                  stim_frames, frame_steps, pattern_of_frame,
                  V, gE, gI, ref, apre_in, apost, theta,
                  x_rec, x_ff,
                  C, gL, EL, E_exc, E_gaba, V_th, V_reset,
                  ref_E, ref_I, decay_ampa, decay_gaba,
                  I_bg_E, I_bg_I, sigma_bg,
                  gaba_scale, exc_rec_gain, ff_to_gI_frac,
                  U_rec, decay_rec, scale_rec,
                  U_ff, decay_ff, scale_ff, depress_ei,
                  eta, A_plus, A_minus, decay_pre, decay_post, wmax_ff,
                  D_steps, dt, n_steps, n_patterns):
    """Exact replica of gabaswitch.neuron._run_bout with Tsodyks-Markram STP on excitatory synapses.

    When U_rec == 0 and U_ff == 0 (scale_rec == 1, scale_ff == 1), RNG consumption and
    floating-point updates are bit-identical to gabaswitch.neuron._run_bout.
    """
    N = N_E + N_I
    ring = np.zeros((D_steps, N), dtype=np.uint8)
    ring_x = np.ones((D_steps, N_E), dtype=np.float64)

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
                    for e in range(rec_indptr[j], rec_indptr[j + 1]):
                        gI[rec_targets[e]] += rec_w[e] * gaba_scale
                ring[slot, j] = 0

        # (2) feedforward input spikes -> deliver conductance (with optional STP) + STDP LTD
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

        popE[k] = nE
        popI[k] = nI

    denomE = n_steps * N_E
    mean_gE_E = gE_sum_E / denomE
    mean_gI_E = gI_sum_E / denomE
    return resp, spike_counts, popE, popI, mean_gE_E, mean_gI_E


if HAVE_NUMBA:  # pragma: no cover
    import numba
    _run_bout_stp = numba.njit(_run_bout_stp, cache=True, fastmath=True)


def run_bout_stp(net_state, stim, dev_state, bio: BiophysConfig,
                 stdp, dt: float, stp_cfg: dict, seed=None):
    """Wrapper around _run_bout_stp with Tsodyks-Markram STP parameters."""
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

    x_ss_rec = stp_steady_state(U_rec, tau_rec, r_ref_E)
    x_ss_ff = stp_steady_state(U_ff, tau_ff, r_ref_ff)
    scale_rec = 1.0 / x_ss_rec if U_rec > 0.0 else 1.0
    scale_ff = 1.0 / x_ss_ff if U_ff > 0.0 else 1.0
    decay_rec = float(np.exp(-dt / tau_rec)) if (U_rec > 0.0 and tau_rec > 0.0) else 1.0
    decay_ff = float(np.exp(-dt / tau_ff)) if (U_ff > 0.0 and tau_ff > 0.0) else 1.0

    if "x_rec" not in net_state or net_state["x_rec"] is None:
        net_state["x_rec"] = np.full(N_E, x_ss_rec, dtype=np.float64)
    if "x_ff" not in net_state or net_state["x_ff"] is None:
        net_state["x_ff"] = np.full(N_in, x_ss_ff, dtype=np.float64)

    ref_E = int(round(bio.tau_ref_E / dt))
    ref_I = int(round(bio.tau_ref_I / dt))
    decay_ampa = float(np.exp(-dt / bio.tau_ampa))
    decay_gaba = float(np.exp(-dt / bio.tau_gaba))
    decay_pre = float(np.exp(-dt / stdp["tau_pre"]))
    decay_post = float(np.exp(-dt / stdp["tau_post"]))
    D_steps = max(1, int(round(bio.delay / dt)))

    resp, spike_counts, popE, popI, mean_gE_E, mean_gI_E = _run_bout_stp(
        N_E, N_I, N_in,
        net_state["W_ff"], net_state["ff_mask"],
        net_state["rec_indptr"], net_state["rec_targets"],
        net_state["rec_w"], net_state["rec_src_exc"],
        stim_frames, frame_steps, pattern_of_frame,
        net_state["V"], net_state["gE"], net_state["gI"], net_state["ref"],
        net_state["apre_in"], net_state["apost"], net_state["theta"],
        net_state["x_rec"], net_state["x_ff"],
        bio.C, bio.gL, bio.EL, bio.E_exc, float(dev_state.E_gaba),
        bio.V_th, bio.V_reset, ref_E, ref_I, decay_ampa, decay_gaba,
        bio.I_bg_E, bio.I_bg_I, bio.sigma_bg,
        float(dev_state.gaba_syn_scale), float(dev_state.exc_recurrent_gain),
        float(stdp["ff_to_gI_frac"]),
        U_rec, decay_rec, scale_rec,
        U_ff, decay_ff, scale_ff, depress_ei,
        float(dev_state.plasticity_gain), float(stdp["A_plus"]),
        float(stdp["A_minus"]), decay_pre, decay_post, float(stdp["wmax_ff"]),
        D_steps, dt, n_steps, n_patterns,
    )

    dur_s = n_steps * dt / 1000.0
    rateE = float(spike_counts[:N_E].sum() / N_E / dur_s)
    rateI = float(spike_counts[N_E:].sum() / N_I / dur_s)
    return {
        "resp": resp,
        "spike_counts": spike_counts,
        "popE": popE, "popI": popI,
        "rateE": rateE, "rateI": rateI,
        "mean_gE_E": mean_gE_E, "mean_gI_E": mean_gI_E,
        "dur_s": dur_s, "fs": 1000.0 / dt,
    }


def _pop_20ms_stats(popE: np.ndarray, N_E: int, dt: float) -> tuple[float, float]:
    """Compute (max_hz, max_minus_min_hz) in 20-ms population-rate bins inside a bout."""
    bin_steps = max(1, int(round(20.0 / dt)))
    n_bins = len(popE) // bin_steps
    if n_bins < 1:
        return 0.0, 0.0
    binned = popE[:n_bins * bin_steps].reshape(n_bins, bin_steps).sum(1) / (N_E * (bin_steps * dt / 1000.0))
    return float(np.max(binned)), float(np.max(binned) - np.min(binned))


class BiophysicalNetwork(DevelopmentalNetwork):
    """DevelopmentalNetwork with optional Tsodyks-Markram STP and per-bout/20-ms diagnostics."""

    def __init__(self, *args, stp_cfg: dict | None = None, **kwargs):
        self.stp_cfg = stp_cfg
        super().__init__(*args, **kwargs)
        self.diag = {
            "bout_rates_E": [],
            "bout_rates_I": [],
            "bout_20ms_max_E": [],
            "bout_20ms_amp_E": [],
        }

    def reset_state(self):
        super().reset_state()
        if self.stp_cfg is not None:
            U_rec = float(self.stp_cfg.get("U_rec", 0.0))
            tau_rec = float(self.stp_cfg.get("tau_rec", 300.0))
            r_ref_E = float(self.stp_cfg.get("r_ref_E", 8.0))
            U_ff = float(self.stp_cfg.get("U_ff", 0.0))
            tau_ff = float(self.stp_cfg.get("tau_ff", 300.0))
            r_ref_ff = float(self.stp_cfg.get("r_ref_ff", 17.786))
            self.state["x_rec"] = np.full(self.cfg.N_E, stp_steady_state(U_rec, tau_rec, r_ref_E), dtype=np.float64)
            self.state["x_ff"] = np.full(self.cfg.N_in, stp_steady_state(U_ff, tau_ff, r_ref_ff), dtype=np.float64)

    def _exec_bout(self, stim, dev, stdp, seed: int):
        if self.stp_cfg is not None:
            return run_bout_stp(self.state, stim, dev, self.bio, stdp, self.cfg.dt, self.stp_cfg, seed=seed)
        return run_bout(self.state, stim, dev, self.bio, stdp, self.cfg.dt, seed=seed)

    def run_epoch(self, pcw: float, n_bouts: int = 3, learn: bool = True, dev_override=None) -> dict:
        c = self.cfg
        dev = dev_override or self.schedule.state_at(pcw)
        stdp = self._stdp_dict()
        acc = {"rateE": [], "rateI": [], "gE": [], "gI": [], "b20_max": [], "b20_amp": []}
        pruned = 0
        for _ in range(n_bouts):
            stim = self.env.bout(pcw, c.dt, self.rng)
            res = self._exec_bout(stim, dev, stdp, seed=int(self.rng.integers(2 ** 31 - 1)))
            if learn:
                threshold_homeostasis(self.state, res["spike_counts"], res["dur_s"],
                                      target_E=c.target_rate, target_I=c.target_rate_I, rate=c.theta_rate)
                if c.homeo_rate > 0:
                    homeostatic_scale(self.state, res["spike_counts"], res["dur_s"],
                                      target_rate=c.target_rate, rate=c.homeo_rate,
                                      wmax=c.wmax_ff, leak=c.homeo_leak, rng=self.rng)
                recurrent_hebb(self.state, res["resp"], eta=dev.plasticity_gain,
                               rate=c.hebb_rate, wmax=c.wmax_rec)
                pruned += structural_prune(self.state, dev.pruning_rate, base_fraction=c.prune_base_fraction)
            bmax, bamp = _pop_20ms_stats(res["popE"], c.N_E, c.dt)
            acc["rateE"].append(res["rateE"])
            acc["rateI"].append(res["rateI"])
            acc["gE"].append(res["mean_gE_E"])
            acc["gI"].append(res["mean_gI_E"])
            acc["b20_max"].append(bmax)
            acc["b20_amp"].append(bamp)
        if learn:
            self.diag["bout_rates_E"].append(acc["rateE"])
            self.diag["bout_rates_I"].append(acc["rateI"])
            self.diag["bout_20ms_max_E"].append(acc["b20_max"])
            self.diag["bout_20ms_amp_E"].append(acc["b20_amp"])
        return {
            "rateE": float(np.mean(acc["rateE"])),
            "rateI": float(np.mean(acc["rateI"])),
            "mean_gE": float(np.mean(acc["gE"])),
            "mean_gI": float(np.mean(acc["gI"])),
            "pruned": pruned,
            "dev": dev,
        }

    def probe_map(self, pcw: float = None, repeats: int = 3, dev_override=None) -> dict:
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
            save_keys.extend(["x_rec", "x_ff"])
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
# Unified worker & group summary
# --------------------------------------------------------------------------- #
def _run_dev_job(args) -> dict:
    tag, seed, spec = args
    t0 = time.time()
    try:
        grid = np.asarray(spec["grid"], dtype=float)
        arm = spec["arm"]
        cfg = NetworkConfig(**spec.get("cfg", {}))
        env_cls = IsotropicPrenatalEnv if spec.get("isotropic_prenatal", False) else SensoryEnvironment
        env = env_cls(N_in=cfg.N_in, n_patterns=cfg.n_patterns, **spec.get("env", {}))

        cg = None
        if spec.get("flat_nkcc1_n0") is not None:
            cg = FlatNKCC1Grounding(grounding(), float(spec["flat_nkcc1_n0"]))

        sched, dev_fn = build_arm_schedule(arm, grid, custom_grounding=cg, sched_kw=spec.get("sched"))
        if spec.get("gain_mult") is not None:
            dev_fn = scale_gain_fn(dev_fn, sched, float(spec["gain_mult"]))

        net = BiophysicalNetwork(config=cfg, schedule=sched, env=env, seed=seed, stp_cfg=spec.get("stp_cfg"))
        n_bouts = int(spec.get("n_bouts", N_BOUTS))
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

        adult = {
            "mean_selectivity": float(np.mean(h["mean_selectivity"][-n_ad:])),
            "ei_ratio": float(np.mean(h["ei_ratio"][-n_ad:])),
            "rateE": float(np.mean(h["rateE"][-n_ad:])),
        }
        return {
            "tag": tag,
            "arm": arm,
            "seed": int(seed),
            "adult": adult,
            "pre_rateE": pre_rE,
            "pre_rateI": pre_rI,
            "pre_sel": pre_sel,
            "pre_sel_last": float(pre_sel[-1]) if pre_sel else 0.0,
            "pre_min_rateE": float(min(pre_rE)) if pre_rE else 0.0,
            "pre_max_rateE": float(max(pre_rE)) if pre_rE else 0.0,
            "n_silent_pre_ages": int(sum(1 for x in pre_rE if x < 0.1)),
            "pre_age_osc_amp": float(max(pre_rE) - min(pre_rE)) if pre_rE else 0.0,
            "pre_bout_min_rateE": float(min(x for b in pre_bouts for x in b)) if pre_bouts else 0.0,
            "pre_bout_max_rateE": float(max(x for b in pre_bouts for x in b)) if pre_bouts else 0.0,
            "pre_within_osc_amp_mean": float(np.mean(within_amps)),
            "pre_within_osc_amp_max": float(max(within_amps)),
            "pre_20ms_max_rateE": float(max(x for b in pre_20max for x in b)) if pre_20max else 0.0,
            "pre_20ms_amp_mean": float(np.mean([x for b in pre_20amp for x in b])) if pre_20amp else 0.0,
            "traj_sel": [float(x) for x in h["mean_selectivity"]],
            "traj_rateE": [float(x) for x in h["rateE"]],
            "wall_s": time.time() - t0,
        }
    except Exception:
        return {"tag": tag, "seed": int(seed), "failed": traceback.format_exc(), "wall_s": time.time() - t0}


def _run_pool_checked(pool, jobs: list, label: str) -> dict:
    res = pool.map(_run_dev_job, jobs, chunksize=1)
    fails = [r for r in res if "failed" in r]
    if fails:
        raise RuntimeError(f"{label} failed: {fails[0]['failed'][-800:]}")
    by_tag = {}
    for r in res:
        by_tag.setdefault(r["tag"], {})[r["seed"]] = r
    return by_tag


def summarize_group(by_tag: dict, seeds: list[int], prefix: str, arms: tuple[str, ...]) -> dict:
    """Compute bootstrap 95% CIs for adult sharpness, E/I, rates, deficits, F-shares, and prenatal bursts."""
    def arr(arm: str, fn):
        t = f"{prefix}{arm}"
        return np.array([fn(by_tag[t][s]) for s in seeds], dtype=float)

    typ_sel = arr("typ", lambda r: r["adult"]["mean_selectivity"])
    typ_rE = arr("typ", lambda r: r["adult"]["rateE"])
    typ_ei = arr("typ", lambda r: r["adult"]["ei_ratio"])

    out = {"arms": {}}
    for arm in arms:
        t = f"{prefix}{arm}"
        if t not in by_tag:
            continue
        sel = arr(arm, lambda r: r["adult"]["mean_selectivity"])
        ei = arr(arm, lambda r: r["adult"]["ei_ratio"])
        rE = arr(arm, lambda r: r["adult"]["rateE"])
        pre_m = np.mean([by_tag[t][s]["pre_rateE"] for s in seeds], axis=0).tolist()
        arm_rec = {
            "selectivity": boot(mean_, sel, key=f"{t}_sel"),
            "ei_ratio": boot(mean_, ei, key=f"{t}_ei"),
            "rateE": boot(mean_, rE, key=f"{t}_rE"),
            "pre_rateE_mean": pre_m,
            "pre_min_rateE_mean": float(np.mean([by_tag[t][s]["pre_min_rateE"] for s in seeds])),
            "pre_max_rateE_mean": float(np.mean([by_tag[t][s]["pre_max_rateE"] for s in seeds])),
            "n_silent_pre_ages_mean": float(np.mean([by_tag[t][s]["n_silent_pre_ages"] for s in seeds])),
            "pre_age_osc_amp_mean": float(np.mean([by_tag[t][s]["pre_age_osc_amp"] for s in seeds])),
            "pre_bout_min_rateE_mean": float(np.mean([by_tag[t][s]["pre_bout_min_rateE"] for s in seeds])),
            "pre_bout_max_rateE_mean": float(np.mean([by_tag[t][s]["pre_bout_max_rateE"] for s in seeds])),
            "pre_within_osc_amp_mean": float(np.mean([by_tag[t][s]["pre_within_osc_amp_mean"] for s in seeds])),
            "pre_within_osc_amp_max_mean": float(np.mean([by_tag[t][s]["pre_within_osc_amp_max"] for s in seeds])),
            "pre_20ms_max_rateE_mean": float(np.mean([by_tag[t][s]["pre_20ms_max_rateE"] for s in seeds])),
            "pre_20ms_amp_mean": float(np.mean([by_tag[t][s]["pre_20ms_amp_mean"] for s in seeds])),
            "pre_sel_last_mean": float(np.mean([by_tag[t][s]["pre_sel_last"] for s in seeds])),
        }
        if arm != "typ":
            arm_rec["rateE_ratio"] = boot(ratio_sums_, rE, typ_rE, key=f"{t}_rE_ratio")
            arm_rec["ei_ratio_ratio"] = boot(ratio_sums_, ei, typ_ei, key=f"{t}_ei_ratio")
        out["arms"][arm] = arm_rec

    for d in (20, 45, 60):
        ck = f"clock{d}"
        if f"{prefix}{ck}" not in by_tag:
            continue
        clk = arr(ck, lambda r: r["adult"]["mean_selectivity"])
        out[f"deficit_clock{d}"] = boot(loss_, clk, typ_sel, key=f"{prefix}def_clk{d}")
        for rule in ("lag", "mix", "lagLR"):
            arm_r = f"{rule}{d}"
            if f"{prefix}{arm_r}" in by_tag:
                a_s = arr(arm_r, lambda r: r["adult"]["mean_selectivity"])
                out[f"F_{arm_r}"] = boot(ratio_sums_, typ_sel - a_s, typ_sel - clk, key=f"{prefix}F_{arm_r}")
                out[f"R_{arm_r}"] = boot(loss_, a_s, typ_sel, key=f"{prefix}R_{arm_r}")
        dm_arm = f"dose{d}"
        if f"{prefix}{dm_arm}" in by_tag:
            dos = arr(dm_arm, lambda r: r["adult"]["mean_selectivity"])
            out[f"D_M{d}"] = boot(loss_, dos, typ_sel, key=f"{prefix}D_M{d}")
        cdm_arm = f"clockDM{d}"
        if f"{prefix}{cdm_arm}" in by_tag:
            cdm = arr(cdm_arm, lambda r: r["adult"]["mean_selectivity"])
            out[f"T_DM{d}"] = boot(loss_, cdm, typ_sel, key=f"{prefix}T_DM{d}")
            out[f"F_DM{d}"] = boot(ratio_sums_, typ_sel - cdm, typ_sel - clk, key=f"{prefix}F_DM{d}")
            out[f"dose_rescued_share{d}"] = boot(ratio_sums_, cdm - clk, typ_sel - clk, key=f"{prefix}dose_resc{d}")
            if d == 45:
                out["T_DM"] = out["T_DM45"]
                out["F_DM"] = out["F_DM45"]
                out["dose_rescued_share_45"] = out["dose_rescued_share45"]

    if f"{prefix}clock45" in by_tag:
        clk45 = arr("clock45", lambda r: r["adult"]["mean_selectivity"])
        dos45 = arr("dose45", lambda r: r["adult"]["mean_selectivity"]) if f"{prefix}dose45" in by_tag else None
        for sp in ("pre_only_clock", "pre_only_dose", "post_only_clock", "post_only_dose"):
            if f"{prefix}{sp}" in by_tag:
                sp_s = arr(sp, lambda r: r["adult"]["mean_selectivity"])
                out[f"deficit_{sp}"] = boot(loss_, sp_s, typ_sel, key=f"{prefix}def_{sp}")
                out[f"share_clk45_{sp}"] = boot(ratio_sums_, typ_sel - sp_s, typ_sel - clk45, key=f"{prefix}sh_clk_{sp}")
                if dos45 is not None:
                    out[f"share_dm45_{sp}"] = boot(ratio_sums_, typ_sel - sp_s, typ_sel - dos45, key=f"{prefix}sh_dm_{sp}")
    return out


# --------------------------------------------------------------------------- #
# Control R1-A: Uniform chronological grid with dose-normalized STDP
# --------------------------------------------------------------------------- #
def _dose_budget_table(grid: np.ndarray, arms: tuple[str, ...], stdp_scale: float) -> dict:
    g = np.asarray(grid, dtype=float)
    pre = g < 46.0
    T = make_sched(0.0)
    typ_gains = np.array([T.plasticity_gain(a) for a in g], dtype=float)
    typ_tot = float(typ_gains.sum())
    table = {}
    for arm in arms:
        sched, dev_fn = build_arm_schedule(arm, g)
        gains = np.array([(dev_fn(a).plasticity_gain if dev_fn is not None else sched.plasticity_gain(a)) for a in g], dtype=float)
        tot = float(gains.sum())
        pre_s = float(gains[pre].sum())
        post_s = float(gains[~pre].sum())
        table[arm] = {
            "summed_gain_total": tot,
            "summed_gain_pre": pre_s,
            "summed_gain_post": post_s,
            "effective_stdp_dose_total": float(tot * stdp_scale),
            "effective_stdp_dose_pre": float(pre_s * stdp_scale),
            "effective_stdp_dose_post": float(post_s * stdp_scale),
            "dose_fraction_of_typ": float(tot / typ_tot),
            "pre_share_of_arm": float(pre_s / max(tot, 1e-12)),
        }
    return table


def run_r1a(seeds: list[int], pool, smoke: bool = False) -> dict:
    t0 = time.time()
    norm = unif_stdp_norm()
    c0 = NetworkConfig()
    stdp_cfg = {"A_plus": c0.A_plus * norm, "A_minus": c0.A_minus * norm}
    grid = np.array([GRID_UNIF[0], GRID_UNIF[8], GRID_UNIF[-1]], float) if smoke else GRID_UNIF
    n_bouts = 1 if smoke else N_BOUTS

    jobs = [
        (f"R1A_{arm}", s, {"arm": arm, "grid": grid.tolist(), "cfg": stdp_cfg, "n_bouts": n_bouts})
        for arm in R1A_ARMS for s in seeds
    ]
    by_tag = _run_pool_checked(pool, jobs, "Control R1-A")
    summary = summarize_group(by_tag, seeds, "R1A_", R1A_ARMS)

    budget_grid = _dose_budget_table(GRID, R1A_ARMS, 1.0)
    budget_unif = _dose_budget_table(GRID_UNIF, R1A_ARMS, norm)
    # Attach exp70 40-seed GRID reference for 0.238 -> 0.065 comparison when available
    grid_ref = {}
    if os.path.exists(EXP70_READ) and os.path.exists(EXP70S_READ):
        r70 = json.load(open(EXP70_READ))
        s70 = json.load(open(EXP70S_READ))
        d_clk = r70["test1"]["deficit_clock45"]["point"]
        t_dm = s70["A2"]["T_DM"]["point"]
        f_dm = s70["A2"]["F_DM"]["point"]
        grid_ref = {
            "source": "exp70_reading.json + exp70s_secondary_reading.json (40 seeds)",
            "deficit_clock45": d_clk,
            "D_M45": r70["test1"]["D_M45"]["point"],
            "T_DM_clockDM45": t_dm,
            "F_DM": f_dm,
            "dose_deprivation_rescued_abs": float(d_clk - t_dm),
            "dose_deprivation_share_1_minus_F_DM": float(1.0 - f_dm),
            "kappa_clockDM45": float(make_clockDM_fn(make_sched(0.0), make_sched(45.0), GRID).kappa),
        }

    unif_decomp = {
        "deficit_clock45": summary["deficit_clock45"],
        "D_M45": summary["D_M45"],
        "T_DM_clockDM45": summary["T_DM"],
        "F_DM": summary["F_DM"],
        "dose_deprivation_share_1_minus_F_DM": summary["dose_rescued_share_45"],
        "dose_deprivation_rescued_abs_point": float(summary["deficit_clock45"]["point"] - summary["T_DM"]["point"])
        if (summary["deficit_clock45"]["point"] is not None and summary["T_DM"]["point"] is not None) else None,
        "pre_only_dose_deficit": summary["deficit_pre_only_dose"],
        "post_only_clock_deficit": summary["deficit_post_only_clock"],
        "post_only_dose_deficit": summary["deficit_post_only_dose"],
        "stdp_dose_fraction_clock45_unif": budget_unif["clock45"]["dose_fraction_of_typ"],
        "stdp_dose_fraction_clock45_grid": budget_grid["clock45"]["dose_fraction_of_typ"],
    }

    return {
        "seeds": seeds,
        "grid_pcw": [float(x) for x in grid],
        "n_ages": int(len(grid)),
        "stdp_norm_factor": float(norm),
        "cfg": stdp_cfg,
        "kappa_clockDM45_unif": float(make_clockDM_fn(make_sched(0.0), make_sched(45.0), GRID_UNIF).kappa),
        "summary": summary,
        "stdp_dose_analysis": {
            "baseline_GRID_budgets": budget_grid,
            "uniform_GRID_budgets": budget_unif,
            "baseline_GRID_40seed_ref": grid_ref,
            "uniform_GRID_20seed_decomposition": unif_decomp,
        },
        "wall_s": float(time.time() - t0),
    }


# --------------------------------------------------------------------------- #
# Control R1-B: Unstructured (isotropic Poisson) prenatal drive
# --------------------------------------------------------------------------- #
def run_r1b(seeds: list[int], pool, smoke: bool = False, include_unif: bool = True) -> dict:
    t0 = time.time()
    norm = unif_stdp_norm()
    c0 = NetworkConfig()
    iso_rate = float(IsotropicPrenatalEnv().iso_rate_hz)

    specs = [("GRID", GRID, {}, "R1B_grid_")]
    if include_unif:
        specs.append(("GRID_UNIF_norm", GRID_UNIF, {"A_plus": c0.A_plus * norm, "A_minus": c0.A_minus * norm}, "R1B_unif_"))

    jobs = []
    for gname, full_g, cfg_over, pref in specs:
        g_use = np.array([full_g[0], full_g[8], full_g[-1]], float) if smoke else full_g
        nb = 1 if smoke else N_BOUTS
        for arm in R1B_ARMS:
            for s in seeds:
                jobs.append((f"{pref}{arm}", s, {
                    "arm": arm,
                    "grid": g_use.tolist(),
                    "cfg": cfg_over,
                    "isotropic_prenatal": True,
                    "env": {"iso_rate_hz": iso_rate},
                    "n_bouts": nb,
                }))
    by_tag = _run_pool_checked(pool, jobs, "Control R1-B")

    out = {
        "seeds": seeds,
        "iso_rate_hz": iso_rate,
        "stdp_norm_factor_unif": float(norm),
    }
    for gname, full_g, cfg_over, pref in specs:
        out[gname] = {
            "n_ages": int(3 if smoke else len(full_g)),
            "cfg": cfg_over,
            "summary": summarize_group(by_tag, seeds, pref, R1B_ARMS),
        }
    out["wall_s"] = float(time.time() - t0)
    return out


# --------------------------------------------------------------------------- #
# Control R1-C: Tsodyks-Markram STP + 20-substepped continuous homeostasis
# --------------------------------------------------------------------------- #
def run_r1c(seeds: list[int], pool, smoke: bool = False) -> dict:
    t0 = time.time()
    mean_ff_post = float(np.mean(SensoryEnvironment()._bump(0.0, 55.0)))  # 17.78645 Hz
    fast2x_cfg = {"theta_rate": 0.06, "homeo_rate": 0.01, "prune_base_fraction": 0.001}
    n_bouts = 2 if smoke else 20
    grid = np.array([GRID[0], GRID[6], GRID[-1]], float) if smoke else GRID

    stp_variants = {
        "STP_ee_ff_fast2x": {
            "U_rec": 0.35, "tau_rec": 300.0, "r_ref_E": 8.0,
            "U_ff": 0.35, "tau_ff": 300.0, "r_ref_ff": mean_ff_post,
            "depress_ei": False,
        },
        "STP_ee_only_fast2x": {
            "U_rec": 0.45, "tau_rec": 400.0, "r_ref_E": 8.0,
            "U_ff": 0.0, "tau_ff": 300.0, "r_ref_ff": mean_ff_post,
            "depress_ei": False,
        },
    }
    # Also run no-STP C1_fast2x on the first 5 seeds (or all smoke seeds) for direct bout/20ms oscillation benchmarking
    nostp_seeds = seeds[:min(5, len(seeds))]

    jobs = []
    for vname, stp_cfg in stp_variants.items():
        for arm in R1C_ARMS:
            for s in seeds:
                jobs.append((f"{vname}_{arm}", s, {
                    "arm": arm,
                    "grid": grid.tolist(),
                    "cfg": fast2x_cfg,
                    "n_bouts": n_bouts,
                    "gain_mult": 0.25,
                    "stp_cfg": stp_cfg,
                }))
    for arm in R1C_ARMS:
        for s in nostp_seeds:
            jobs.append((f"noSTP_fast2x_{arm}", s, {
                "arm": arm,
                "grid": grid.tolist(),
                "cfg": fast2x_cfg,
                "n_bouts": n_bouts,
                "gain_mult": 0.25,
                "stp_cfg": None,
            }))

    by_tag = _run_pool_checked(pool, jobs, "Control R1-C")
    out = {
        "seeds": seeds,
        "nostp_bench_seeds": nostp_seeds,
        "mean_ff_post_hz": mean_ff_post,
        "fast2x_homeo_cfg": fast2x_cfg,
        "n_bouts_per_age": int(n_bouts),
        "gain_mult": 0.25,
        "variants": {},
    }
    for vname, stp_cfg in stp_variants.items():
        s_out = summarize_group(by_tag, seeds, f"{vname}_", R1C_ARMS)
        s_out["stp_cfg"] = stp_cfg
        s_out["scale_rec"] = float(1.0 / stp_steady_state(stp_cfg["U_rec"], stp_cfg["tau_rec"], stp_cfg["r_ref_E"]))
        s_out["scale_ff"] = float(1.0 / stp_steady_state(stp_cfg["U_ff"], stp_cfg["tau_ff"], stp_cfg["r_ref_ff"]))
        out["variants"][vname] = s_out
    out["noSTP_fast2x_osc_bench"] = summarize_group(by_tag, nostp_seeds, "noSTP_fast2x_", R1C_ARMS)
    out["wall_s"] = float(time.time() - t0)
    return out


# --------------------------------------------------------------------------- #
# Control R1-D: Single-factor ablation of flat vs declining NKCC1
# --------------------------------------------------------------------------- #
def run_r1d(seeds: list[int], pool, smoke: bool = False) -> dict:
    t0 = time.time()
    n0 = float(grounding().nkcc1(500.0))
    grid = np.array([GRID[0], GRID[6], GRID[-1]], float) if smoke else GRID
    n_bouts = 1 if smoke else N_BOUTS

    jobs = []
    for arm in R1D_BASES:
        for s in seeds:
            jobs.append((f"R1D_decl_{arm}", s, {"arm": arm, "grid": grid.tolist(), "n_bouts": n_bouts}))
            jobs.append((f"R1D_flat_{arm}", s, {"arm": arm, "grid": grid.tolist(), "n_bouts": n_bouts, "flat_nkcc1_n0": n0}))

    by_tag = _run_pool_checked(pool, jobs, "Control R1-D")

    # Schedule comparison diagnostics
    T_decl, D_decl = make_sched(0.0), make_sched(45.0)
    fg = FlatNKCC1Grounding(grounding(), n0)
    T_flat, D_flat = make_sched(0.0, custom_grounding=fg), make_sched(45.0, custom_grounding=fg)

    return {
        "seeds": seeds,
        "flat_nkcc1_n0": n0,
        "kcc2_midpoint_pcw": float(grounding().kcc2_midpoint_pcw),
        "kcc2_slope": float(grounding().kcc2_slope),
        "schedule_landmarks": {
            "declining_NKCC1": {
                "onset_typ_pcw": sched_onset(T_decl),
                "onset_del45_pcw": sched_onset(D_decl),
                "onset_shift_wk": sched_onset(D_decl) - sched_onset(T_decl),
                "typ_Egaba_pre": [float(x) for x in T_decl.E_gaba(GRID[:7])],
                "del45_Egaba_pre": [float(x) for x in D_decl.E_gaba(GRID[:7])],
                "sum_gain_typ": float(T_decl.plasticity_gain(GRID).sum()),
                "sum_gain_clock45": float(D_decl.plasticity_gain(GRID).sum()),
            },
            "flat_NKCC1": {
                "onset_typ_pcw": sched_onset(T_flat),
                "onset_del45_pcw": sched_onset(D_flat),
                "onset_shift_wk": sched_onset(D_flat) - sched_onset(T_flat),
                "typ_Egaba_pre": [float(x) for x in T_flat.E_gaba(GRID[:7])],
                "del45_Egaba_pre": [float(x) for x in D_flat.E_gaba(GRID[:7])],
                "sum_gain_typ": float(T_flat.plasticity_gain(GRID).sum()),
                "sum_gain_clock45": float(D_flat.plasticity_gain(GRID).sum()),
            },
        },
        "exp70_declining_cross_check_max_abs_diff": _exp70_cross_check(by_tag, seeds, "R1D_decl_", R1D_BASES) if (not smoke and os.path.exists(EXP70_DECL)) else None,
        "declining_NKCC1": summarize_group(by_tag, seeds, "R1D_decl_", R1D_BASES),
        "flat_NKCC1": summarize_group(by_tag, seeds, "R1D_flat_", R1D_BASES),
        "wall_s": float(time.time() - t0),
    }


def _exp70_cross_check(by_tag: dict, seeds: list[int], prefix: str, arms: tuple[str, ...]) -> float:
    e70 = json.load(open(EXP70_DECL))
    emap = {(r["arm"], r["seed"]): r for r in e70["records"]}
    diffs = [
        abs(by_tag[f"{prefix}{arm}"][s]["adult"][m] - emap[(arm, s)]["adult"][m])
        for arm in arms for s in seeds for m in ("mean_selectivity", "rateE", "ei_ratio")
    ]
    return float(max(diffs))


# --------------------------------------------------------------------------- #
# Pre-flight verification checks (pure Python & Numba compatible)
# --------------------------------------------------------------------------- #
def checks() -> bool:
    ok = True

    # 1. Bit-identity of _run_bout_stp at U_rec=0, U_ff=0 with gabaswitch.neuron.run_bout
    net_ref = DevelopmentalNetwork(config=NetworkConfig(), schedule=make_sched(45.0), seed=123)
    net_stp = BiophysicalNetwork(config=NetworkConfig(), schedule=make_sched(45.0), seed=123,
                                 stp_cfg={"U_rec": 0.0, "U_ff": 0.0})
    stim_ref = net_ref.env.bout(20.0, net_ref.cfg.dt, net_ref.rng)
    stim_stp = net_stp.env.bout(20.0, net_stp.cfg.dt, net_stp.rng)
    res_ref = run_bout(net_ref.state, stim_ref, net_ref.schedule.state_at(20.0), net_ref.bio,
                       net_ref._stdp_dict(), net_ref.cfg.dt, seed=42)
    res_stp = run_bout_stp(net_stp.state, stim_stp, net_stp.schedule.state_at(20.0), net_stp.bio,
                           net_stp._stdp_dict(), net_stp.cfg.dt, {"U_rec": 0.0, "U_ff": 0.0}, seed=42)
    c1 = (
        np.array_equal(res_ref["spike_counts"], res_stp["spike_counts"])
        and np.array_equal(res_ref["resp"], res_stp["resp"])
        and np.array_equal(net_ref.state["W_ff"], net_stp.state["W_ff"])
        and abs(res_ref["mean_gE_E"] - res_stp["mean_gE_E"]) == 0.0
    )
    print(f"(1) STP kernel U=0 bit-identical to gabaswitch.neuron.run_bout: {'PASS' if c1 else 'FAIL'}")
    ok &= c1

    # 2. STP steady-state recovery & depletion physics check (non-zero U depletes and recovers monotonically)
    x_ss = stp_steady_state(0.35, 300.0, 8.0)
    c2 = abs(x_ss - 1.0 / 1.84) < 1e-12 and stp_steady_state(0.35, 300.0, 76.4) < 0.15
    net_s = BiophysicalNetwork(config=NetworkConfig(), schedule=make_sched(45.0), seed=1,
                               stp_cfg={"U_rec": 0.35, "tau_rec": 300.0, "r_ref_E": 8.0,
                                        "U_ff": 0.35, "tau_ff": 300.0, "r_ref_ff": 17.786})
    x_init_rec = net_s.state["x_rec"].copy()
    _ = net_s.probe_map(pcw=300.0, repeats=1)
    c2 &= np.array_equal(x_init_rec, net_s.state["x_rec"])
    print(f"(2) STP steady-state calibration & probe state restoration: {'PASS' if c2 else 'FAIL'}")
    ok &= c2

    # 3. Uniform grid STDP normalization identity + clockDM45 exact dose matching
    T = make_sched(0.0)
    D = make_sched(45.0)
    norm = unif_stdp_norm()
    fDM_u = make_clockDM_fn(T, D, GRID_UNIF)
    sum_g = float(np.sum([T.plasticity_gain(a) for a in GRID]))
    sum_u_norm = norm * float(np.sum([T.plasticity_gain(a) for a in GRID_UNIF]))
    sum_dm_norm = norm * float(np.sum([fDM_u(a).plasticity_gain for a in GRID_UNIF]))
    c3 = (len(GRID_UNIF) == 60 and int(np.sum(GRID_UNIF < 46.0)) == 7
          and abs(sum_u_norm - sum_g) < 1e-12 and abs(sum_dm_norm - sum_g) < 1e-12)
    print(f"(3) Uniform 60-age grid STDP normalization & clockDM45 dose identity: {'PASS' if c3 else 'FAIL'}")
    ok &= c3

    # 4. Isotropic prenatal drive exact mean rate match + structured postnatal preservation
    env_std = SensoryEnvironment()
    env_iso = IsotropicPrenatalEnv()
    b_pre = env_iso.bout(20.0, 0.5, np.random.default_rng(1))
    b_post = env_iso.bout(50.0, 0.5, np.random.default_rng(1))
    ref_mean = float(np.mean(env_std._bump(0.0, env_std.peak_rate * env_std.spont_rate_frac)))
    c4 = (np.allclose(b_pre["stim_frames"], ref_mean)
          and float(np.ptp(b_pre["stim_frames"])) == 0.0
          and float(np.std(b_post["stim_frames"])) > 10.0)
    print(f"(4) Isotropic prenatal drive uniform (<46) & structured (>=46): {'PASS' if c4 else 'FAIL'}")
    ok &= c4

    # 5. Single-factor flat NKCC1 ablation preserves KCC2 identically while holding NKCC1 flat
    g = grounding()
    n0 = float(g.nkcc1(500.0))
    fg = FlatNKCC1Grounding(g, n0)
    c5 = (np.allclose(fg.kcc2(GRID, 0.0), g.kcc2(GRID, 0.0))
          and np.allclose(fg.kcc2(GRID, 45.0), g.kcc2(GRID, 45.0))
          and np.all(fg.nkcc1(GRID) == n0))
    print(f"(5) Flat NKCC1 single-factor ablation preserves KCC2 midpoint/slope/delay: {'PASS' if c5 else 'FAIL'}")
    ok &= c5

    # 6. Schedule delay-0 identity across all rules
    c6 = True
    for arm in ("lag0", "mix0", "lagLR0", "dose0", "clockDM0"):
        sc, fn = build_arm_schedule(arm, GRID_UNIF)
        for a in GRID_UNIF[:10]:
            s_a, t_a = fn(a), T.state_at(a)
            c6 &= (abs(s_a.plasticity_gain - t_a.plasticity_gain) < 1e-12 and s_a.E_gaba == t_a.E_gaba)
    print(f"(6) Delay-0 rule identities match typical: {'PASS' if c6 else 'FAIL'}")
    ok &= c6

    # 7. BiophysicalNetwork(stp_cfg=None) matches DevelopmentalNetwork bit-for-bit over 2-age develop()
    g2 = np.array([GRID[0], GRID[-1]], float)
    n_base = DevelopmentalNetwork(config=NetworkConfig(), schedule=make_sched(45.0), seed=77)
    n_bio = BiophysicalNetwork(config=NetworkConfig(), schedule=make_sched(45.0), seed=77, stp_cfg=None)
    h_base = n_base.develop(g2, n_bouts=1, probe=True)
    h_bio = n_bio.develop(g2, n_bouts=1, probe=True)
    c7 = (np.array_equal(h_base["mean_selectivity"], h_bio["mean_selectivity"])
          and np.array_equal(h_base["rateE"], h_bio["rateE"])
          and np.array_equal(n_base.state["W_ff"], n_bio.state["W_ff"]))
    print(f"(7) BiophysicalNetwork(stp_cfg=None) bit-identical to DevelopmentalNetwork: {'PASS' if c7 else 'FAIL'}")
    ok &= c7

    return bool(ok)


def main():
    ap = argparse.ArgumentParser(description="Developmental Neurobiology & Biophysical Controls (exp72a)")
    ap.add_argument("--checks", action="store_true", help="Run fast bit-identity and math checks only")
    ap.add_argument("--smoke", action="store_true", help="Run tiny 2-seed, 3-age smoke test to /tmp/exp72a_smoke.json")
    ap.add_argument("--control", default="all", choices=["r1a", "r1b", "r1c", "r1d", "all"])
    ap.add_argument("--r1b-grid-only", action="store_true", help="Run R1-B on GRID only (skipping uniform grid)")
    ap.add_argument("--workers", type=int, default=N_WORKERS_DEFAULT)
    args = ap.parse_args()

    if args.checks:
        sys.exit(0 if checks() else 1)

    assert not any(k.startswith("GABASWITCH_") for k in os.environ), "GABASWITCH_* environment variables must be unset"
    assert grounding().provenance == "brainspan-genes", grounding().provenance

    t0 = time.time()
    out_path = "/tmp/exp72a_smoke.json" if args.smoke else OUT_JSON
    existing = json.load(open(out_path)) if (not args.smoke and os.path.exists(out_path)) else {
        "experiment": "exp72a_biophysics_controls",
        "have_numba": bool(HAVE_NUMBA),
    }

    seeds = declared_seeds(20)
    if args.smoke:
        seeds = seeds[:2]

    with mp.get_context("fork").Pool(args.workers) as pool:
        if args.control in ("r1a", "all"):
            print(f"[exp72a] Running Control R1-A (uniform chronological grid + dose-norm STDP, {len(seeds)} seeds)...", flush=True)
            existing["control_r1a"] = run_r1a(seeds, pool, smoke=args.smoke)
            _atomic_dump(existing, out_path)
            print(f"[exp72a] R1-A done in {existing['control_r1a']['wall_s']:.1f}s", flush=True)

        if args.control in ("r1b", "all"):
            print(f"[exp72a] Running Control R1-B (unstructured isotropic prenatal drive, {len(seeds)} seeds)...", flush=True)
            existing["control_r1b"] = run_r1b(seeds, pool, smoke=args.smoke, include_unif=(not args.r1b_grid_only))
            _atomic_dump(existing, out_path)
            print(f"[exp72a] R1-B done in {existing['control_r1b']['wall_s']:.1f}s", flush=True)

        if args.control in ("r1c", "all"):
            print(f"[exp72a] Running Control R1-C (Tsodyks-Markram STP + 20-substep homeostasis, {len(seeds)} seeds)...", flush=True)
            existing["control_r1c"] = run_r1c(seeds, pool, smoke=args.smoke)
            _atomic_dump(existing, out_path)
            print(f"[exp72a] R1-C done in {existing['control_r1c']['wall_s']:.1f}s", flush=True)

        if args.control in ("r1d", "all"):
            print(f"[exp72a] Running Control R1-D (single-factor flat vs declining NKCC1 ablation, {len(seeds)} seeds)...", flush=True)
            existing["control_r1d"] = run_r1d(seeds, pool, smoke=args.smoke)
            _atomic_dump(existing, out_path)
            print(f"[exp72a] R1-D done in {existing['control_r1d']['wall_s']:.1f}s", flush=True)

    existing["total_wall_s"] = float(time.time() - t0)
    _atomic_dump(existing, out_path)
    print(f"[exp72a] SAVED -> {out_path} in {existing['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
