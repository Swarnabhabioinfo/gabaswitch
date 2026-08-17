"""Conductance-based LIF spiking core with a developmentally dynamic E_GABA.

Why conductance-based (not current-based like the classic Brunel model)?  The
whole phenomenon here is the *sign* of the GABA_A current flipping as the
reversal potential ``E_gaba`` crosses the membrane potential.  That can only be
captured if inhibition enters as a conductance ``g_I * (E_gaba - V)``: when
``E_gaba`` sits above ``V`` (immature, high [Cl-]_i) GABA depolarises and can
even drive spikes; when it drops below ``V`` (mature) GABA hyperpolarises.  A
current-based synapse has a fixed sign and cannot express the switch.

One call to :func:`run_bout` simulates a short stretch of neural time (an epoch
of a few hundred ms to seconds) with the developmental variables held constant
at their value for that post-conception age.  The slow schedule
(:mod:`gabaswitch.developmental`) sets ``E_gaba``, the GABAergic conductance
scale, the recurrent-excitation gain and the critical-period plasticity gain
for each bout; the network object stitches thousands of such bouts into a full
developmental trajectory.

Plasticity in the core is pair-based STDP (Song, Miller & Abbott, 2000) on the
**feedforward** input->E synapses -- the substrate on which sensory receptive
fields / feature maps form.  Recurrent E->E plasticity and structural pruning
are handled between bouts in :mod:`gabaswitch.plasticity` (they need the whole
co-activation matrix, not spike-time pairs).

The inner loop is JIT-compiled with numba when available and falls back to the
identical pure-numpy function otherwise (use a smaller/shorter network then).
"""

from __future__ import annotations

import numpy as np

from .utils import HAVE_NUMBA

__all__ = ["run_bout", "BiophysConfig"]


class BiophysConfig:
    """Biophysical constants for the conductance-based LIF neurons.

    Units: capacitance pF, conductance nS, potential mV, current pA, time ms.
    With these units ``g*(E - V)`` is in pA and ``I*dt/C`` is in mV.
    """

    def __init__(self,
                 C: float = 200.0, gL: float = 10.0, EL: float = -65.0,
                 E_exc: float = 0.0, V_th: float = -50.0, V_reset: float = -60.0,
                 tau_ref_E: float = 3.0, tau_ref_I: float = 2.0,
                 tau_ampa: float = 5.0, tau_gaba: float = 10.0,
                 I_bg_E: float = 45.0, I_bg_I: float = 140.0,
                 sigma_bg: float = 35.0,
                 delay: float = 1.5):
        self.C, self.gL, self.EL = C, gL, EL
        self.E_exc, self.V_th, self.V_reset = E_exc, V_th, V_reset
        self.tau_ref_E, self.tau_ref_I = tau_ref_E, tau_ref_I
        self.tau_ampa, self.tau_gaba = tau_ampa, tau_gaba
        self.I_bg_E, self.I_bg_I = I_bg_E, I_bg_I
        self.sigma_bg = sigma_bg
        self.delay = delay


def _run_bout(N_E, N_I, N_in,
              W_ff, ff_mask,             # (N_E, N_in) plastic feedforward + connectivity mask
              rec_indptr, rec_targets, rec_w, rec_src_exc,  # recurrent CSR out-edges
              stim_frames, frame_steps, pattern_of_frame,   # stimulus schedule
              V, gE, gI, ref, apre_in, apost,               # persistent state (modified)
              theta,                     # (N,) per-cell adaptive threshold offset
              # biophysics
              C, gL, EL, E_exc, E_gaba, V_th, V_reset,
              ref_E, ref_I, decay_ampa, decay_gaba,
              I_bg_E, I_bg_I, sigma_bg,
              gaba_scale, exc_rec_gain, ff_to_gI_frac,
              # STDP
              eta, A_plus, A_minus, decay_pre, decay_post, wmax_ff,
              # bookkeeping
              D_steps, dt, n_steps, n_patterns):
    """Core integration loop.  Returns response matrix, spike counts and rates.

    Kept free of Python objects so numba can compile it.  ``rec_src_exc[j]`` is
    1 if recurrent source ``j`` is excitatory.  Recurrent spikes are delivered
    ``D_steps`` later through a ring buffer; feedforward input spikes are
    delivered instantaneously.
    """
    N = N_E + N_I
    ring = np.zeros((D_steps, N), dtype=np.uint8)

    resp = np.zeros((N_E, n_patterns))
    popE = np.zeros(n_steps)
    popI = np.zeros(n_steps)
    gE_sum_E = 0.0     # time-integrated excitatory conductance onto E cells
    gI_sum_E = 0.0     # time-integrated inhibitory conductance onto E cells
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
                    for e in range(rec_indptr[j], rec_indptr[j + 1]):
                        gE[rec_targets[e]] += rec_w[e] * exc_rec_gain
                else:
                    for e in range(rec_indptr[j], rec_indptr[j + 1]):
                        gI[rec_targets[e]] += rec_w[e] * gaba_scale
                ring[slot, j] = 0

        # (2) feedforward input spikes -> deliver conductance + STDP LTD
        for jj in range(N_in):
            rate = stim_frames[frame, jj]
            if rate > 0.0 and np.random.random() < rate * dt / 1000.0:
                apre_in[jj] += 1.0
                # deliver onto connected E cells; depress synapses onto
                # recently-active E cells (spike-timing LTD)
                for i in range(N_E):
                    if ff_mask[i, jj] == 0:
                        continue
                    gE[i] += W_ff[i, jj]
                    w = W_ff[i, jj] - eta * A_minus * apost[i]
                    if w < 0.0:
                        w = 0.0
                    W_ff[i, jj] = w
                # weak fixed feedforward drive onto I cells (feedforward inhibition)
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
            # background current + white-noise (Euler-Maruyama: the sqrt(dt)
            # Wiener increment enters V as noise/C, NOT noise*dt/C, so the
            # stationary voltage-noise amplitude is invariant to the timestep)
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
                    apost[i] += 1.0
                    resp[i, pat] += 1.0
                    # STDP LTP: potentiate connected feedforward synapses by the
                    # presynaptic trace
                    for jj in range(N_in):
                        if ff_mask[i, jj] == 0:
                            continue
                        w = W_ff[i, jj] + eta * A_plus * apre_in[jj]
                        if w > wmax_ff:
                            w = wmax_ff
                        W_ff[i, jj] = w
                else:
                    nI += 1

        # (4) decay conductances and STDP traces
        for i in range(N):
            gE[i] *= decay_ampa
            gI[i] *= decay_gaba
        for jj in range(N_in):
            apre_in[jj] *= decay_pre
        for i in range(N_E):
            apost[i] *= decay_post

        popE[k] = nE
        popI[k] = nI

    denomE = n_steps * N_E
    mean_gE_E = gE_sum_E / denomE
    mean_gI_E = gI_sum_E / denomE
    return resp, spike_counts, popE, popI, mean_gE_E, mean_gI_E


if HAVE_NUMBA:  # pragma: no cover - compilation path
    import numba

    _run_bout = numba.njit(_run_bout, cache=True, fastmath=True)


def run_bout(net_state, stim, dev_state, bio: BiophysConfig,
             stdp, dt: float, seed=None):
    """Python wrapper around the JIT core.

    Parameters
    ----------
    net_state : dict
        Persistent arrays defining the network and its state.  Required keys:
        ``N_E, N_I, N_in, W_ff, rec_indptr, rec_targets, rec_w, rec_src_exc,
        V, gE, gI, ref, apre_in, apost``.  ``W_ff`` and the state arrays are
        modified in place across bouts.
    stim : dict
        ``stim_frames`` (n_frames, N_in) input rates in Hz, ``frame_steps``
        (int), ``pattern_of_frame`` (n_frames,), ``n_patterns`` (int).
    dev_state : DevelopmentalState
        Supplies ``E_gaba``, ``gaba_syn_scale``, ``exc_recurrent_gain`` and the
        critical-period ``plasticity_gain`` for this bout.
    bio : BiophysConfig
    stdp : dict
        ``A_plus, A_minus, tau_pre, tau_post, wmax_ff, ff_to_gI_frac``.

    Returns a dict of readouts for this bout (see keys at the bottom).
    """
    if seed is not None:
        from .utils import seed_numba
        seed_numba(int(seed))
        np.random.seed(int(seed) % (2 ** 31 - 1))

    N_E = net_state["N_E"]; N_I = net_state["N_I"]; N_in = net_state["N_in"]
    stim_frames = np.ascontiguousarray(stim["stim_frames"], dtype=np.float64)
    frame_steps = int(stim["frame_steps"])
    pattern_of_frame = np.ascontiguousarray(stim["pattern_of_frame"], dtype=np.int64)
    n_patterns = int(stim["n_patterns"])
    n_steps = int(stim_frames.shape[0] * frame_steps)

    ref_E = int(round(bio.tau_ref_E / dt))
    ref_I = int(round(bio.tau_ref_I / dt))
    decay_ampa = float(np.exp(-dt / bio.tau_ampa))
    decay_gaba = float(np.exp(-dt / bio.tau_gaba))
    decay_pre = float(np.exp(-dt / stdp["tau_pre"]))
    decay_post = float(np.exp(-dt / stdp["tau_post"]))
    D_steps = max(1, int(round(bio.delay / dt)))

    resp, spike_counts, popE, popI, mean_gE_E, mean_gI_E = _run_bout(
        N_E, N_I, N_in,
        net_state["W_ff"], net_state["ff_mask"],
        net_state["rec_indptr"], net_state["rec_targets"],
        net_state["rec_w"], net_state["rec_src_exc"],
        stim_frames, frame_steps, pattern_of_frame,
        net_state["V"], net_state["gE"], net_state["gI"], net_state["ref"],
        net_state["apre_in"], net_state["apost"], net_state["theta"],
        bio.C, bio.gL, bio.EL, bio.E_exc, float(dev_state.E_gaba),
        bio.V_th, bio.V_reset, ref_E, ref_I, decay_ampa, decay_gaba,
        bio.I_bg_E, bio.I_bg_I, bio.sigma_bg,
        float(dev_state.gaba_syn_scale), float(dev_state.exc_recurrent_gain),
        float(stdp["ff_to_gI_frac"]),
        float(dev_state.plasticity_gain), float(stdp["A_plus"]),
        float(stdp["A_minus"]), decay_pre, decay_post, float(stdp["wmax_ff"]),
        D_steps, dt, n_steps, n_patterns)

    dur_s = n_steps * dt / 1000.0
    rateE = float(spike_counts[:N_E].sum() / N_E / dur_s)
    rateI = float(spike_counts[N_E:].sum() / N_I / dur_s)
    return {
        "resp": resp,                    # (N_E, n_patterns) spikes per pattern
        "spike_counts": spike_counts,
        "popE": popE, "popI": popI,      # per-step E / I spike counts
        "rateE": rateE, "rateI": rateI,  # mean firing rates (Hz)
        "mean_gE_E": mean_gE_E,          # mean exc conductance onto E cells
        "mean_gI_E": mean_gI_E,          # mean inh conductance onto E cells
        "dur_s": dur_s, "fs": 1000.0 / dt,
    }
