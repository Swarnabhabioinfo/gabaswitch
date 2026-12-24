"""Cell-type-specific inhibition: PV+ (fast, perisomatic) vs SST+ (slow, dendritic).

The single generic interneuron pool of the core model is refined here into the two
cardinal cortical interneuron classes, because they play mechanistically distinct
roles and only one of them paces gamma:

  * PV+  fast-spiking basket cells -- perisomatic inhibition, FAST GABA_A
    (tau ~ 5 ms). The reciprocal E<->PV loop generates PING gamma (~40 Hz), the
    rhythm most consistently disrupted in autism EEG/MEG.
  * SST+ Martinotti cells -- dendritic inhibition, SLOW GABA_A (tau ~ 20 ms);
    controls feedforward gain, does not pace gamma.

The developmental E_GABA switch (from the same BrainSpan-grounded schedule the rest
of the model uses) is applied to the **perisomatic PV->E synapse** -- the inhibition
that must be fast *and* hyperpolarising to pace gamma. Delaying the KCC2 switch on
this pathway (``kcc2_delay_pv``) keeps perisomatic inhibition weak/depolarising
through development and so degrades gamma. This is an explicit, testable account of
the autism gamma biomarker, built on the project's one-delay mechanism.

Modelling assumption (stated honestly): we localise the delayed chloride switch to
the perisomatic PV->E pathway. This is a deliberate simplification of the true
cell-type-resolved KCC2 biology, chosen because perisomatic inhibition is the
dominant gamma pacemaker; the SST->E and PV->PV reversals use the undelayed schedule.

This module is self-contained and does NOT alter the validated single-pool core.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .brainspan import BrainSpanGrounding
from .developmental import DevelopmentalSchedule

__all__ = ["CellTypeConfig", "build_network", "simulate", "gamma_power"]


@dataclass
class CellTypeConfig:
    N_E: int = 200
    N_PV: int = 40
    N_SST: int = 20
    N_VIP: int = 0           # VIP+ disinhibitory cells (0 = original PV/SST model)
    # membrane (conductance-based LIF; same units as BiophysConfig)
    C: float = 200.0
    gL: float = 10.0
    EL: float = -65.0
    E_exc: float = 0.0
    V_th: float = -50.0
    V_reset: float = -60.0
    tau_ref: float = 2.0
    # synaptic time constants (ms): PV fast, SST slow -- the defining contrast
    tau_ampa: float = 5.0
    tau_gaba_pv: float = 5.0
    tau_gaba_sst: float = 20.0
    tau_gaba_vip: float = 10.0   # VIP->SST (fast-ish)
    # connection probabilities
    p_ee: float = 0.02
    p_epv: float = 0.25
    p_esst: float = 0.20
    p_pve: float = 0.30
    p_pvpv: float = 0.30
    p_sste: float = 0.25
    p_evip: float = 0.20         # E->VIP
    p_vipsst: float = 0.30       # VIP->SST (the disinhibitory link)
    # synaptic weights (nS)
    w_ee: float = 1.4
    w_epv: float = 3.2      # strong E->PV drive (paces PING)
    w_esst: float = 1.6
    w_pve: float = 5.0      # strong fast perisomatic PV->E
    w_pvpv: float = 3.0
    w_sste: float = 3.2
    w_evip: float = 2.0
    w_vipsst: float = 5.0   # VIP strongly inhibits SST -> disinhibits E dendrites
    # drive (tuned so the mature typical network sits in a clean ~40-50 Hz PING
    # regime: E ~4 Hz, PV ~24 Hz, SST quiet)
    I_bg_E: float = 200.0
    I_bg_PV: float = 70.0
    I_bg_SST: float = 40.0
    I_bg_VIP: float = 40.0
    sigma_bg: float = 40.0
    # E_GABA endpoints for PV->PV / SST reversals when not delayed (mV)
    E_gaba_pv_pv: float = -70.0


def build_network(cfg: CellTypeConfig, seed: int = 0):
    """Sparse random conductance connectivity between E, PV, SST (and VIP) pools."""
    rng = np.random.default_rng(seed)
    NE, NP, NS, NV = cfg.N_E, cfg.N_PV, cfg.N_SST, cfg.N_VIP

    def conn(n_pre, n_post, p, w):
        return (rng.random((n_post, n_pre)) < p).astype(np.float64) * w

    W = {
        "EE": conn(NE, NE, cfg.p_ee, cfg.w_ee),        # E->E  (post x pre)
        "EPV": conn(NE, NP, cfg.p_epv, cfg.w_epv),     # E->PV
        "ESST": conn(NE, NS, cfg.p_esst, cfg.w_esst),  # E->SST
        "PVE": conn(NP, NE, cfg.p_pve, cfg.w_pve),     # PV->E (fast perisomatic)
        "PVPV": conn(NP, NP, cfg.p_pvpv, cfg.w_pvpv),  # PV->PV
        "SSTE": conn(NS, NE, cfg.p_sste, cfg.w_sste),  # SST->E (slow dendritic)
    }
    if NV:
        W["EVIP"] = conn(NE, NV, cfg.p_evip, cfg.w_evip)     # E->VIP
        W["VIPSST"] = conn(NV, NS, cfg.p_vipsst, cfg.w_vipsst)  # VIP->SST (disinhibition)
    return W


def _egaba(pcw, delay_weeks, grounding):
    """E_GABA (mV) at ``pcw`` with a KCC2 delay, from the validated schedule."""
    sch = DevelopmentalSchedule(grounding=grounding, kcc2_delay_weeks=float(delay_weeks))
    return float(sch.state_at(float(pcw)).E_gaba)


def simulate(cfg: CellTypeConfig, W, pcw: float, kcc2_delay_pv: float = 0.0,
             grounding: BrainSpanGrounding = None, T_ms: float = 1600.0,
             dt: float = 0.25, seed: int = 0, warmup_ms: float = 300.0,
             e_gaba_pve: float = None):
    """Run the E/PV/SST conductance network at a developmental age.

    ``kcc2_delay_pv`` delays the KCC2 switch on the perisomatic PV->E reversal.
    ``e_gaba_pve`` (mV), if given, overrides that reversal directly -- used to
    characterise gamma as a function of the perisomatic reversal potential.
    Returns the E-population LFP proxy (summed synaptic current onto E), the
    binned E rate, and mean firing rates.
    """
    if grounding is None:
        grounding = BrainSpanGrounding()
    rng = np.random.default_rng(seed)
    NE, NP, NS, NV = cfg.N_E, cfg.N_PV, cfg.N_SST, cfg.N_VIP
    N = NE + NP + NS + NV
    n_steps = int(T_ms / dt)
    n_warm = int(warmup_ms / dt)

    # developmental reversal potentials
    E_gaba_pve = (float(e_gaba_pve) if e_gaba_pve is not None
                  else _egaba(pcw, kcc2_delay_pv, grounding))  # perisomatic PV->E
    E_gaba_sste = _egaba(pcw, 0.0, grounding)            # SST->E (undelayed)
    E_gaba_pvpv = cfg.E_gaba_pv_pv

    # state
    V = np.full(N, cfg.EL) + rng.normal(0, 3, N)
    gE = np.zeros(N)          # excitatory (AMPA) conductance onto every cell
    g_pv = np.zeros(N)        # fast inhibitory conductance FROM PV onto every cell
    g_sst = np.zeros(NE)      # slow inhibitory conductance FROM SST onto E cells
    g_vip = np.zeros(NS)      # inhibitory conductance FROM VIP onto SST cells
    ref = np.zeros(N, dtype=int)
    n_ref = int(round(cfg.tau_ref / dt))

    d_ampa = np.exp(-dt / cfg.tau_ampa)
    d_pv = np.exp(-dt / cfg.tau_gaba_pv)
    d_sst = np.exp(-dt / cfg.tau_gaba_sst)
    d_vip = np.exp(-dt / cfg.tau_gaba_vip)
    E_gaba_vipsst = cfg.E_gaba_pv_pv          # VIP->SST reversal (mature)
    I_bg = np.concatenate([np.full(NE, cfg.I_bg_E), np.full(NP, cfg.I_bg_PV),
                           np.full(NS, cfg.I_bg_SST), np.full(NV, cfg.I_bg_VIP)])

    eE, ePV = slice(0, NE), slice(NE, NE + NP)
    eSST, eVIP = slice(NE + NP, NE + NP + NS), slice(NE + NP + NS, N)
    lfp = np.zeros(n_steps)
    rE = np.zeros(n_steps)
    sc = np.zeros(N)

    for k in range(n_steps):
        # inhibitory reversal per postsynaptic cell: PV-mediated uses the (delayed)
        # perisomatic reversal for E targets and PV->PV reversal for PV targets
        Egaba_pv_vec = np.empty(N)
        Egaba_pv_vec[eE] = E_gaba_pve
        Egaba_pv_vec[ePV] = E_gaba_pvpv
        Egaba_pv_vec[eSST] = E_gaba_pvpv

        I_syn = (cfg.gL * (cfg.EL - V) + gE * (cfg.E_exc - V)
                 + g_pv * (Egaba_pv_vec - V) + I_bg)
        I_syn[eE] += g_sst * (E_gaba_sste - V[eE])          # slow dendritic onto E
        if NV:
            I_syn[eSST] += g_vip * (E_gaba_vipsst - V[eSST])  # VIP inhibits SST
        noise = cfg.sigma_bg * np.sqrt(dt) * rng.standard_normal(N)
        Vn = V + (I_syn * dt + noise) / cfg.C

        active = ref <= 0
        Vn = np.where(active, Vn, cfg.V_reset)
        spk = active & (Vn >= cfg.V_th)
        Vn[spk] = cfg.V_reset
        ref[spk] = n_ref
        ref[~spk] -= 1
        V = Vn

        se = spk[eE]; sp = spk[ePV]; ss = spk[eSST]
        # deliver conductances (post += W[:, pre] @ spikes_pre)
        gE[eE] += W["EE"] @ se
        gE[ePV] += W["EPV"] @ se
        gE[eSST] += W["ESST"] @ se
        g_pv[eE] += W["PVE"] @ sp
        g_pv[ePV] += W["PVPV"] @ sp
        g_sst += W["SSTE"] @ ss
        if NV:
            sv = spk[eVIP]
            gE[eVIP] += W["EVIP"] @ se       # E drives VIP
            g_vip += W["VIPSST"] @ sv        # VIP inhibits SST (disinhibits E)
            g_vip *= d_vip

        gE *= d_ampa; g_pv *= d_pv; g_sst *= d_sst
        sc += spk
        # LFP proxy: net synaptic current magnitude onto E (standard proxy)
        lfp[k] = np.sum(np.abs(gE[eE] * (cfg.E_exc - V[eE]))
                        + np.abs(g_pv[eE] * (E_gaba_pve - V[eE]))
                        + np.abs(g_sst * (E_gaba_sste - V[eE])))
        rE[k] = se.sum()

    keep = slice(n_warm, n_steps)
    dur_s = (n_steps - n_warm) * dt / 1000.0
    return {
        "lfp": lfp[keep], "rE": rE[keep], "fs": 1000.0 / dt,
        "rateE": float(sc[eE].sum() / NE / (n_steps * dt / 1000.0)),
        "ratePV": float(sc[ePV].sum() / NP / (n_steps * dt / 1000.0)),
        "rateSST": float(sc[eSST].sum() / NS / (n_steps * dt / 1000.0)),
        "rateVIP": (float(sc[eVIP].sum() / NV / (n_steps * dt / 1000.0)) if NV else 0.0),
        "E_gaba_pve": E_gaba_pve,
    }


def gamma_power(lfp, fs, band=(30.0, 80.0), norm=True):
    """Relative gamma-band power of the LFP proxy (Welch PSD)."""
    from scipy.signal import welch
    lfp = np.asarray(lfp, float)
    lfp = lfp - lfp.mean()
    nperseg = min(len(lfp), int(fs * 0.5))          # 0.5 s windows
    f, P = welch(lfp, fs=fs, nperseg=nperseg)
    g = (f >= band[0]) & (f <= band[1])
    tot = (f >= 2.0) & (f <= 120.0)
    gp = np.trapz(P[g], f[g])
    if norm:
        gp = gp / (np.trapz(P[tot], f[tot]) + 1e-12)
    fpk = f[g][np.argmax(P[g])] if g.sum() else np.nan
    return {"gamma": float(gp), "peak_hz": float(fpk), "f": f, "P": P}
