"""The developmental schedule: pcw -> biophysical / plasticity state.

This module is the slow-timescale backbone of the model.  It converts a
post-conception age (pcw) into the handful of quantities the fast spiking core
needs, all driven by the BrainSpan-grounded chloride machinery:

* ``E_gaba``            -- the GABA_A reversal potential (mV).  Depolarising
                          (~-45 mV) while NKCC1 dominates, hyperpolarising
                          (~-75 mV) once KCC2 takes over.  **The developmental
                          switch.**
* ``gaba_syn_scale``    -- maturation of GABAergic synaptic conductance.  Weak
                          early (sparse/immature interneurons), strong late.
* ``inhib_maturation``  -- functional inhibition in [0, 1]; combines the driving
                          force (E_gaba below rest) and the conductance scale.
* ``plasticity_gain``   -- the critical-period envelope.  Following Hensch
                          (2005), the window *opens* as inhibition matures
                          through mid-level and *closes* as it saturates, so it
                          is a bell curve over inhibitory maturation.
* ``pruning_rate``      -- developmentally scheduled structural pruning; low
                          prenatally, ramps up through infancy/childhood.
* ``exc_recurrent_gain``-- scale on recurrent excitatory efficacy.

Three ASD-relevant knobs perturb the schedule:

* ``kcc2_delay_weeks``  -- **the Project-1 novelty**: delays the whole KCC2 /
                          functional-inhibition maturation, prolonging the
                          depolarising-GABA regime through the critical window.
* ``pruning_deficit``   -- <1 slows structural pruning (excess weak synapses /
                          high local recurrent connectivity).
* ``exc_gain``          -- >1 elevates recurrent glutamatergic drive.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .brainspan import BrainSpanGrounding
from .utils import minmax

__all__ = ["DevelopmentalState", "DevelopmentalSchedule", "PHENOTYPES"]

# Biophysical anchors for the GABA_A reversal potential (mV).
E_GABA_IMMATURE = -40.0   # depolarising: E_gaba above rest and spike threshold
E_GABA_MATURE = -75.0     # hyperpolarising: below rest


@dataclass
class DevelopmentalState:
    """Snapshot of the developmental variables at one age."""

    pcw: float
    E_gaba: float             # mV
    gaba_syn_scale: float     # [gaba_min, 1]
    inhib_maturation: float   # [0, 1]
    plasticity_gain: float    # [0, 1] critical-period envelope
    pruning_rate: float       # [0, 1] fraction-scale per bout
    exc_recurrent_gain: float
    chloride_maturation: float  # [0, 1] raw KCC2/(KCC2+NKCC1)


@dataclass
class DevelopmentalSchedule:
    """Maps age -> :class:`DevelopmentalState`, with ASD perturbations.

    Parameters
    ----------
    grounding : BrainSpanGrounding | None
        Source of the chloride-machinery trajectories; constructed by default.
    kcc2_delay_weeks : float
        Weeks by which KCC2 / functional-inhibition maturation is delayed.
    pruning_deficit : float
        Multiplier on the pruning rate (<1 == impaired pruning).
    exc_gain : float
        Multiplier on recurrent excitatory efficacy (>1 == hyperexcitable).
    gaba_min : float
        Floor on GABAergic conductance maturation at the immature extreme.
    eta_peak : float
        Peak value of the critical-period plasticity envelope.
    m_open, k_open : float
        The window's *permissive* gate: plasticity opens as inhibitory
        maturation ``m`` rises through ``m_open`` (steepness ``k_open``).
        Following Hensch (2005), maturation of inhibition is what triggers
        critical-period onset.
    brake_close_pcw, k_brake : float
        The window's *age-locked brake*: an experience-independent structural
        closure (PNNs, myelin, Lynx1...) that shuts plasticity down around
        ``brake_close_pcw`` **regardless of inhibitory state**.  This is what
        makes a *delayed* window collide with a closing brake and leaves the
        deficit permanent -- late inhibitory maturation can no longer reopen it.
    prune_onset_pcw, prune_slope : float
        Logistic ramp controlling when structural pruning switches on.
    """

    grounding: BrainSpanGrounding = None
    kcc2_delay_weeks: float = 0.0
    pruning_deficit: float = 1.0
    exc_gain: float = 1.0
    gaba_min: float = 0.40
    e_gaba_immature: float = E_GABA_IMMATURE   # depolarising (immature, high [Cl-]_i)
    e_gaba_mature: float = E_GABA_MATURE       # hyperpolarising (mature)
    eta_peak: float = 1.0
    m_open: float = 0.40
    k_open: float = 9.0
    brake_close_pcw: float = 60.0
    k_brake: float = 4.5
    prune_onset_pcw: float = 46.0     # pruning ramps up around term birth
    prune_slope: float = 2.5
    label: str = "typical"

    # cached normalisation of the inhibitory-maturation envelope
    _m_lo: float = field(default=0.0, repr=False)
    _m_hi: float = field(default=1.0, repr=False)

    def __post_init__(self):
        if self.grounding is None:
            self.grounding = BrainSpanGrounding()

    # ------------------------------------------------------------------ #
    def E_gaba(self, pcw):
        """GABA_A reversal potential (mV) at ``pcw`` (scalar or array)."""
        c = self.grounding.chloride_maturation(pcw, delay_weeks=self.kcc2_delay_weeks)
        return self.e_gaba_immature + (self.e_gaba_mature - self.e_gaba_immature) * c

    def gaba_syn_scale(self, pcw):
        """GABAergic conductance maturation in ``[gaba_min, 1]``."""
        k = self.grounding.kcc2(pcw, delay_weeks=self.kcc2_delay_weeks)
        return self.gaba_min + (1.0 - self.gaba_min) * k

    def inhib_maturation(self, pcw):
        """Functional inhibition in [0, 1].

        Indexed by the chloride-maturation ratio KCC2/(KCC2+NKCC1), which blends
        the KCC2 rise and NKCC1 fall into a single measure of how
        mature/hyperpolarising the GABAergic system is (it co-varies with both
        the hyperpolarising driving force and, via ``gaba_syn_scale``, the
        conductance).  Delayed by ``kcc2_delay_weeks``.
        """
        return self.grounding.chloride_maturation(
            pcw, delay_weeks=self.kcc2_delay_weeks)

    def brake(self, pcw):
        """Age-locked structural brake in [0, 1]: 1 open, 0 permanently closed."""
        pcw = np.asarray(pcw, dtype=float)
        z = np.clip(self.k_brake * (np.log2(np.maximum(pcw, 1e-3))
                                    - np.log2(self.brake_close_pcw)), -60.0, 60.0)
        return 1.0 - 1.0 / (1.0 + np.exp(-z))

    def open_gate(self, pcw):
        """Permissive gate in [0, 1]: rises as functional inhibition matures."""
        m = np.asarray(self.inhib_maturation(pcw), dtype=float)
        z = np.clip(self.k_open * (m - self.m_open), -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-z))

    def plasticity_gain(self, pcw):
        """Critical-period plasticity in ``[0, eta_peak]``.

        The product of two gates (Hensch, 2005): a *permissive* gate that opens
        as inhibition matures and an *age-locked brake* that closes the window
        structurally.  A KCC2 delay slides the permissive gate rightward; if it
        opens after the brake has fallen, plasticity never fully engages and the
        resulting miswiring is permanent -- the model's central prediction.
        """
        return self.eta_peak * self.open_gate(pcw) * self.brake(pcw)

    def pruning_rate(self, pcw):
        """Structural-pruning rate in [0, 1], scaled by ``pruning_deficit``.

        Logistic ramp: near zero prenatally, rising through infancy/childhood.
        """
        pcw = np.asarray(pcw, dtype=float)
        z = np.clip(self.prune_slope * (np.log2(np.maximum(pcw, 1e-3))
                                        - np.log2(self.prune_onset_pcw)),
                    -60.0, 60.0)
        ramp = 1.0 / (1.0 + np.exp(-z))
        return self.pruning_deficit * ramp

    def exc_recurrent_gain(self, pcw):
        """Recurrent excitatory efficacy scale (constant ``exc_gain`` here)."""
        return np.full_like(np.asarray(pcw, dtype=float), self.exc_gain)

    # ------------------------------------------------------------------ #
    def state_at(self, pcw) -> DevelopmentalState:
        """Return the full :class:`DevelopmentalState` at a single age."""
        return DevelopmentalState(
            pcw=float(pcw),
            E_gaba=float(self.E_gaba(pcw)),
            gaba_syn_scale=float(self.gaba_syn_scale(pcw)),
            inhib_maturation=float(self.inhib_maturation(pcw)),
            plasticity_gain=float(self.plasticity_gain(pcw)),
            pruning_rate=float(self.pruning_rate(pcw)),
            exc_recurrent_gain=float(self.exc_recurrent_gain(pcw)),
            chloride_maturation=float(
                self.grounding.chloride_maturation(
                    pcw, delay_weeks=self.kcc2_delay_weeks)),
        )

    def grid(self, pcw_array) -> dict:
        """Vectorised trajectories over a pcw grid (for plotting/analysis)."""
        pcw = np.asarray(pcw_array, dtype=float)
        return {
            "pcw": pcw,
            "E_gaba": self.E_gaba(pcw),
            "gaba_syn_scale": self.gaba_syn_scale(pcw),
            "inhib_maturation": self.inhib_maturation(pcw),
            "plasticity_gain": self.plasticity_gain(pcw),
            "pruning_rate": self.pruning_rate(pcw),
            "chloride_maturation": self.grounding.chloride_maturation(
                pcw, delay_weeks=self.kcc2_delay_weeks),
            "kcc2": self.grounding.kcc2(pcw, delay_weeks=self.kcc2_delay_weeks),
            "nkcc1": self.grounding.nkcc1(pcw),
        }


# ---------------------------------------------------------------------- #
# Phenotype presets.  A shared BrainSpanGrounding can be injected so several
# phenotypes reuse one fit (see network.make_phenotype).
# ---------------------------------------------------------------------- #
PHENOTYPES = {
    "typical": dict(kcc2_delay_weeks=0.0, pruning_deficit=1.0, exc_gain=1.0,
                    label="typical"),
    # Core Project-1 phenotype: the switch is delayed but everything else normal.
    "asd_kcc2_delay": dict(kcc2_delay_weeks=45.0, pruning_deficit=1.0,
                           exc_gain=1.0, label="asd_kcc2_delay"),
    # Slower synaptic pruning -> excess weak synapses / high recurrence.
    "asd_pruning_deficit": dict(kcc2_delay_weeks=0.0, pruning_deficit=0.35,
                                exc_gain=1.15, label="asd_pruning_deficit"),
    # Combined developmental phenotype.
    "asd_combined": dict(kcc2_delay_weeks=45.0, pruning_deficit=0.4,
                         exc_gain=1.2, label="asd_combined"),
}
