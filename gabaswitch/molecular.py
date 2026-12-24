"""A biologically deeper developmental schedule that answers two of the model's
main simplifications: (1) mRNA != active transporter, and (2) the chloride switch
and the classical (PV/BDNF-gated) critical period are two distinct clocks.

Both are grounded in **real BrainSpan RNA-seq**:
  * chloride:  SLC12A5 (KCC2), SLC12A2 (NKCC1)   -- data/brainspan_chloride/
  * CP clock:  PVALB, GABRA1, BDNF, GAD1          -- data/brainspan_criticalperiod/

------------------------------------------------------------------------------
(1) POST-TRANSLATIONAL CASCADE  (mRNA -> protein -> phospho-active surface KCC2)
------------------------------------------------------------------------------
KCC2 mRNA is present well before KCC2 extrudes chloride: function requires
translation (a developmental lag) and post-translational activation -- S940
phosphorylation (PKC, activating) and de-phosphorylation of T906/T1007 (the
WNK-SPAK/OSR1 kinases, inhibitory, high in immature neurons and falling with
maturation). We model this as

    protein:  d[P]/d(log2 age) = ([mRNA] - [P]) / tau_transl      (translation lag)
    active :  A = P * phi(age)                                     (phospho-gate)
    phi   :  sigmoid in log-age with a *later* midpoint than the mRNA switch,
             standing in for the maturation-dependent phospho-activation of KCC2.

The chloride-extrusion capacity is then read from the *active* transporter,
  c(age) = A_KCC2 / (A_KCC2 + NKCC1),
so the functional E_GABA switch LAGS the mRNA crossover -- resolving the
"26 pcw mRNA index vs. perinatal functional switch" tension quantitatively.
The mRNA trajectories are real data; the lag/gate kinetics (tau_transl, phi
midpoint/slope) are literature-motivated and illustrative, not fitted.

------------------------------------------------------------------------------
(2) TWO DECOUPLED CLOCKS
------------------------------------------------------------------------------
The classical Hensch critical period is gated not by the chloride switch but by
PV-interneuron / BDNF / GABA_A(alpha1) maturation, which in BrainSpan rises
postnatally, *after* the chloride switch. We fit a PV/CP maturation clock to real
PVALB (+ GABRA1) and drive the plasticity **permissive gate** from it, while the
chloride cascade sets E_GABA. The two clocks can be delayed independently
(`kcc2_delay_weeks`, `pv_delay_weeks`), so a KCC2 delay now mistimes the *sign of
inhibition* against a PV-opened window on its own schedule -- the same permanence
mechanism, but with the clocks no longer collapsed.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import curve_fit

from .brainspan import BrainSpanGrounding
from .developmental import DevelopmentalSchedule, E_GABA_IMMATURE, E_GABA_MATURE

__all__ = ["MolecularCascade", "CriticalPeriodClock", "TwoClockSchedule",
           "DEFAULT_CP_GENES_PATH"]

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CP_GENES_PATH = os.path.join(_ROOT, "data", "brainspan_criticalperiod",
                                     "criticalperiod_genes.csv")


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def _fit_logistic_maturation(pcw, rpkm, dev_max_pcw=120.0):
    """Fit a rising logistic (in log2-age) to a gene's developmental rise.

    Uses percentile (5-95) min-max normalisation of the RAW RPKM, which is robust
    to the large dynamic range of CP-trigger genes (e.g. PVALB, ~0.2 -> ~46 RPKM)
    where a log/z fit misplaces the midpoint. Restricted to the developmental
    window ``dev_max_pcw`` (perinatal-infancy, when the classical CP opens),
    analogous to the <=300 pcw chloride fit. Returns maturation(pcw) in [0, 1]."""
    pcw = np.asarray(pcw, float)
    y = np.asarray(rpkm, float)
    m = (pcw > 0) & np.isfinite(y)
    if dev_max_pcw is not None:
        m &= pcw <= dev_max_pcw
    la = np.log2(pcw[m])
    lo, hi = np.percentile(y[m], 5), np.percentile(y[m], 95)
    z = np.clip((y[m] - lo) / (hi - lo + 1e-9), 0.0, 1.0)

    def f(la_, mid, slope):
        return _sigmoid(slope * (la_ - np.log2(mid)))

    try:
        p, _ = curve_fit(f, la, z, p0=[55.0, 2.5],
                         bounds=([5.0, 0.2], [400.0, 30.0]), maxfev=40000)
        mid, slope = float(p[0]), float(p[1])
    except Exception:
        mid, slope = 60.0, 2.0

    def maturation(age):
        age = np.asarray(age, float)
        return _sigmoid(slope * (np.log2(np.maximum(age, 1e-3)) - np.log2(mid)))

    maturation.midpoint_pcw = mid
    maturation.slope = slope
    return maturation


@dataclass
class MolecularCascade:
    """mRNA -> protein -> phospho-active KCC2, and the resulting chloride capacity.

    The mRNA layer is delegated to a :class:`BrainSpanGrounding` (real data); this
    class adds the translation lag and phospho-activation gate on top of KCC2.
    """

    grounding: BrainSpanGrounding = None
    tau_transl: float = 0.55          # translation lag (log2-age units); ~weeks near term
    phospho_mid_pcw: float = 44.0     # phospho-activation midpoint (perinatal, > mRNA switch)
    phospho_slope: float = 4.0        # steepness of the S940/WNK-SPAK activation gate
    _grid: np.ndarray = field(default=None, repr=False)
    _protein: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        if self.grounding is None:
            self.grounding = BrainSpanGrounding()
        # integrate the translation lag once on a fine log-age grid
        la = np.linspace(np.log2(4.0), np.log2(2200.0), 4000)
        ages = 2.0 ** la
        mrna = np.asarray(self.grounding.kcc2(ages))          # fitted KCC2 mRNA in [0,1]
        P = np.zeros_like(mrna)
        P[0] = mrna[0]
        for i in range(1, len(la)):
            dla = la[i] - la[i - 1]
            P[i] = P[i - 1] + dla * (mrna[i - 1] - P[i - 1]) / self.tau_transl
        self._grid, self._protein = la, P

    def _phospho(self, pcw):
        pcw = np.asarray(pcw, float)
        return _sigmoid(self.phospho_slope *
                        (np.log2(np.maximum(pcw, 1e-3)) - np.log2(self.phospho_mid_pcw)))

    def protein(self, pcw, delay_weeks=0.0):
        pcw = np.maximum(np.asarray(pcw, float) - float(delay_weeks), 1e-3)
        return np.interp(np.log2(pcw), self._grid, self._protein)

    def active_kcc2(self, pcw, delay_weeks=0.0):
        """Phospho-active, surface-trafficked KCC2 (functional extruder)."""
        pcw_eff = np.maximum(np.asarray(pcw, float) - float(delay_weeks), 1e-3)
        return self.protein(pcw, delay_weeks) * self._phospho(pcw_eff)

    def chloride_maturation(self, pcw, delay_weeks=0.0):
        """Functional chloride-extrusion capacity from *active* KCC2 vs NKCC1 mRNA."""
        a = self.active_kcc2(pcw, delay_weeks)
        n = np.asarray(self.grounding.nkcc1(np.maximum(np.asarray(pcw, float)
                                                       - float(delay_weeks), 1e-3)), float)
        return a / (a + n + 1e-9)

    def switch_pcw(self, delay_weeks=0.0):
        """Age where functional c crosses 0.5 (the E_GABA sign switch)."""
        ages = np.linspace(8.0, 400.0, 4000)
        c = self.chloride_maturation(ages, delay_weeks)
        idx = np.argmin(np.abs(c - 0.5))
        return float(ages[idx])

    def mrna_switch_pcw(self):
        ages = np.linspace(8.0, 400.0, 4000)
        c = np.asarray(self.grounding.chloride_maturation(ages))
        return float(ages[np.argmin(np.abs(c - 0.5))])


@dataclass
class CriticalPeriodClock:
    """PV / BDNF / alpha1-gated critical-period maturation, from real BrainSpan.

    The permissive gate of the Hensch critical period is driven by this clock,
    NOT by the chloride switch -- decoupling the two developmental events.
    """

    genes_path: str = DEFAULT_CP_GENES_PATH
    drivers: tuple = ("PVALB", "GABRA1")     # PV maturation + alpha1 subunit switch
    dev_max_pcw: float = 120.0               # CP window (perinatal-infancy)
    _matur = None
    _mid: float = 0.0

    def __post_init__(self):
        rows = list(csv.DictReader(open(self.genes_path)))
        pcw = np.array([float(r["pcw"]) for r in rows])
        curves = []
        for g in self.drivers:
            col = f"{g}_rpkm"
            if rows and col in rows[0]:
                rpkm = np.array([float(r[col]) for r in rows])
                curves.append(_fit_logistic_maturation(pcw, rpkm, self.dev_max_pcw))
        if not curves:
            raise RuntimeError("no CP driver genes found in " + self.genes_path)
        self._curves = curves
        self._mid = float(np.mean([c.midpoint_pcw for c in curves]))

    def maturation(self, pcw, delay_weeks=0.0):
        pcw = np.maximum(np.asarray(pcw, float) - float(delay_weeks), 1e-3)
        return np.mean([c(pcw) for c in self._curves], axis=0)

    @property
    def midpoint_pcw(self):
        return self._mid


@dataclass
class TwoClockSchedule(DevelopmentalSchedule):
    """DevelopmentalSchedule with (1) a molecular KCC2 cascade setting E_GABA and
    (2) a separate PV/CP clock setting the plasticity permissive gate.

    Drop-in for :class:`gabaswitch.network.DevelopmentalNetwork` (same interface).
    New knob ``pv_delay_weeks`` delays the critical-period clock independently of
    the chloride ``kcc2_delay_weeks``.
    """

    cascade: MolecularCascade = None
    cp_clock: CriticalPeriodClock = None
    pv_delay_weeks: float = 0.0
    m_open: float = 0.40
    k_open: float = 9.0

    def __post_init__(self):
        super().__post_init__()
        if self.cascade is None:
            self.cascade = MolecularCascade(grounding=self.grounding)
        if self.cp_clock is None:
            self.cp_clock = CriticalPeriodClock()
        self.label = self.label or "two_clock"

    # --- clock A: functional chloride cascade sets E_GABA & driving-force inhibition
    def chloride_maturation(self, pcw):
        return self.cascade.chloride_maturation(pcw, delay_weeks=self.kcc2_delay_weeks)

    def E_gaba(self, pcw):
        c = self.chloride_maturation(pcw)
        return self.e_gaba_immature + (self.e_gaba_mature - self.e_gaba_immature) * c

    def inhib_maturation(self, pcw):
        # functional (driving-force) inhibition still follows the chloride cascade
        return self.chloride_maturation(pcw)

    def gaba_syn_scale(self, pcw):
        a = self.cascade.active_kcc2(pcw, delay_weeks=self.kcc2_delay_weeks)
        a = np.clip(a, 0.0, 1.0)
        return self.gaba_min + (1.0 - self.gaba_min) * a

    # --- clock B: PV/CP clock sets the permissive gate (decoupled from chloride)
    def open_gate(self, pcw):
        pv = np.asarray(self.cp_clock.maturation(pcw, delay_weeks=self.pv_delay_weeks), float)
        z = np.clip(self.k_open * (pv - self.m_open), -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-z))

    # --- the window still needs BOTH: PV opens it, chloride must be hyperpolarising
    def plasticity_gain(self, pcw):
        # PV-opened window x age-locked brake x a functional-inhibition competence
        # (sharpening requires E_GABA already hyperpolarising -- clock A gate).
        comp = _sigmoid(8.0 * (np.asarray(self.inhib_maturation(pcw), float) - 0.5))
        return self.eta_peak * self.open_gate(pcw) * self.brake(pcw) * comp

    def state_at(self, pcw):
        from .developmental import DevelopmentalState
        return DevelopmentalState(
            pcw=float(pcw),
            E_gaba=float(self.E_gaba(pcw)),
            gaba_syn_scale=float(self.gaba_syn_scale(pcw)),
            inhib_maturation=float(self.inhib_maturation(pcw)),
            plasticity_gain=float(self.plasticity_gain(pcw)),
            pruning_rate=float(self.pruning_rate(pcw)),
            exc_recurrent_gain=float(self.exc_recurrent_gain(pcw)),
            chloride_maturation=float(self.chloride_maturation(pcw)),
        )
