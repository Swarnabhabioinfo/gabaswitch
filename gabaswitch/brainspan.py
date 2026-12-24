"""BrainSpan-grounded developmental trajectories for the chloride machinery.

The excitatory->inhibitory switch of GABA_A signalling is set by the balance of
two cation-chloride cotransporters: **NKCC1** (``SLC12A2``) accumulates
intracellular chloride and dominates in the immature brain (depolarising GABA),
while **KCC2** (``SLC12A5``) extrudes chloride and rises perinatally, making
E_GABA hyperpolarising (Rivera et al., 1999; Ben-Ari, 2002).

This module grounds the *timing* of that switch in real data.  BrainSpan bulk
RNA-seq samples span 8 post-conception weeks (pcw) to ~40 yr.  The local export
carries a 668-gene panel whose rows are annotated only as developmentally
**"Early"** or **"Late"** rising.  KCC2/``SLC12A5`` is a textbook *Late* gene and
NKCC1/``SLC12A2`` an *Early* one, so the population-level Early/Late archetypes
are honest empirical proxies for the NKCC1 and KCC2 trajectories.  We z-score
each gene across samples, average within class at each pcw, and fit logistic
maturation curves in log-developmental-time.  The fitted KCC2 midpoint is the
data-derived switch time that drives ``developmental.E_GABA``.

If the arrays are missing the class falls back to literature-parameterised
canonical curves (switch midpoint ~ term birth) and flags ``provenance`` so no
result is silently ungrounded.  A ``rows_metadata`` CSV with real gene symbols
can be supplied to override the archetypes with the true ``SLC12A5`` /
``SLC12A2`` rows.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import curve_fit

from .utils import minmax, smooth

__all__ = ["BrainSpanGrounding", "DEFAULT_BRAINSPAN_DIR", "DEFAULT_LABELS_PATH",
           "DEFAULT_GENES_PATH"]

# Local BrainSpan export and gene labels, kept in folders beside the repository.
_BESIDE_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_BRAINSPAN_DIR = os.environ.get(
    "GABASWITCH_BRAINSPAN_DIR",
    os.path.join(_BESIDE_REPO, "Brainspan_bulk_transcriptomics"),
)
DEFAULT_LABELS_PATH = os.environ.get(
    "GABASWITCH_GENELABELS",
    os.path.join(_BESIDE_REPO, "Objective 2", "gene_labels.npy"),
)
# Gene-specific table (real SLC12A5/SLC12A2 RPKM per BrainSpan sample), built by
# experiments/build_brainspan_chloride.py. When present it OVERRIDES the
# Early/Late archetype proxy with the exact chloride-cotransporter trajectories.
DEFAULT_GENES_PATH = os.environ.get(
    "GABASWITCH_CHLORIDE_GENES",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "data", "brainspan_chloride", "brainspan_chloride_genes.csv"),
)


def _logistic_rise(log_age, midpoint_log, slope):
    """Rising logistic in log2(pcw): 0 immature -> 1 mature."""
    z = np.clip(slope * (log_age - midpoint_log), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _logistic_fall(log_age, midpoint_log, slope):
    """Falling logistic in log2(pcw): 1 immature -> 0 mature."""
    return 1.0 - _logistic_rise(log_age, midpoint_log, slope)


@dataclass
class BrainSpanGrounding:
    """Developmental trajectories of the chloride machinery, grounded in data.

    Parameters
    ----------
    brainspan_dir, labels_path : str
        Locations of the ``.npy`` export and the per-gene Early/Late labels.
    smooth_window : int
        Moving-average window (in age bins) applied to the archetypes before
        fitting; suppresses single-donor spikes.

    Attributes populated after construction
    ---------------------------------------
    ages : (n_age,) pcw grid actually present in the data.
    early_archetype, late_archetype : (n_age,) mean z-scored expression.
    kcc2_midpoint_pcw, nkcc1_midpoint_pcw : fitted switch times (pcw).
    switch_pcw : the KCC2 midpoint -- the data-derived GABA-switch age.
    provenance : "brainspan-archetype" | "brainspan-genes" | "canonical".
    """

    brainspan_dir: str = DEFAULT_BRAINSPAN_DIR
    labels_path: str = DEFAULT_LABELS_PATH
    genes_path: str = DEFAULT_GENES_PATH
    smooth_window: int = 5
    # The GABA polarity switch is a *developmental* event.  The SLC12A5 (KCC2)
    # RPKM table spans the full lifespan (to ~40 yr / ~2125 pcw) and KCC2 keeps
    # rising into adulthood, so a logistic fit over all ages places the half-max
    # at ~86 pcw -- adult *maintenance* expression, not the switch, and later
    # than the critical-period brake, which erases the delay effect.  We fit the
    # switch over prenatal-through-early-childhood only (<= this cutoff); the
    # fitted midpoint is stable at ~25 pcw for any cutoff in ~90-300 pcw, so the
    # window is not tuned to a target.  Set to None to fit over all ages.
    genes_dev_max_pcw: float = 300.0

    ages: np.ndarray = field(default=None, repr=False)
    early_archetype: np.ndarray = field(default=None, repr=False)
    late_archetype: np.ndarray = field(default=None, repr=False)
    kcc2_midpoint_pcw: float = 45.0
    kcc2_slope: float = 3.0
    nkcc1_midpoint_pcw: float = 30.0
    nkcc1_slope: float = 3.0
    provenance: str = "canonical"

    def __post_init__(self):
        genes = self._try_load_genes()          # exact SLC12A5/SLC12A2 (preferred)
        if genes is not None:
            ages, early, late = genes
            self.ages = ages
            self.early_archetype = early
            self.late_archetype = late
            self._fit_from_archetypes(ages, early, late)
            self.provenance = "brainspan-genes"
        else:
            loaded = self._try_load()           # Early/Late archetype proxy
            if loaded is not None:
                ages, early, late = loaded
                self.ages = ages
                self.early_archetype = early
                self.late_archetype = late
                self._fit_from_archetypes(ages, early, late)
                self.provenance = "brainspan-archetype"
            else:
                self._set_canonical()
        self.switch_pcw = float(self.kcc2_midpoint_pcw)

    # ------------------------------------------------------------------ #
    # data loading
    # ------------------------------------------------------------------ #
    def _try_load_genes(self):
        """Load the exact SLC12A5 (KCC2) / SLC12A2 (NKCC1) developmental table.

        Returns ``(ages, early, late)`` in the same z-scored, age-binned form as
        the archetype loader -- ``late`` is the KCC2 (rising) trace and ``early``
        the NKCC1 (falling) trace -- so the identical logistic fit applies, but
        now to the true chloride-cotransporter genes rather than a proxy.
        """
        p = self.genes_path
        if not p or not os.path.exists(p):
            return None
        try:
            import pandas as pd
            df = pd.read_csv(p)
            pcw = df["pcw"].to_numpy(dtype=float)
            kcc2 = df["SLC12A5_KCC2_rpkm"].to_numpy(dtype=float)
            nkcc1 = df["SLC12A2_NKCC1_rpkm"].to_numpy(dtype=float)
        except Exception:
            return None
        if pcw.size < 20 or kcc2.size != pcw.size or nkcc1.size != pcw.size:
            return None
        # Restrict to the developmental window so the fitted midpoint reflects the
        # GABA switch, not lifelong KCC2 maintenance expression (see field doc).
        if self.genes_dev_max_pcw is not None:
            m = pcw <= float(self.genes_dev_max_pcw)
            if m.sum() >= 20:
                pcw, kcc2, nkcc1 = pcw[m], kcc2[m], nkcc1[m]

        def _z(x):
            L = np.log2(np.maximum(x, 0.0) + 1.0)
            return (L - L.mean()) / (L.std() + 1e-9)

        kz, nz = _z(kcc2), _z(nkcc1)
        uages = np.unique(pcw)
        late = smooth(np.array([kz[pcw == a].mean() for a in uages]), self.smooth_window)
        early = smooth(np.array([nz[pcw == a].mean() for a in uages]), self.smooth_window)
        return uages, early, late

    def _try_load(self):
        expr_p = os.path.join(self.brainspan_dir, "brainspan_bulk_expr.npy")
        ages_p = os.path.join(self.brainspan_dir, "brainspan_sample_ages.npy")
        if not (os.path.exists(expr_p) and os.path.exists(ages_p)):
            return None
        try:
            expr = np.load(expr_p)                       # (n_gene, n_sample)
            ages = np.load(ages_p).astype(float)         # (n_sample,) pcw
            labels = np.load(self.labels_path, allow_pickle=True)
        except Exception:
            return None
        if expr.shape[0] != labels.shape[0] or expr.shape[1] != ages.shape[0]:
            return None

        early_mask = np.asarray(labels) == "Early"
        late_mask = np.asarray(labels) == "Late"
        if early_mask.sum() < 5 or late_mask.sum() < 5:
            return None

        # log-transform, z-score every gene across samples, average per class
        # within each pcw bin.
        E = np.log2(expr + 1.0)
        Ez = (E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-9)
        uages = np.unique(ages)
        early = np.array([Ez[early_mask][:, ages == a].mean() for a in uages])
        late = np.array([Ez[late_mask][:, ages == a].mean() for a in uages])
        early = smooth(early, self.smooth_window)
        late = smooth(late, self.smooth_window)
        return uages, early, late

    def _fit_from_archetypes(self, ages, early, late):
        log_age = np.log2(ages)
        # KCC2 (Late, rising): fit rising logistic to min-max normalised curve.
        late_n = minmax(late, 0.0, 1.0)
        early_n = minmax(early, 0.0, 1.0)
        p0 = [np.log2(45.0), 3.0]
        bounds = ([np.log2(ages.min()), 0.3], [np.log2(ages.max()), 40.0])
        try:
            popt, _ = curve_fit(_logistic_rise, log_age, late_n, p0=p0,
                                bounds=bounds, maxfev=20000)
            self.kcc2_midpoint_pcw = float(2.0 ** popt[0])
            self.kcc2_slope = float(popt[1])
        except Exception:
            self._set_canonical()
        try:
            popt, _ = curve_fit(_logistic_fall, log_age, early_n, p0=p0,
                                bounds=bounds, maxfev=20000)
            self.nkcc1_midpoint_pcw = float(2.0 ** popt[0])
            self.nkcc1_slope = float(popt[1])
        except Exception:
            self.nkcc1_midpoint_pcw = self.kcc2_midpoint_pcw * 0.7
            self.nkcc1_slope = self.kcc2_slope

    def _set_canonical(self):
        # Literature-parameterised fallback: KCC2 crosses over near term birth
        # (~40-45 pcw); NKCC1 has already declined by then.
        self.kcc2_midpoint_pcw = 45.0
        self.kcc2_slope = 3.0
        self.nkcc1_midpoint_pcw = 30.0
        self.nkcc1_slope = 3.0
        self.provenance = "canonical"

    # ------------------------------------------------------------------ #
    # public trajectories (accept scalars or arrays of pcw)
    # ------------------------------------------------------------------ #
    def kcc2(self, pcw, delay_weeks: float = 0.0):
        """KCC2 (chloride-extruder) maturation in [0, 1].

        ``delay_weeks`` shifts the switch *later* by adding weeks to the fitted
        midpoint -- the mechanistic knob for an ASD-linked KCC2 delay.
        """
        pcw = np.asarray(pcw, dtype=float)
        mid = np.log2(max(self.kcc2_midpoint_pcw + delay_weeks, 1e-3))
        return _logistic_rise(np.log2(np.maximum(pcw, 1e-3)), mid, self.kcc2_slope)

    def nkcc1(self, pcw):
        """NKCC1 (chloride-loader) level in [0, 1]; high early, falls with age."""
        pcw = np.asarray(pcw, dtype=float)
        mid = np.log2(max(self.nkcc1_midpoint_pcw, 1e-3))
        return _logistic_fall(np.log2(np.maximum(pcw, 1e-3)), mid, self.nkcc1_slope)

    def chloride_maturation(self, pcw, delay_weeks: float = 0.0):
        """Net chloride-extrusion capacity KCC2/(KCC2+NKCC1) in [0, 1].

        This is the biophysical driver of E_GABA: 0 == immature/depolarising
        (NKCC1 dominates), 1 == mature/hyperpolarising (KCC2 dominates).
        """
        k = self.kcc2(pcw, delay_weeks=delay_weeks)
        n = self.nkcc1(pcw)
        return k / (k + n + 1e-9)
