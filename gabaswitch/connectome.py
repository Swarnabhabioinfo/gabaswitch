"""Mean-field connectome bridge: from the local GABA switch to whole-brain FC.

This is the macro-scale half of the model. It reduces the local E/I microcircuit
to a **Hopf neural mass** -- the canonical normal-form description of a cortical
region operating near its oscillatory (E/I) bifurcation -- places one such mass
at each of 68 cortical regions, wires them with a **structural connectivity (SC)**
matrix, drives them with noise, and reads out **resting-state functional
connectivity (FC)** through a haemodynamic (BOLD) filter -- exactly what an fMRI
study measures.

Why Hopf rather than an explicit Wilson-Cowan pair? A whole-brain Wilson-Cowan
network only produces strong, SC-shaped FC on a knife-edge near its bifurcation,
where any local perturbation collapses FC globally rather than reshaping it. The
Hopf normal form is the standard, robust reduction (Deco et al., 2017) and gives
smoothly-graded, controllable dynamics; its bifurcation parameter and intrinsic
frequency have a direct local-E/I interpretation (the E/I ratio sets a cortical
region's gamma frequency and excitability).

The micro -> macro link (Project 1 -> Project 3): the *local* consequence of the
developmental KCC2 delay -- a degraded, less-inhibited circuit, quantified by the
spiking model's **map-selectivity deficit** -- perturbs each node's local
oscillatory dynamics (increased **frequency dispersion** and variability). We
apply that identical local perturbation to every region and ask whether it
propagates up as **long-range functional hypoconnectivity**: because inter-areal
coupling falls off with distance, weakly-coupled long-range pairs desynchronise
under detuning while strongly-coupled local/homotopic pairs resist -- the
signature of autistic fMRI.

Structural connectome
---------------------
No restricted imaging data is used. Absent a real tractography matrix, we build a
documented **surrogate** with the statistics that shape FC: 68 regions (34 per
hemisphere, real Desikan-Killiany names) on an anatomically-arranged cortical
shell, wired by the **exponential distance rule** (Ercsey-Ravasz et al., 2013:
weight ~ exp(-distance/lambda)) with a homotopic (mirror-region) boost. Swap in a
real matrix via :func:`load_structural_connectivity` when available.
"""

from __future__ import annotations

import math
import os

import numpy as np

from .utils import get_rng

__all__ = [
    "DK_REGIONS", "make_dk_geometry", "make_structural_connectivity",
    "load_structural_connectivity", "load_hcp_connectome",
    "participation_coefficient", "HopfConnectome", "hrf_kernel",
    "simulate_bold", "functional_connectivity", "pair_categories",
    "fc_summary", "atypicality_gains",
]


def participation_coefficient(SC, partition):
    """Guimera-Amaral participation coefficient per node given a module partition.

    High values mark integrative hubs (connections spread across many modules);
    low values mark provincial/local nodes.  ``partition`` is a length-N array of
    module labels (e.g. Yeo-7 networks).
    """
    SC = np.asarray(SC, float)
    k = SC.sum(1)
    pc = np.ones(SC.shape[0])
    for m in np.unique(partition):
        k_m = SC[:, np.asarray(partition) == m].sum(1)
        pc -= (k_m / np.maximum(k, 1e-12)) ** 2
    return pc

# The 34 Desikan-Killiany cortical regions (per hemisphere).
DK_REGIONS = [
    "bankssts", "caudalanteriorcingulate", "caudalmiddlefrontal", "cuneus",
    "entorhinal", "fusiform", "inferiorparietal", "inferiortemporal",
    "isthmuscingulate", "lateraloccipital", "lateralorbitofrontal", "lingual",
    "medialorbitofrontal", "middletemporal", "parahippocampal", "paracentral",
    "parsopercularis", "parsorbitalis", "parstriangularis", "pericalcarine",
    "postcentral", "posteriorcingulate", "precentral", "precuneus",
    "rostralanteriorcingulate", "rostralmiddlefrontal", "superiorfrontal",
    "superiorparietal", "superiortemporal", "supramarginal", "frontalpole",
    "temporalpole", "transversetemporal", "insula",
]


# --------------------------------------------------------------------------- #
# structural connectome
# --------------------------------------------------------------------------- #
def make_dk_geometry():
    """68 region coordinates (mm), hemisphere labels, names, homotopic pairs.

    34 quasi-uniform points on a half-ellipsoid cortical shell per hemisphere,
    mirrored across the midline so region i (left) and i+34 (right) are exact
    homotopic partners. Returns ``(pos, hemi, names, homotopic, dist)``.
    """
    n = len(DK_REGIONS)
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)                 # polar angle 0..pi
    theta = np.pi * (1 + 5 ** 0.5) * i             # golden-angle azimuth
    unit = np.column_stack([np.sin(phi) * np.cos(theta),
                            np.sin(phi) * np.sin(theta), np.cos(phi)])
    scale = np.array([60.0, 80.0, 55.0])           # brain-ish half-extents (mm)
    left = unit * scale
    left[:, 0] = -np.abs(left[:, 0]) - 6.0         # push into left hemisphere
    right = left.copy()
    right[:, 0] = -right[:, 0]                      # mirror -> homotopic
    pos = np.vstack([left, right])
    hemi = np.array([0] * n + [1] * n)
    names = [f"L_{r}" for r in DK_REGIONS] + [f"R_{r}" for r in DK_REGIONS]
    homotopic = np.array([(k, k + n) for k in range(n)])
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    return pos, hemi, names, homotopic, dist


def make_structural_connectivity(seed=0, edr_lambda=25.0, homotopic_boost=2.5,
                                 heterogeneity=0.3):
    """Surrogate DK-68 SC via the exponential distance rule + homotopic boost.

    Returns ``(SC, dist, hemi, homotopic, names)`` with ``SC`` symmetric, zero
    diagonal, and normalised to unit mean row-strength.
    """
    rng = get_rng(seed)
    pos, hemi, names, homotopic, dist = make_dk_geometry()
    SC = np.exp(-dist / edr_lambda)
    for a, b in homotopic:
        SC[a, b] *= homotopic_boost
        SC[b, a] *= homotopic_boost
    SC *= np.exp(rng.normal(0.0, heterogeneity, size=SC.shape))
    SC = 0.5 * (SC + SC.T)
    np.fill_diagonal(SC, 0.0)
    SC /= SC.sum(1).mean()
    return SC, dist, hemi, homotopic, names


def structural_connectivity_from_coords(coords, edr_lambda=25.0,
                                        homotopic_boost=2.5, heterogeneity=0.3,
                                        seed=0):
    """Build an EDR structural connectome on *real* atlas centroid coordinates.

    ``coords`` is (N, 3) MNI mm. Hemisphere is sign(x); a node's homotopic partner
    is the opposite-hemisphere node nearest its mirror (-x, y, z). This grounds
    the whole-brain model's geometry in a real atlas (e.g. Schaefer-100) while the
    edge weights remain the exponential distance rule (real tractography weights
    are not used). Returns ``(SC, dist, hemi, homotopic)``.
    """
    rng = get_rng(seed)
    coords = np.asarray(coords, float)
    N = coords.shape[0]
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    hemi = (coords[:, 0] > 0).astype(int)
    mirror = coords.copy(); mirror[:, 0] *= -1.0
    homo = []
    for i in range(N):
        opp = np.where(hemi != hemi[i])[0]
        j = opp[np.argmin(np.linalg.norm(coords[opp] - mirror[i], axis=1))]
        if i < j:
            homo.append((i, int(j)))
    homotopic = np.array(homo)
    SC = np.exp(-dist / edr_lambda)
    for a, b in homotopic:
        SC[a, b] *= homotopic_boost
        SC[b, a] *= homotopic_boost
    SC *= np.exp(rng.normal(0.0, heterogeneity, size=SC.shape))
    SC = 0.5 * (SC + SC.T)
    np.fill_diagonal(SC, 0.0)
    SC /= SC.sum(1).mean()
    return SC, dist, hemi, homotopic


def load_hcp_connectome(path=None, normalize=True):
    """Load the real HCP Schaefer-100 group-consensus structural connectome.

    Hansen et al. (2023) weighted consensus diffusion connectome (100x100), in the
    standard Schaefer-2018 100/7 order that matches the ABIDE ROI timeseries used
    here.  Looks for ``data/hcp_connectome/consensusSC_wei.npy`` next to the repo,
    then falls back to fetching via ``netneurotools``.  Returns the (optionally
    unit-mean-row-strength normalised) SC.
    """
    if path is None:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(here, "data", "hcp_connectome", "consensusSC_wei.npy")
    if os.path.exists(path):
        SC = np.load(path).astype(float)
    else:  # pragma: no cover - network fallback
        from netneurotools import datasets as _nd
        d = _nd.fetch_hansen_manynetworks()
        SC = np.load(os.path.join(str(d), "data", "Schaefer100",
                                  "consensusSC_wei.npy")).astype(float)
    SC = 0.5 * (SC + SC.T)
    np.fill_diagonal(SC, 0.0)
    if normalize:
        SC = SC / SC.sum(1).mean()
    return SC


def load_structural_connectivity(path):
    """Load a real 68x68 SC matrix from ``.csv``/``.npy`` (geometry still DK-like)."""
    SC = np.load(path) if path.endswith(".npy") else np.loadtxt(path, delimiter=",")
    _, dist, hemi, homotopic, names = make_structural_connectivity()
    SC = 0.5 * (SC + SC.T)
    np.fill_diagonal(SC, 0.0)
    SC = SC / SC.sum(1).mean()
    return SC, dist, hemi, homotopic, names


# --------------------------------------------------------------------------- #
# Hopf whole-brain neural-mass model
# --------------------------------------------------------------------------- #
class HopfConnectome:
    """68-node Hopf neural-mass network on a structural connectome.

    Each region j is a Stuart-Landau (Hopf) oscillator
    ``dz_j/dt = (a_j + i*omega_j) z_j - |z_j|^2 z_j + G * sum_k SC_jk (z_k - z_j)
    + noise`` with ``z_j = x_j + i y_j``.  ``a`` (bifurcation parameter) and
    ``omega`` (intrinsic frequency) encode the local E/I working point.  The
    excitatory signal ``x_j = Re(z_j)`` is the neural fluctuation fed to the BOLD
    filter.

    Parameters
    ----------
    G : global coupling.
    a : baseline bifurcation parameter (<0 damped / noise-driven, ~0 critical).
    f, f_std : intrinsic frequency (Hz) and its baseline dispersion across nodes.
    beta : baseline noise amplitude.
    dt : integration step (s).
    """

    def __init__(self, SC, G=1.0, a=-0.02, f=0.05, f_std=0.08, beta=0.03,
                 dt=0.1):
        self.SC = np.ascontiguousarray(SC, dtype=np.float64)
        self.N = SC.shape[0]
        self.rowsum = self.SC.sum(1)
        self.G, self.a = float(G), float(a)
        self.f, self.f_std, self.beta = float(f), float(f_std), float(beta)
        self.dt = float(dt)

    def simulate(self, duration_s=350.0, atypicality=None, detune=0.0,
                 noise_gain=0.0, amp_shift=0.0, discard_s=20.0, seed=0,
                 drive_amp=None, drive_freq_hz=0.05):
        """Integrate and return ``(x_timeseries, dt_s)``.

        ``atypicality`` is a per-node array in [0, 1].  For atypical nodes the
        local E/I disruption adds frequency dispersion (``detune``), variability
        (``noise_gain``) and an excitability shift (``amp_shift``).

        ``drive_amp`` (per-node, optional) adds a task-evoked sensory forcing
        ``drive_amp * sin(2 pi drive_freq_hz t)`` to the driven nodes -- e.g. a
        block/periodic stimulus to V1/A1.  When ``None`` (default) the integrator
        is byte-identical to the resting-state model.
        """
        r = get_rng(seed)
        N, dt = self.N, self.dt
        a = np.zeros(N) if atypicality is None else np.asarray(atypicality, float)
        eps = r.standard_normal(N)
        omega = 2.0 * np.pi * self.f * (1.0 + eps * (self.f_std + detune * a))
        beta = self.beta + noise_gain * a
        a_node = self.a + amp_shift * a
        x = 0.1 * r.standard_normal(N)
        y = 0.1 * r.standard_normal(N)
        n = int(round(duration_s / dt))
        keep = int(round(discard_s / dt))
        rec = np.empty((n - keep, N))
        sq = np.sqrt(dt)
        SC, rowsum, G = self.SC, self.rowsum, self.G
        has_drive = drive_amp is not None
        if has_drive:
            drive_amp = np.asarray(drive_amp, float)
            w_drive = 2.0 * np.pi * drive_freq_hz
        for k in range(n):
            cx = SC @ x - rowsum * x
            cy = SC @ y - rowsum * y
            amp = a_node - (x * x + y * y)
            x = x + dt * (amp * x - omega * y + G * cx) + beta * sq * r.standard_normal(N)
            y = y + dt * (amp * y + omega * x + G * cy) + beta * sq * r.standard_normal(N)
            if has_drive:
                x = x + dt * drive_amp * np.sin(w_drive * (k * dt))
            if k >= keep:
                rec[k - keep] = x
        return rec, dt

    def simulate_bold_fc(self, duration_s=350.0, TR_s=0.72, use_hrf=True, **kw):
        """Full pipeline: simulate -> (HRF) BOLD -> FC matrix. Returns ``(FC, bold)``."""
        rec, dt_s = self.simulate(duration_s=duration_s, **kw)
        if use_hrf:
            bold = simulate_bold(rec, rec_dt_ms=dt_s * 1000.0, TR_s=TR_s,
                                 discard_s=0.0)
        else:
            step = max(1, int(round(TR_s / dt_s)))
            bold = rec[::step]
        return functional_connectivity(bold), bold


# --------------------------------------------------------------------------- #
# haemodynamics + FC
# --------------------------------------------------------------------------- #
def hrf_kernel(dt_ms, length_s=32.0):
    """Canonical double-gamma haemodynamic response (SPM-like), unit peak."""
    t = np.arange(0.0, length_s, dt_ms / 1000.0)
    peak = t ** 5 * np.exp(-t / 0.9) / math.factorial(5)
    undershoot = t ** 15 * np.exp(-t / 0.9) / math.factorial(15)
    h = peak - 0.35 * undershoot
    return h / (np.abs(h).max() + 1e-12)


def simulate_bold(rec, rec_dt_ms, TR_s=0.72, discard_s=0.0):
    """Convolve neural activity with the HRF and downsample to the TR.

    (The Hopf node already operates in the resting-state frequency band, so the
    HRF is a light haemodynamic smoothing that keeps the pipeline faithful to an
    fMRI measurement rather than a heavy transform.)
    """
    h = hrf_kernel(rec_dt_ms)
    x = rec - rec.mean(0, keepdims=True)
    bold = np.column_stack([np.convolve(x[:, i], h, mode="same")
                            for i in range(rec.shape[1])])
    drop = int(round(discard_s * 1000.0 / rec_dt_ms))
    step = max(1, int(round(TR_s * 1000.0 / rec_dt_ms)))
    return bold[drop::step]


def functional_connectivity(bold):
    """Pearson correlation matrix across regions (the FC matrix)."""
    return np.corrcoef(bold.T)


# --------------------------------------------------------------------------- #
# FC read-outs by anatomical class
# --------------------------------------------------------------------------- #
def pair_categories(dist, hemi, homotopic, short_pct=33.0, long_pct=66.0):
    """Boolean masks (over the upper triangle) for anatomical pair classes."""
    N = dist.shape[0]
    iu = np.triu_indices(N, 1)
    d = dist[iu]
    same = hemi[iu[0]] == hemi[iu[1]]
    inter = ~same
    homo = np.zeros(len(d), dtype=bool)
    hom_set = {(int(a), int(b)) for a, b in homotopic}
    for k, (i, j) in enumerate(zip(iu[0], iu[1])):
        if (int(i), int(j)) in hom_set or (int(j), int(i)) in hom_set:
            homo[k] = True
    dshort = np.percentile(d[same], short_pct)
    dlong = np.percentile(d[same], long_pct)
    return {
        "iu": iu,
        "all": np.ones(len(d), bool),
        "short_intra": same & (d <= dshort),
        "long_intra": same & (d >= dlong),
        "homotopic": homo,
        "heterotopic": inter & ~homo,
        "interhemispheric": inter,
    }


def fc_summary(FC, cats):
    """Mean FC within each anatomical pair class."""
    iu = cats["iu"]
    fc = FC[iu]
    return {key: (float(np.nanmean(fc[mask])) if mask.any() else float("nan"))
            for key, mask in cats.items() if key != "iu"}


# --------------------------------------------------------------------------- #
# micro -> macro coupling
# --------------------------------------------------------------------------- #
def atypicality_gains(sel_typical, sel_atypical, detune_scale=2.0,
                      noise_scale=0.15):
    """Map the spiking model's map-selectivity deficit to local-dynamics gains.

    The fractional selectivity deficit ``(S_typ - S_atyp)/S_typ`` sets how much a
    fully-atypical node's intrinsic-frequency dispersion is raised (``detune``)
    and its local variability increased (``noise_gain``).  This is the sole
    quantitative channel by which the micro-scale result drives the macro model.
    Returns ``(detune, noise_gain)``.
    """
    deficit = max(0.0, (sel_typical - sel_atypical) / max(sel_typical, 1e-9))
    return detune_scale * deficit, noise_scale * deficit
