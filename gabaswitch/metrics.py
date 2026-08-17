"""Read-outs that turn spiking activity into developmental / clinical measures.

The central quantities:

* **Selectivity** -- how sharply each excitatory cell is tuned to a single
  feature (the receptive-field / feature-map readout).  Mean selectivity is the
  scalar "map sharpness"; a well-formed critical-period map is sharp.
* **Map smoothness** -- whether neighbouring cortical cells prefer similar
  features (topographic organisation), computed on the cells' layout positions.
* **E/I ratio** -- from time-averaged synaptic conductances onto E cells; the
  functional balance that homeostasis renormalises in "adulthood".
* **Permanence gap** -- similarity of an adult map to the typical adult map;
  the core dissociation is that E/I *rate* recovers while map *structure* does
  not.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "selectivity_index", "mean_selectivity", "responsive_fraction",
    "preferred_feature", "map_smoothness", "ei_conductance_ratio",
    "map_similarity", "population_gamma_power",
]


def selectivity_index(resp: np.ndarray, feature_deg: np.ndarray = None) -> np.ndarray:
    """Per-neuron tuning selectivity in [0, 1] (circular resultant length).

    ``resp`` is (N_E, n_patterns) spike counts per feature.  Uses the circular
    layout of features so a cell responding to one feature scores ~1 and a flat
    cell ~0.  Silent cells score 0.

    The raw resultant length is **positively biased** at low spike counts (a
    cell that fires a handful of spikes over K bins looks tuned by chance), so we
    apply the standard bias correction ``R2_unbiased = (T*R^2 - 1)/(T - 1)``
    (T = total spikes).  With it an untuned Poisson cell scores ~0 regardless of
    spike count, and a perfectly tuned cell still scores 1.
    """
    resp = np.asarray(resp, dtype=float)
    N_E, n_pat = resp.shape
    if feature_deg is None:
        feature_deg = np.linspace(0.0, 180.0, n_pat, endpoint=False)
    ang = 2.0 * np.deg2rad(feature_deg)            # orientation: period 180 -> 2*theta
    total = resp.sum(1)
    sel = np.zeros(N_E)
    nz = total > 1.0
    T = total[nz]
    R2 = (np.abs(resp[nz] @ np.exp(1j * ang)) / T) ** 2
    R2_unbiased = (T * R2 - 1.0) / (T - 1.0)
    sel[nz] = np.sqrt(np.clip(R2_unbiased, 0.0, 1.0))
    return sel


def mean_selectivity(resp: np.ndarray, feature_deg: np.ndarray = None,
                     weight_by_activity: bool = True,
                     min_spikes: float = 3.0) -> float:
    """Population map-sharpness scalar: mean per-neuron selectivity.

    Only cells with at least ``min_spikes`` probe spikes contribute, so a
    near-silent immature network (where a cell firing once to one feature would
    score a spurious selectivity of 1) is not counted as a sharp map.  When
    ``weight_by_activity`` the mean is weighted by each qualifying cell's spike
    count.  Returns 0.0 if too few cells are active to estimate a map.
    """
    resp = np.asarray(resp, dtype=float)
    total = resp.sum(1)
    active = total >= min_spikes
    # require a genuine *population* of active cells, else the score is a noisy
    # artefact of a few hyperactive cells during a homeostatic transient
    if active.sum() < max(8, int(0.12 * resp.shape[0])):
        return 0.0
    sel = selectivity_index(resp, feature_deg)[active]
    if weight_by_activity:
        return float(np.average(sel, weights=total[active]))
    return float(sel.mean())


def responsive_fraction(resp: np.ndarray, min_spikes: float = 1.0) -> float:
    """Fraction of E cells that spiked at all during the probe."""
    resp = np.asarray(resp, dtype=float)
    return float((resp.sum(1) >= min_spikes).mean())


def preferred_feature(resp: np.ndarray, feature_deg: np.ndarray = None) -> np.ndarray:
    """Vector-average preferred feature (deg) per neuron; NaN if silent."""
    resp = np.asarray(resp, dtype=float)
    N_E, n_pat = resp.shape
    if feature_deg is None:
        feature_deg = np.linspace(0.0, 180.0, n_pat, endpoint=False)
    ang = 2.0 * np.deg2rad(feature_deg)
    total = resp.sum(1)
    pref = np.full(N_E, np.nan)
    nz = total > 1e-9
    vec = resp[nz] @ np.exp(1j * ang)
    pref[nz] = (np.rad2deg(np.angle(vec)) % 360.0) / 2.0
    return pref


def map_smoothness(resp: np.ndarray, positions: np.ndarray,
                   k: int = 6, feature_deg: np.ndarray = None) -> float:
    """Topographic smoothness in [0, 1]: agreement of neighbours' preferences.

    For each responsive cell, average the circular similarity of its preferred
    feature to its ``k`` nearest neighbours on the cortical sheet.  1 == a
    perfectly smooth map, ~0 == salt-and-pepper.
    """
    pref = preferred_feature(resp, feature_deg)
    positions = np.asarray(positions, dtype=float)
    valid = ~np.isnan(pref)
    idx = np.where(valid)[0]
    if idx.size < k + 1:
        return 0.0
    P = positions[idx]
    prf = pref[idx]
    # pairwise distances among valid cells
    d2 = ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d2, np.inf)
    sims = []
    for i in range(idx.size):
        nn = np.argsort(d2[i])[:k]
        dtheta = np.deg2rad(2.0 * (prf[i] - prf[nn]))   # period-180 similarity
        sims.append(np.mean(np.cos(dtheta)))
    return float(np.clip(np.mean(sims), 0.0, 1.0))


def ei_conductance_ratio(mean_gE: float, mean_gI: float, gI_floor: float = 0.1,
                         cap: float = 20.0) -> float:
    """Excitatory/inhibitory conductance ratio onto E cells.

    ``gI`` is floored at a small positive conductance and the ratio capped, so
    a transiently near-silent immature network (gI -> 0) yields a large-but-
    finite value rather than a division blow-up.  Values from such hypoactive
    epochs are not physiologically meaningful and should be read only once the
    network is active (post-birth).
    """
    return float(min(mean_gE / max(mean_gI, gI_floor), cap))


def map_similarity(resp_a: np.ndarray, resp_b: np.ndarray,
                   feature_deg: np.ndarray = None) -> float:
    """Similarity in [0, 1] of two maps: correlation of per-cell tuning curves.

    Cell-wise Pearson correlation of the (normalised) response profiles,
    averaged over cells active in both.  1 == identical maps.
    """
    A = np.asarray(resp_a, dtype=float)
    B = np.asarray(resp_b, dtype=float)
    ta, tb = A.sum(1), B.sum(1)
    both = (ta > 1e-9) & (tb > 1e-9)
    if both.sum() < 2:
        return 0.0
    Aa = A[both] / ta[both, None]
    Bb = B[both] / tb[both, None]
    Aa = Aa - Aa.mean(1, keepdims=True)
    Bb = Bb - Bb.mean(1, keepdims=True)
    num = (Aa * Bb).sum(1)
    den = np.sqrt((Aa ** 2).sum(1) * (Bb ** 2).sum(1)) + 1e-12
    return float(np.clip(np.mean(num / den), -1.0, 1.0) * 0.5 + 0.5)


def population_gamma_power(pop_rate: np.ndarray, fs: float,
                          band=(30.0, 80.0)) -> float:
    """Relative spectral power of the population rate in the gamma band.

    A coarse index of the sparsely-synchronised oscillatory regime that E/I
    balance controls; used as a secondary dynamical readout.
    """
    x = np.asarray(pop_rate, dtype=float)
    x = x - x.mean()
    if x.size < 16 or np.allclose(x, 0):
        return 0.0
    freqs = np.fft.rfftfreq(x.size, d=1.0 / fs)
    psd = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    total = psd[1:].sum() + 1e-12
    band_mask = (freqs >= band[0]) & (freqs <= band[1])
    return float(psd[band_mask].sum() / total)
