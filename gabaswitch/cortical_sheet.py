"""A spatially-embedded cortical sheet, replacing the random E/I pool with a
2D columnar map -- distance-dependent recurrent connectivity and a topographic
thalamic scaffold, so a *smooth* feature map (orientation-pinwheel-like) can
EMERGE, as in real cortex, rather than a salt-and-pepper arrangement.

This answers the "random pool != cortical column" critique at the level that
matters for the model's claim (a sensory *map*): real cortical maps are smooth
because (i) thalamic input is retinotopically/feature-topographically ordered
(a coarse scaffold) and (ii) short-range recurrent excitation + broader inhibition
(a Mexican-hat kernel) refine that scaffold, activity-dependently, into a sharp
map -- and that refinement REQUIRES mature (hyperpolarising) inhibition. A KCC2
delay therefore leaves inhibition unable to sharpen the map, degrading the smooth
topography into salt-and-pepper. The map is not hardwired: the scaffold is weak
and the sharp map is learned via the same STDP the base model uses.

`TopographicNetwork` is a drop-in subclass of `DevelopmentalNetwork`; only the
connectivity build changes, so the validated spiking core, STDP, homeostasis and
the permanence read-outs are untouched.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .network import DevelopmentalNetwork, NetworkConfig

__all__ = ["TopographicConfig", "TopographicNetwork", "pinwheel_map"]


@dataclass
class TopographicConfig(NetworkConfig):
    sigma_E: float = 2.0          # short-range E->E excitation radius (grid units)
    sigma_I: float = 4.5          # broader I->E inhibition radius (Mexican hat)
    p_local_max: float = 0.85     # peak local connection probability
    topo_bias: float = 0.55       # strength of the thalamic topographic scaffold [0,1]
    n_pinwheels: int = 4          # orientation-pinwheel centres tiling the sheet


def pinwheel_map(positions, side, n_pinwheels=4):
    """Preferred feature (deg, period 180) at each 2D position -- a smooth
    orientation-map scaffold built from a small array of pinwheel centres."""
    pos = np.asarray(positions, float)
    k = int(round(np.sqrt(max(n_pinwheels, 1))))
    cx = np.linspace(0, side, k, endpoint=False) + side / (2 * k)
    centres = [(x, y) for x in cx for y in cx]
    pref = np.zeros(len(pos))
    for i, (x, y) in enumerate(pos):
        d = [np.hypot(x - a, y - b) for a, b in centres]
        a, b = centres[int(np.argmin(d))]
        ang = np.arctan2(y - b, x - a)              # [-pi, pi]
        pref[i] = (np.degrees(ang) % 180.0)         # orientation, period 180
    return pref


class TopographicNetwork(DevelopmentalNetwork):
    """DevelopmentalNetwork with a spatial cortical sheet."""

    def _build(self):
        c = self.cfg
        N_E, N_I, N_in = c.N_E, c.N_I, c.N_in
        N = N_E + N_I
        rng = self.rng
        side = int(np.ceil(np.sqrt(N_E)))

        # --- positions: E on a grid, I scattered across the same sheet -------
        gx, gy = np.meshgrid(np.arange(side), np.arange(side))
        posE = np.column_stack([gx.ravel(), gy.ravel()])[:N_E].astype(float)
        posI = rng.uniform(0, side, size=(N_I, 2))
        pos = np.vstack([posE, posI])
        sig = np.where(np.arange(N) < N_E, getattr(c, "sigma_E", 2.0),
                       getattr(c, "sigma_I", 4.5))          # source radius
        pmax = getattr(c, "p_local_max", 0.85)

        # --- distance-dependent recurrent connectivity (Mexican hat) --------
        indptr = np.zeros(N + 1, dtype=np.int64)
        targets, weights, src_of_edge = [], [], []
        for j in range(N):
            d2 = np.sum((pos - pos[j]) ** 2, axis=1)
            p = pmax * np.exp(-d2 / (2.0 * sig[j] ** 2))
            p[j] = 0.0
            mask = rng.random(N) < p
            tgt = np.where(mask)[0]
            if j < N_E:
                w = np.where(tgt < N_E, c.J_EE, c.J_EI)
            else:
                w = np.where(tgt < N_E, c.J_IE, c.J_II)
            targets.append(tgt)
            weights.append(w.astype(float))
            src_of_edge.append(np.full(tgt.size, j, dtype=np.int64))
            indptr[j + 1] = indptr[j] + tgt.size

        rec_targets = np.concatenate(targets).astype(np.int64)
        rec_w = np.concatenate(weights).astype(float)
        rec_src_of_edge = np.concatenate(src_of_edge).astype(np.int64)
        rec_src_exc = (np.arange(N) < N_E).astype(np.uint8)
        rec_alive = np.ones(rec_w.size, dtype=bool)
        ee_edges = np.where((rec_src_of_edge < N_E) & (rec_targets < N_E))[0]

        # --- topographic thalamic scaffold ---------------------------------
        # afferent k codes feature bin (k // 2); each cell prefers the feature
        # set smoothly by its sheet position (pinwheel map), and is biased --
        # weakly -- to sample afferents near that preferred feature.
        pref_deg = pinwheel_map(posE, side, getattr(c, "n_pinwheels", 4))
        aff_bin = np.arange(N_in) // 2
        aff_deg = 180.0 * aff_bin / c.n_patterns
        # circular (period-180) similarity between each cell's pref and each afferent
        dphi = np.deg2rad(2.0 * (pref_deg[:, None] - aff_deg[None, :]))
        sim = 0.5 * (1.0 + np.cos(dphi))                     # in [0,1]
        bias = getattr(c, "topo_bias", 0.55)
        p_ff = c.p_ff * ((1.0 - bias) + bias * 2.0 * sim)    # mean ~ p_ff
        ff_mask = (rng.random((N_E, N_in)) < p_ff).astype(np.uint8)
        for i in range(N_E):
            if ff_mask[i].sum() < 3:
                ff_mask[i, rng.choice(N_in, size=3, replace=False)] = 1
        W_ff = rng.uniform(c.ff_init_lo, c.ff_init_hi, size=(N_E, N_in)) * ff_mask

        self.state = {
            "N_E": N_E, "N_I": N_I, "N_in": N_in,
            "W_ff": W_ff, "ff_mask": ff_mask,
            "rec_indptr": indptr, "rec_targets": rec_targets, "rec_w": rec_w,
            "rec_src_exc": rec_src_exc, "rec_src_of_edge": rec_src_of_edge,
            "rec_alive": rec_alive, "ee_edges": ee_edges,
            "theta": np.zeros(N),
            "V": None, "gE": None, "gI": None, "ref": None,
            "apre_in": None, "apost": None,
        }
        self.positions = posE
        self.scaffold_pref = pref_deg          # the ordered scaffold (for plotting)
        self.ee_initial = int(ee_edges.size)
        self.reset_state()
