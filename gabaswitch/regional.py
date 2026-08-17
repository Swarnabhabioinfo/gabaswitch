"""Regional heterogeneity: the BrainSpan -> Desikan-Killiany topographic bridge.

Exp 6 applies the developmental delay uniformly. Real cortex matures on a
sensory-to-association gradient: primary sensory areas (V1, A1) reach their
critical periods early and briefly, association cortex (prefrontal) late and
protractedly. A *fixed* KCC2 delay therefore does unequal damage -- it pushes an
early, short window past its (early) structural brake, while a protracted window
absorbs the same delay.

This module reads each region's developmental *timing* from the BrainSpan data
(the maturation midpoint of its "Late" gene archetype, per anatomical area),
maps BrainSpan areas onto the 68 Desikan-Killiany nodes, converts timing into a
per-region critical-period closure age (``brake``), and -- via a deficit curve
measured from the Project-1 spiking model -- into a per-region **atypicality**.
Feeding that vector to :class:`gabaswitch.connectome.HopfConnectome` turns Exp 6
into a *topographic prediction*: which functional networks lose the most
connectivity.

The BrainSpan->DK area map and the DK->Yeo-7 network map are standard but
approximate; they are documented lookup tables, easily edited.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from .brainspan import DEFAULT_BRAINSPAN_DIR, DEFAULT_LABELS_PATH
from .connectome import DK_REGIONS
from .utils import minmax

__all__ = [
    "BRAINSPAN_AREA_OF_DK", "DK_NETWORK", "brainspan_area_midpoints",
    "dk_maturation_pcw", "maturation_to_brake", "deficit_from_brake",
    "node_networks", "network_mean_fc",
]

# Which BrainSpan neocortical area supplies each DK region's developmental timing.
BRAINSPAN_AREA_OF_DK = {
    "pericalcarine": "V1C", "cuneus": "V1C", "lingual": "V1C",
    "lateraloccipital": "V1C",
    "transversetemporal": "A1C",
    "postcentral": "S1C",
    "precentral": "M1C", "paracentral": "M1C",
    "superiorparietal": "IPC", "inferiorparietal": "IPC", "supramarginal": "IPC",
    "inferiortemporal": "ITC", "fusiform": "ITC", "entorhinal": "ITC",
    "parahippocampal": "ITC",
    "superiortemporal": "STC", "bankssts": "STC", "middletemporal": "STC",
    "temporalpole": "STC",
    "lateralorbitofrontal": "OFC", "medialorbitofrontal": "OFC",
    "parsopercularis": "VFC", "parstriangularis": "VFC", "parsorbitalis": "VFC",
    "insula": "VFC",
    "rostralmiddlefrontal": "DFC", "caudalmiddlefrontal": "DFC",
    "superiorfrontal": "DFC", "frontalpole": "DFC",
    "caudalanteriorcingulate": "MFC", "rostralanteriorcingulate": "MFC",
    "posteriorcingulate": "MFC", "isthmuscingulate": "MFC", "precuneus": "MFC",
}

# Approximate DK -> Yeo-7 functional network assignment.
DK_NETWORK = {
    "cuneus": "Visual", "lateraloccipital": "Visual", "lingual": "Visual",
    "pericalcarine": "Visual",
    "precentral": "Somatomotor", "postcentral": "Somatomotor",
    "paracentral": "Somatomotor", "transversetemporal": "Somatomotor",
    "superiorparietal": "DorsalAttn", "inferiortemporal": "DorsalAttn",
    "insula": "Salience", "parsopercularis": "Salience",
    "supramarginal": "Salience", "caudalanteriorcingulate": "Salience",
    "entorhinal": "Limbic", "temporalpole": "Limbic",
    "lateralorbitofrontal": "Limbic", "medialorbitofrontal": "Limbic",
    "parahippocampal": "Limbic",
    "rostralmiddlefrontal": "Control", "caudalmiddlefrontal": "Control",
    "inferiorparietal": "Control", "parstriangularis": "Control",
    "parsorbitalis": "Control",
    "superiorfrontal": "Default", "precuneus": "Default",
    "posteriorcingulate": "Default", "isthmuscingulate": "Default",
    "rostralanteriorcingulate": "Default", "middletemporal": "Default",
    "superiortemporal": "Default", "bankssts": "Default",
    "frontalpole": "Default", "fusiform": "Default",
}

NETWORKS = ["Visual", "Somatomotor", "DorsalAttn", "Salience", "Limbic",
            "Control", "Default"]


def _logistic(log_age, mid, slope):
    z = np.clip(slope * (log_age - mid), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def brainspan_area_midpoints(brainspan_dir=DEFAULT_BRAINSPAN_DIR,
                             labels_path=DEFAULT_LABELS_PATH, min_samples=6):
    """Late-gene maturation midpoint (pcw) per BrainSpan neocortical area.

    Returns ``{area: midpoint_pcw}`` (logistic fit to the area's z-scored
    Late-gene archetype vs log-age). Falls back to ``{}`` if data is absent.
    """
    import os
    try:
        expr = np.load(os.path.join(brainspan_dir, "brainspan_bulk_expr.npy"))
        ages = np.load(os.path.join(brainspan_dir,
                                    "brainspan_sample_ages.npy")).astype(float)
        structs = np.load(os.path.join(brainspan_dir,
                                       "brainspan_sample_structures.npy"),
                          allow_pickle=True)
        labels = np.load(labels_path, allow_pickle=True)
    except Exception:
        return {}
    if expr.shape[0] != labels.shape[0]:
        return {}
    late = np.asarray(labels) == "Late"
    E = np.log2(expr + 1.0)
    Ez = (E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-9)
    out = {}
    for area in np.unique(structs):
        m = structs == area
        if m.sum() < min_samples:
            continue
        a = ages[m]
        v = Ez[late][:, m].mean(0)
        ua = np.unique(a)
        traj = np.array([v[a == x].mean() for x in ua])
        traj = minmax(traj, 0.0, 1.0)
        try:
            p0 = [np.log2(28.0), 3.0]
            bounds = ([np.log2(ua.min()), 0.3], [np.log2(ua.max()), 40.0])
            popt, _ = curve_fit(_logistic, np.log2(ua), traj, p0=p0,
                                bounds=bounds, maxfev=20000)
            out[str(area)] = float(2.0 ** popt[0])
        except Exception:
            out[str(area)] = float(np.interp(0.5, traj, ua))
    return out


def dk_maturation_pcw(midpoints=None):
    """Per-node maturation age (pcw) for the 68 DK nodes (both hemispheres).

    Nodes whose BrainSpan area is missing take the cohort-mean midpoint.
    """
    if midpoints is None:
        midpoints = brainspan_area_midpoints()
    mean_mp = float(np.mean(list(midpoints.values()))) if midpoints else 29.0
    per_region = []
    for r in DK_REGIONS:
        area = BRAINSPAN_AREA_OF_DK.get(r)
        per_region.append(midpoints.get(area, mean_mp))
    per_region = np.array(per_region)
    return np.concatenate([per_region, per_region])   # mirror to right hemisphere


def maturation_to_brake(mat_pcw, brake_range=(58.0, 110.0)):
    """Map maturation age -> critical-period closure age (brake).

    Earliest-maturing region -> earliest brake (shortest, most vulnerable window);
    latest -> most protracted. Uses *log* maturation, because the fitted midpoints
    span an order of magnitude (primary sensory ~24 pcw to prefrontal >200 pcw --
    protracted PFC maturation), so a linear map would compress every non-frontal
    region together.
    """
    lo, hi = brake_range
    return lo + (hi - lo) * minmax(np.log(np.maximum(mat_pcw, 1.0)), 0.0, 1.0)


def deficit_from_brake(brake_vec, brake_grid, deficit_grid):
    """Interpolate the spiking-model deficit(brake) curve at each node's brake."""
    order = np.argsort(brake_grid)
    return np.interp(brake_vec, np.asarray(brake_grid)[order],
                     np.asarray(deficit_grid)[order])


def node_networks():
    """Length-68 array of network labels for the DK nodes (both hemispheres)."""
    per = np.array([DK_NETWORK.get(r, "Default") for r in DK_REGIONS])
    return np.concatenate([per, per])


def network_mean_fc(FC, networks):
    """Mean within-network FC per network. Returns ``{network: mean_fc}``."""
    out = {}
    for net in NETWORKS:
        idx = np.where(networks == net)[0]
        if idx.size < 2:
            out[net] = float("nan")
            continue
        sub = FC[np.ix_(idx, idx)]
        iu = np.triu_indices(idx.size, 1)
        out[net] = float(np.nanmean(sub[iu]))
    return out
