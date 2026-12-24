"""Shared configuration + a small disk cache for the experiment scripts.

Every experiment uses the same age grid, seed and bout count so their figures
are mutually consistent, and a pickle cache keyed on the full parameter set so
re-running (or sharing results across experiments) is fast.  Delete the
``results/cache`` directory to force recomputation.
"""

from __future__ import annotations

import hashlib
import os
import pickle

import numpy as np

from gabaswitch import BrainSpanGrounding, make_phenotype

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGDIR = os.path.join(HERE, "figures")
RESDIR = os.path.join(HERE, "results")      # machine-written records, one JSON per script
CACHEDIR = os.path.join(HERE, "results", "cache")

SEED = 7
N_BOUTS = 5

# Bump when the model/metrics change so stale pickles are never reused.  The key
# below also captures name/seed/bouts/grid/overrides/dev_fn_tag, but NOT the
# NetworkConfig/BiophysConfig defaults -- so if you edit those, bump this too.
CACHE_VERSION = 4

# Log-spaced ages, denser through the critical window (40-120 pcw).
GRID = np.unique(np.round(np.concatenate([
    np.geomspace(20, 40, 5),
    np.geomspace(42, 120, 13),
    np.geomspace(130, 500, 7),
]), 1))

# One BrainSpan fit shared by every phenotype (built lazily).
_GROUNDING = None


def grounding() -> BrainSpanGrounding:
    global _GROUNDING
    if _GROUNDING is None:
        _GROUNDING = BrainSpanGrounding()
    return _GROUNDING


def _key(name, seed, n_bouts, grid, overrides, dev_fn_tag):
    h = hashlib.md5()
    h.update(repr((CACHE_VERSION, name, seed, n_bouts, np.round(grid, 2).tolist(),
                   sorted(overrides.items()), dev_fn_tag)).encode())
    return f"{name}_{seed}_v{CACHE_VERSION}_{h.hexdigest()[:10]}"


def run_phenotype(name, seed=SEED, n_bouts=N_BOUTS, grid=None, cache=True,
                  dev_fn=None, dev_fn_tag="", **overrides):
    """Develop one phenotype and return its history dict (cached to disk)."""
    grid = GRID if grid is None else grid
    key = _key(name, seed, n_bouts, grid, overrides, dev_fn_tag)
    path = os.path.join(CACHEDIR, key + ".pkl")
    if cache and os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    net = make_phenotype(name, seed=seed, grounding=grounding(), **overrides)
    hist = net.develop(grid, n_bouts=n_bouts, probe=True, dev_fn=dev_fn)
    if cache:
        os.makedirs(CACHEDIR, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(hist, f)
    return hist


def adult_index(hist) -> int:
    return int(len(hist["pcw"]) - 1)


def maturation_age(hist, frac=0.8, reference_adult=None):
    """Age (pcw) at which selectivity first reaches ``frac`` of an adult target.

    ``reference_adult`` lets both phenotypes be scored against the *same* bar
    (e.g. the typical adult level), so a phenotype that never reaches it returns
    NaN rather than being flattered by self-normalisation.
    """
    sel = np.asarray(hist["mean_selectivity"], dtype=float)
    ref = reference_adult if reference_adult is not None else np.nanmean(sel[-3:])
    if ref <= 0:
        return np.nan
    idx = np.where(sel >= frac * ref)[0]
    return float(hist["pcw"][idx[0]]) if idx.size else np.nan
