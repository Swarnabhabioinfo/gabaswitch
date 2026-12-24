"""Small shared utilities: RNG handling, smoothing, and shape helpers.

Centralising RNG construction keeps every stochastic component on the modern
``numpy.random.Generator`` API and makes seeding reproducible across the whole
developmental simulation (the network threads a single generator through every
epoch so that a fixed ``seed`` reproduces an entire developmental trajectory).
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "get_rng",
    "sigmoid",
    "smooth",
    "minmax",
    "seed_numba",
    "HAVE_NUMBA",
]

try:  # optional acceleration for the spiking core
    import numba  # noqa: F401

    HAVE_NUMBA = True
except Exception:  # pragma: no cover - numba is optional
    HAVE_NUMBA = False


def get_rng(seed=None) -> np.random.Generator:
    """Return a :class:`numpy.random.Generator`.

    Accepts an int seed, an existing generator (returned as-is so a caller can
    thread one generator through a whole experiment), or ``None`` for a fresh
    unseeded generator.
    """
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


def sigmoid(x, k: float = 1.0, x0: float = 0.0):
    """Logistic sigmoid ``1 / (1 + exp(-k (x - x0)))`` (overflow-safe)."""
    z = np.clip(k * (np.asarray(x, dtype=float) - x0), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def smooth(y, window: int = 5):
    """Reflect-padded moving average. ``window`` is clipped to the signal length.

    Used to denoise the empirical BrainSpan archetype trajectories, which are
    averages over a handful of donors per age and are consequently spiky.
    """
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        return y
    window = int(max(1, min(window, y.size)))
    if window == 1:
        return y.copy()
    kernel = np.ones(window) / window
    pad = window // 2
    ypad = np.pad(y, pad, mode="reflect")
    out = np.convolve(ypad, kernel, mode="same")
    return out[pad:pad + y.size]


def minmax(y, lo: float = 0.0, hi: float = 1.0, eps: float = 1e-12):
    """Rescale ``y`` to ``[lo, hi]`` by its own min/max (constant -> ``lo``)."""
    y = np.asarray(y, dtype=float)
    ymin, ymax = float(np.min(y)), float(np.max(y))
    if ymax - ymin < eps:
        return np.full_like(y, lo)
    return lo + (hi - lo) * (y - ymin) / (ymax - ymin)


def seed_numba(seed: int) -> None:  # pragma: no cover - depends on numba
    """Seed numba's internal RNG so the JIT-compiled core is reproducible."""
    if not HAVE_NUMBA:
        return
    import numba

    @numba.njit(cache=True)
    def _s(x):
        np.random.seed(x)

    _s(int(seed) % (2 ** 31 - 1))
