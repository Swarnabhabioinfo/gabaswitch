"""Structured sensory input with a developmental experience schedule.

Inputs tile a circular feature axis (orientation-like, wrapping at 180 deg;
equally a tonotopic or whisker axis).  A stimulus is a Gaussian "bump" of
activity centred on one feature.  Two regimes, switched by ``sensory_onset_pcw``:

* **Prenatal** (before sensory onset): spontaneous, wave-like activity with
  *randomly* placed bumps -- the retinal-wave analogue that pre-patterns cortex
  but carries no environmental structure.
* **Postnatal** (after onset): the fixed environmental ensemble -- bumps drawn
  from ``n_patterns`` evenly spaced feature centres, delivered at higher rate.

Crucially, structured experience arrives on a **fixed real-world schedule**.
If the critical-period plasticity window is slid later (e.g. by a KCC2 delay),
it falls out of register with this fixed experience -- the mechanism by which a
mistimed switch degrades map formation.
"""

from __future__ import annotations

import numpy as np

from .utils import get_rng

__all__ = ["SensoryEnvironment"]


def _circ_dist(a, b, period=180.0):
    d = np.abs(a - b) % period
    return np.minimum(d, period - d)


class SensoryEnvironment:
    """Generator of per-bout feedforward input-rate schedules.

    Parameters
    ----------
    N_in : int
        Number of input (thalamic) neurons tiling the feature axis.
    n_patterns : int
        Number of discrete environmental stimuli / evaluation feature bins.
    tuning_width : float
        Std (deg) of the Gaussian input bump.
    base_rate, peak_rate : float
        Background and peak input firing rates (Hz).
    spont_rate_frac : float
        Peak-rate multiplier during the prenatal spontaneous regime.
    sensory_onset_pcw : float
        Age at which structured environmental input begins (eye-opening /
        environmental onset).  Held on a fixed real-world schedule.
    frames_per_bout : int
        Number of stimulus presentations per bout.
    frame_dur_ms : float
        Duration of each presentation (ms).
    """

    def __init__(self, N_in: int = 32, n_patterns: int = 16,
                 tuning_width: float = 18.0,
                 base_rate: float = 4.0, peak_rate: float = 55.0,
                 spont_rate_frac: float = 0.6,
                 sensory_onset_pcw: float = 46.0,
                 frames_per_bout: int = 20, frame_dur_ms: float = 50.0,
                 period: float = 180.0):
        self.N_in = int(N_in)
        self.n_patterns = int(n_patterns)
        self.tuning_width = float(tuning_width)
        self.base_rate = float(base_rate)
        self.peak_rate = float(peak_rate)
        self.spont_rate_frac = float(spont_rate_frac)
        self.sensory_onset_pcw = float(sensory_onset_pcw)
        self.frames_per_bout = int(frames_per_bout)
        self.frame_dur_ms = float(frame_dur_ms)
        self.period = float(period)

        self.input_features = np.linspace(0.0, period, self.N_in, endpoint=False)
        self.pattern_centers = np.linspace(0.0, period, self.n_patterns,
                                           endpoint=False)

    # ------------------------------------------------------------------ #
    def _bump(self, center: float, peak: float) -> np.ndarray:
        """Input-rate vector for a bump centred at ``center`` feature."""
        d = _circ_dist(self.input_features, center, self.period)
        g = np.exp(-0.5 * (d / self.tuning_width) ** 2)
        return self.base_rate + peak * g

    def _nearest_pattern(self, center: float) -> int:
        d = _circ_dist(self.pattern_centers, center, self.period)
        return int(np.argmin(d))

    def bout(self, pcw: float, dt: float, rng=None, structured: bool = None) -> dict:
        """Build the stimulus schedule for one bout at age ``pcw``.

        ``structured`` forces the regime (used by probes); default follows
        ``sensory_onset_pcw``.
        """
        rng = get_rng(rng)
        if structured is None:
            structured = pcw >= self.sensory_onset_pcw

        n_frames = self.frames_per_bout
        stim_frames = np.empty((n_frames, self.N_in))
        pattern_of_frame = np.empty(n_frames, dtype=np.int64)
        for f in range(n_frames):
            if structured:
                p = int(rng.integers(self.n_patterns))
                center = self.pattern_centers[p]
                stim_frames[f] = self._bump(center, self.peak_rate)
                pattern_of_frame[f] = p
            else:
                center = float(rng.uniform(0.0, self.period))
                stim_frames[f] = self._bump(center,
                                            self.peak_rate * self.spont_rate_frac)
                pattern_of_frame[f] = self._nearest_pattern(center)

        frame_steps = int(round(self.frame_dur_ms / dt))
        return {
            "stim_frames": stim_frames,
            "frame_steps": frame_steps,
            "pattern_of_frame": pattern_of_frame,
            "n_patterns": self.n_patterns,
        }

    def probe(self, dt: float, repeats: int = 2, rng=None) -> dict:
        """A balanced structured schedule presenting every pattern equally.

        Used to read out the map cleanly (plasticity is frozen by the caller).
        """
        rng = get_rng(rng)
        order = np.tile(np.arange(self.n_patterns), repeats)
        rng.shuffle(order)
        n_frames = order.size
        stim_frames = np.empty((n_frames, self.N_in))
        pattern_of_frame = np.empty(n_frames, dtype=np.int64)
        for f, p in enumerate(order):
            stim_frames[f] = self._bump(self.pattern_centers[p], self.peak_rate)
            pattern_of_frame[f] = int(p)
        frame_steps = int(round(self.frame_dur_ms / dt))
        return {
            "stim_frames": stim_frames,
            "frame_steps": frame_steps,
            "pattern_of_frame": pattern_of_frame,
            "n_patterns": self.n_patterns,
        }
