"""Slow, between-bout plasticity: homeostasis, recurrent Hebb, and pruning.

Three processes run once per bout, on the whole network state, complementing
the fast spike-timing STDP inside :func:`gabaswitch.neuron.run_bout`:

* **Homeostatic synaptic scaling** (Turrigiano, 2008): each excitatory cell
  multiplicatively rescales its incoming *feedforward* weights toward a target
  firing rate.  This is the process that lets the network renormalise its E/I
  *activity* in adulthood -- the linchpin of the permanence dissociation: rates
  recover even though the structural map laid down in the critical window does
  not.
* **Recurrent Hebbian consolidation**: co-active E->E pairs strengthen, forming
  local assemblies (correlation of the per-feature response profiles).
* **Structural pruning**: the weakest surviving E->E synapses are permanently
  removed at a developmentally scheduled rate.  An ASD ``pruning_deficit``
  slows this, leaving excess weak recurrent synapses -- the "high local
  recurrent connectivity" phenotype.
"""

from __future__ import annotations

import numpy as np

__all__ = ["threshold_homeostasis", "homeostatic_scale", "recurrent_hebb",
           "structural_prune", "alive_ee_count"]


def threshold_homeostasis(net_state: dict, spike_counts: np.ndarray, dur_s: float,
                          target_E: float, target_I: float, rate: float = 0.15,
                          theta_min: float = -8.0, theta_max: float = 30.0) -> None:
    """Intrinsic homeostasis: adapt each cell's firing threshold toward a target.

    ``theta_i += rate * (r_i - target)`` (mV), clipped.  This stabilises firing
    rate *without touching synaptic weights*, so the feature map laid down by
    STDP during the critical window is preserved into adulthood even as the E/I
    activity regime renormalises -- the substrate of the permanence dissociation.
    It also prevents the pathology where scaling feedforward weights alone must
    crush them to zero to counter GABA/recurrent-driven hyperexcitation.
    """
    theta = net_state["theta"]
    N_E = net_state["N_E"]
    r = spike_counts.astype(float) / max(dur_s, 1e-9)
    tgt = np.empty_like(r)
    tgt[:N_E] = target_E
    tgt[N_E:] = target_I
    theta += rate * (r - tgt)
    np.clip(theta, theta_min, theta_max, out=theta)


def homeostatic_scale(net_state: dict, spike_counts: np.ndarray, dur_s: float,
                      target_rate: float, rate: float = 0.02,
                      wmin: float = 0.0, wmax: float = None,
                      leak: float = 0.0, rng=None) -> None:
    """Multiplicatively scale each E cell's feedforward weights toward target.

    ``dW_i / W_i = rate * (target - r_i) / target`` per bout, clipped to a
    bounded per-bout change for stability.  Modifies ``net_state['W_ff']`` in
    place.

    ``leak`` (default 0) injects a controlled **direction-subspace leak** into
    the rate-error correction, used by ``exp14`` to falsify-test the permanence
    principle in the full spiking model.  A perfectly multiplicative homeostat
    (``leak = 0``) applies the correction *radially* along ``w`` -- pure
    magnitude, so the weight direction (and hence the tuning map) is left exactly
    untouched.  With ``leak = xi > 0`` a fraction ``xi`` of the same-magnitude
    correction is redirected along a per-cell random unit direction *orthogonal
    to* ``w`` (within the afferent support), i.e. a homeostat that is only
    ``(1 - xi)``-multiplicative.  The principle predicts the frozen map deficit
    persists at ``xi = 0`` and becomes movable only for ``xi > 0``.
    """
    W = net_state["W_ff"]
    N_E = net_state["N_E"]
    r = spike_counts[:N_E].astype(float) / max(dur_s, 1e-9)
    if leak <= 0.0:
        factor = 1.0 + rate * (target_rate - r) / max(target_rate, 1e-9)
        factor = np.clip(factor, 0.9, 1.1)      # bounded per-bout change
        W *= factor[:, None]                    # radial: magnitude only
    else:
        delta = rate * (target_rate - r) / max(target_rate, 1e-9)
        delta = np.clip(delta, -0.1, 0.1)[:, None]      # same bounded magnitude
        mask = net_state["ff_mask"].astype(float)        # afferent support
        rng = rng if rng is not None else np.random.default_rng(0)
        u = rng.standard_normal(W.shape) * mask
        Wn2 = (W * W).sum(1, keepdims=True) + 1e-12
        u = u - (np.sum(u * W, axis=1, keepdims=True) / Wn2) * W   # orthogonal to w
        u = u / (np.sqrt((u * u).sum(1, keepdims=True)) + 1e-12)   # unit direction
        Wnorm = np.sqrt(Wn2)
        # same-magnitude correction, split radial (1-leak) vs orthogonal (leak)
        W += delta * ((1.0 - leak) * W + leak * Wnorm * u)
    if wmax is not None:
        np.clip(W, wmin, wmax, out=W)
    else:
        np.clip(W, wmin, None, out=W)


def recurrent_hebb(net_state: dict, resp: np.ndarray, eta: float,
                   rate: float = 0.02, wmax: float = None) -> None:
    """Strengthen co-active recurrent E->E synapses (correlational Hebb).

    ``resp`` is (N_E, n_patterns).  For each *alive* E->E edge (a -> b) the
    weight moves by ``rate * eta * corr(resp_a, resp_b)``.  Gated by the
    critical-period ``eta`` so recurrent structure also consolidates within the
    window.  Dead (pruned) edges are untouched.
    """
    ee = net_state.get("ee_edges")
    if ee is None or ee.size == 0 or eta <= 0.0:
        return
    R = np.asarray(resp, dtype=float)
    Rz = R - R.mean(1, keepdims=True)
    norm = np.sqrt((Rz ** 2).sum(1)) + 1e-9
    Rz = Rz / norm[:, None]                      # unit rows -> dot == correlation
    src = net_state["rec_src_of_edge"][ee]
    tgt = net_state["rec_targets"][ee]
    alive = net_state["rec_alive"][ee]
    corr = np.einsum("ij,ij->i", Rz[src], Rz[tgt])
    dw = rate * eta * corr * alive
    w = net_state["rec_w"]
    neww = w[ee] + dw
    if wmax is not None:
        neww = np.clip(neww, 0.0, wmax)
    else:
        neww = np.maximum(neww, 0.0)
    w[ee] = neww * alive                          # keep dead edges at 0


def structural_prune(net_state: dict, pruning_rate: float,
                     base_fraction: float = 0.04,
                     protect_frac: float = None) -> int:
    """Permanently remove the weakest surviving E->E synapses.

    A fraction ``base_fraction * pruning_rate`` of the *currently alive* E->E
    edges with the smallest weights are set dead (weight 0, ``rec_alive`` False)
    each bout.  Returns the number of edges pruned this call.  Pruning is
    monotone -- dead edges never return -- so a low ``pruning_rate`` (ASD
    deficit) leaves permanently denser recurrent wiring.
    """
    ee = net_state.get("ee_edges")
    if ee is None or ee.size == 0 or pruning_rate <= 0.0:
        return 0
    alive_mask = net_state["rec_alive"][ee]
    alive_idx = ee[alive_mask]
    if alive_idx.size == 0:
        return 0
    n_prune = int(np.floor(base_fraction * pruning_rate * alive_idx.size))
    if n_prune < 1:
        return 0
    w = net_state["rec_w"]
    weakest = alive_idx[np.argsort(w[alive_idx])[:n_prune]]
    w[weakest] = 0.0
    net_state["rec_alive"][weakest] = False
    return int(n_prune)


def alive_ee_count(net_state: dict) -> int:
    """Number of surviving recurrent E->E synapses."""
    ee = net_state.get("ee_edges")
    if ee is None or ee.size == 0:
        return 0
    return int(net_state["rec_alive"][ee].sum())
