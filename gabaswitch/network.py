"""DevelopmentalNetwork: the model that ties every timescale together.

A single object owns the connectivity and state and stitches thousands of fast
spiking bouts (:mod:`gabaswitch.neuron`) into a developmental trajectory driven
by the slow BrainSpan-grounded schedule (:mod:`gabaswitch.developmental`).

Architecture
------------
* ``N_in`` thalamic inputs tiling a circular feature axis -> dense **plastic**
  feedforward synapses onto ``N_E`` excitatory cortical cells (the map).
* ``N_E`` excitatory + ``N_I`` inhibitory conductance-based LIF cells, sparsely
  and randomly recurrently connected.  Recurrent E->E is Hebbian-plastic and
  prunable; E->I / I->E / I->I are structural.  Inhibitory drive is gated by the
  developmental ``gaba_syn_scale`` and its reversal potential by ``E_gaba``.

Each bout: run the spiking core, then apply homeostatic scaling, recurrent
Hebbian consolidation, and structural pruning.  ``develop()`` returns a full
history; ``probe_map()`` reads the map out with plasticity frozen.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace as dc_replace

import numpy as np

from . import metrics as M
from .brainspan import BrainSpanGrounding
from .developmental import PHENOTYPES, DevelopmentalSchedule
from .neuron import BiophysConfig, run_bout
from .plasticity import (alive_ee_count, homeostatic_scale, recurrent_hebb,
                         structural_prune, threshold_homeostasis)
from .stimuli import SensoryEnvironment
from .utils import get_rng

__all__ = ["NetworkConfig", "DevelopmentalNetwork", "make_phenotype",
           "default_pcw_grid"]


def default_pcw_grid(n: int = 26, lo: float = 20.0, hi: float = 300.0) -> np.ndarray:
    """Log-spaced ages (pcw) from mid-gestation to ~5 yr postnatal."""
    return np.unique(np.round(np.geomspace(lo, hi, n), 1))


@dataclass
class NetworkConfig:
    N_E: int = 400
    N_I: int = 100
    N_in: int = 32
    n_patterns: int = 16
    epsilon: float = 0.12               # recurrent connection probability
    # base recurrent conductances (nS); scaled at delivery by gains
    J_EE: float = 0.10
    J_EI: float = 0.30
    J_IE: float = 2.0
    J_II: float = 1.0
    # feedforward plastic weights
    p_ff: float = 0.5                   # feedforward connection probability
    ff_init_lo: float = 0.3
    ff_init_hi: float = 0.7
    wmax_ff: float = 4.0
    wmax_rec: float = 1.0
    # STDP
    A_plus: float = 0.015
    A_minus: float = 0.0165             # slight LTD dominance -> competition
    tau_pre: float = 18.0
    tau_post: float = 18.0
    ff_to_gI_frac: float = 0.20
    # homeostasis / recurrent plasticity
    target_rate: float = 8.0            # target E firing rate (Hz)
    target_rate_I: float = 15.0         # target I firing rate (Hz)
    theta_rate: float = 0.12            # intrinsic (threshold) homeostasis rate
    homeo_rate: float = 0.02            # feedforward synaptic-scaling rate (gentle)
    homeo_leak: float = 0.0             # direction-subspace leak in the homeostat
                                        # (0 = perfectly multiplicative/orthogonal;
                                        #  >0 breaks orthogonality -- see exp14)
    # Recurrent E->E Hebbian consolidation is OFF by default: at full
    # critical-period gain it can drive runaway recurrent excitation that
    # homeostasis (which only scales feedforward) cannot contain.  The "high
    # local recurrent connectivity" ASD phenotype instead arises safely from the
    # structural pruning deficit (fewer E->E synapses removed).  Set >0 to
    # experiment with recurrent Hebbian assemblies at your own risk.
    hebb_rate: float = 0.0
    prune_base_fraction: float = 0.004
    dt: float = 0.5


class DevelopmentalNetwork:
    """The full developmental spiking model for one phenotype."""

    def __init__(self, config: NetworkConfig = None,
                 schedule: DevelopmentalSchedule = None,
                 env: SensoryEnvironment = None,
                 bio: BiophysConfig = None,
                 seed=None):
        self.cfg = config or NetworkConfig()
        self.schedule = schedule or DevelopmentalSchedule()
        self.env = env or SensoryEnvironment(N_in=self.cfg.N_in,
                                             n_patterns=self.cfg.n_patterns)
        self.bio = bio or BiophysConfig()
        self.rng = get_rng(seed)
        self._seed = seed
        self._build()

    # ------------------------------------------------------------------ #
    def _build(self):
        c = self.cfg
        N_E, N_I, N_in = c.N_E, c.N_I, c.N_in
        N = N_E + N_I
        rng = self.rng

        # --- recurrent connectivity (CSR out-edges) --------------------- #
        indptr = np.zeros(N + 1, dtype=np.int64)
        targets, weights, src_of_edge = [], [], []
        for j in range(N):
            mask = rng.random(N) < c.epsilon
            mask[j] = False
            tgt = np.where(mask)[0]
            if j < N_E:                                   # excitatory source
                w = np.where(tgt < N_E, c.J_EE, c.J_EI)
            else:                                         # inhibitory source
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

        # --- feedforward plastic weights (sparse connectivity) ---------- #
        # Each cortical cell samples a random subset of thalamic afferents, so
        # different cells are biased toward different features -- the seed of a
        # diverse (rather than degenerate single-feature) map.  Guarantee every
        # cell has at least a few afferents.
        ff_mask = (rng.random((N_E, N_in)) < c.p_ff).astype(np.uint8)
        for i in range(N_E):
            if ff_mask[i].sum() < 3:
                ff_mask[i, rng.choice(N_in, size=3, replace=False)] = 1
        W_ff = rng.uniform(c.ff_init_lo, c.ff_init_hi, size=(N_E, N_in)) * ff_mask

        # --- cortical E-cell layout (for map smoothness) ---------------- #
        side = int(np.ceil(np.sqrt(N_E)))
        gx, gy = np.meshgrid(np.arange(side), np.arange(side))
        positions = np.column_stack([gx.ravel(), gy.ravel()])[:N_E].astype(float)

        self.state = {
            "N_E": N_E, "N_I": N_I, "N_in": N_in,
            "W_ff": W_ff, "ff_mask": ff_mask,
            "rec_indptr": indptr, "rec_targets": rec_targets, "rec_w": rec_w,
            "rec_src_exc": rec_src_exc, "rec_src_of_edge": rec_src_of_edge,
            "rec_alive": rec_alive, "ee_edges": ee_edges,
            "theta": np.zeros(N),        # per-cell adaptive threshold (persists)
            "V": None, "gE": None, "gI": None, "ref": None,
            "apre_in": None, "apost": None,
        }
        self.positions = positions
        self.ee_initial = int(ee_edges.size)
        self.reset_state()

    def reset_state(self):
        c = self.cfg
        N = c.N_E + c.N_I
        st = self.state
        st["V"] = self.bio.EL + self.rng.random(N) * (self.bio.V_th - self.bio.EL)
        st["gE"] = np.zeros(N)
        st["gI"] = np.zeros(N)
        st["ref"] = np.zeros(N, dtype=np.int64)
        st["apre_in"] = np.zeros(c.N_in)
        st["apost"] = np.zeros(c.N_E)

    # ------------------------------------------------------------------ #
    def _stdp_dict(self):
        c = self.cfg
        return dict(A_plus=c.A_plus, A_minus=c.A_minus, tau_pre=c.tau_pre,
                    tau_post=c.tau_post, wmax_ff=c.wmax_ff,
                    ff_to_gI_frac=c.ff_to_gI_frac)

    def run_epoch(self, pcw: float, n_bouts: int = 3, learn: bool = True,
                  dev_override=None) -> dict:
        """Run ``n_bouts`` bouts at age ``pcw`` with learning on/off."""
        c = self.cfg
        dev = dev_override or self.schedule.state_at(pcw)
        stdp = self._stdp_dict()
        acc = {"rateE": [], "rateI": [], "gE": [], "gI": []}
        pruned = 0
        for _ in range(n_bouts):
            stim = self.env.bout(pcw, c.dt, self.rng)
            res = run_bout(self.state, stim, dev, self.bio, stdp, c.dt,
                           seed=int(self.rng.integers(2 ** 31 - 1)))
            if learn:
                # intrinsic homeostasis stabilises rate without touching the map
                threshold_homeostasis(self.state, res["spike_counts"], res["dur_s"],
                                      target_E=c.target_rate, target_I=c.target_rate_I,
                                      rate=c.theta_rate)
                # gentle multiplicative feedforward scaling keeps weights in range
                # (map-safe: scales each cell's afferents uniformly)
                if c.homeo_rate > 0:
                    homeostatic_scale(self.state, res["spike_counts"], res["dur_s"],
                                      target_rate=c.target_rate, rate=c.homeo_rate,
                                      wmax=c.wmax_ff, leak=c.homeo_leak, rng=self.rng)
                recurrent_hebb(self.state, res["resp"], eta=dev.plasticity_gain,
                               rate=c.hebb_rate, wmax=c.wmax_rec)
                pruned += structural_prune(self.state, dev.pruning_rate,
                                           base_fraction=c.prune_base_fraction)
            acc["rateE"].append(res["rateE"]); acc["rateI"].append(res["rateI"])
            acc["gE"].append(res["mean_gE_E"]); acc["gI"].append(res["mean_gI_E"])
        return {
            "rateE": float(np.mean(acc["rateE"])),
            "rateI": float(np.mean(acc["rateI"])),
            "mean_gE": float(np.mean(acc["gE"])),
            "mean_gI": float(np.mean(acc["gI"])),
            "pruned": pruned,
            "dev": dev,
        }

    def probe_map(self, pcw: float = None, repeats: int = 3,
                  dev_override=None) -> dict:
        """Read out the feature map with plasticity frozen.

        Presents every stimulus equally (``env.probe``) at the age's biophysical
        state but with the critical-period gain forced to 0, so no weights
        change.  Returns the response matrix and derived map metrics.
        """
        c = self.cfg
        if dev_override is not None:
            dev = dev_override
        elif pcw is not None:
            dev = self.schedule.state_at(pcw)
        else:
            dev = self.schedule.state_at(300.0)
        dev = dc_replace(dev, plasticity_gain=0.0)
        stim = self.env.probe(c.dt, repeats=repeats, rng=self.rng)
        # fresh, non-learning state so the probe doesn't perturb development
        saved = {k: self.state[k].copy() for k in
                 ("V", "gE", "gI", "ref", "apre_in", "apost")}
        self.reset_state()
        res = run_bout(self.state, stim, dev, self.bio, self._stdp_dict(),
                       c.dt, seed=int(self.rng.integers(2 ** 31 - 1)))
        for k, v in saved.items():
            self.state[k] = v
        resp = res["resp"]
        feat = self.env.pattern_centers
        return {
            "resp": resp,
            "mean_selectivity": M.mean_selectivity(resp, feat),
            "responsive_fraction": M.responsive_fraction(resp),
            "map_smoothness": M.map_smoothness(resp, self.positions,
                                               feature_deg=feat),
            "rateE": res["rateE"], "rateI": res["rateI"],
            "ei_ratio": M.ei_conductance_ratio(res["mean_gE_E"], res["mean_gI_E"]),
        }

    # ------------------------------------------------------------------ #
    def develop(self, pcw_grid=None, n_bouts: int = 3, probe: bool = True,
                verbose: bool = False, dev_fn=None) -> dict:
        """Run the full developmental trajectory and record a history.

        ``dev_fn(pcw) -> DevelopmentalState`` optionally overrides the schedule
        at each age -- used to inject a time-limited neuromodulatory rescue
        (see ``experiments/exp4``).  Defaults to ``schedule.state_at``.
        """
        if pcw_grid is None:
            pcw_grid = default_pcw_grid()
        pcw_grid = np.asarray(pcw_grid, dtype=float)
        hist = {k: [] for k in
                ("pcw", "E_gaba", "chloride_maturation", "plasticity_gain",
                 "inhib_maturation", "pruning_rate", "rateE", "rateI",
                 "mean_gE", "mean_gI", "ei_ratio", "mean_selectivity",
                 "responsive_fraction", "map_smoothness", "ee_alive")}
        snapshots = {}
        for pcw in pcw_grid:
            dev_override = dev_fn(pcw) if dev_fn is not None else None
            ep = self.run_epoch(pcw, n_bouts=n_bouts, learn=True,
                                dev_override=dev_override)
            dev = ep["dev"]
            rec = self.probe_map(dev_override=dev) if probe else {}
            hist["pcw"].append(float(pcw))
            hist["E_gaba"].append(dev.E_gaba)
            hist["chloride_maturation"].append(dev.chloride_maturation)
            hist["plasticity_gain"].append(dev.plasticity_gain)
            hist["inhib_maturation"].append(dev.inhib_maturation)
            hist["pruning_rate"].append(dev.pruning_rate)
            hist["rateE"].append(ep["rateE"]); hist["rateI"].append(ep["rateI"])
            hist["mean_gE"].append(ep["mean_gE"]); hist["mean_gI"].append(ep["mean_gI"])
            hist["ei_ratio"].append(M.ei_conductance_ratio(ep["mean_gE"],
                                                           ep["mean_gI"]))
            hist["mean_selectivity"].append(rec.get("mean_selectivity", np.nan))
            hist["responsive_fraction"].append(rec.get("responsive_fraction",
                                                        np.nan))
            hist["map_smoothness"].append(rec.get("map_smoothness", np.nan))
            hist["ee_alive"].append(alive_ee_count(self.state))
            snapshots[float(pcw)] = rec.get("resp")
            if verbose:
                print(f"pcw={pcw:6.1f}  Egaba={dev.E_gaba:6.1f}  "
                      f"eta={dev.plasticity_gain:4.2f}  rE={ep['rateE']:5.1f}  "
                      f"sel={rec.get('mean_selectivity', float('nan')):.3f}  "
                      f"eeAlive={hist['ee_alive'][-1]}")
        out = {k: np.asarray(v) for k, v in hist.items()}
        out["snapshots"] = snapshots
        out["label"] = self.schedule.label
        out["ee_initial"] = self.ee_initial
        out["provenance"] = self.schedule.grounding.provenance
        out["switch_pcw"] = self.schedule.grounding.switch_pcw
        return out

    # adult map readout (mature biophysics), for permanence comparisons
    def adult_map(self, pcw: float = 300.0, repeats: int = 4) -> dict:
        return self.probe_map(pcw=pcw, repeats=repeats)


# ---------------------------------------------------------------------- #
def make_phenotype(name: str, seed=None,
                   grounding: BrainSpanGrounding = None,
                   config: NetworkConfig = None,
                   env: SensoryEnvironment = None,
                   bio: BiophysConfig = None,
                   **schedule_overrides) -> DevelopmentalNetwork:
    """Construct a network for a named phenotype (see ``developmental.PHENOTYPES``).

    A shared ``grounding`` can be passed so several phenotypes reuse one
    BrainSpan fit; ``schedule_overrides`` tweak individual schedule parameters.
    """
    if name not in PHENOTYPES:
        raise KeyError(f"unknown phenotype {name!r}; choose from {list(PHENOTYPES)}")
    grounding = grounding or BrainSpanGrounding()
    params = dict(PHENOTYPES[name])
    params.update(schedule_overrides)
    schedule = DevelopmentalSchedule(grounding=grounding, **params)
    return DevelopmentalNetwork(config=config, schedule=schedule, env=env,
                                bio=bio, seed=seed)
