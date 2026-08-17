# gabaswitch — a developmental GABA-switch spiking model of E/I dysregulation in autism

[![CI](https://github.com/Swarnabhabioinfo/gabaswitch/actions/workflows/ci.yml/badge.svg)](https://github.com/Swarnabhabioinfo/gabaswitch/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

**In-silico modelling of dynamic excitatory/inhibitory (E/I) dysregulation and critical
periods.** Most computational "autism models" treat E/I imbalance as a *static* knob —
turn inhibition down, show hyperexcitability, call it a day. The biology is not static.
During gestation and early infancy GABA_A signalling undergoes a developmental **switch
from excitatory to inhibitory**, as the chloride importer **NKCC1** (*SLC12A2*) gives way
to the extruder **KCC2** (*SLC12A5*). `gabaswitch` builds a conductance-based spiking
network in which that switch happens *inside the synaptic equations, over simulated
developmental time* — grounded in the **exact human *SLC12A5*/*SLC12A2* BrainSpan RNA-Seq
trajectories** — and asks what a genetically-driven **delay** of the switch does to a
developing cortex.

**Central result — recovered activity is not a recovered circuit.** A single delay of the
switch mistimes the inhibition-gated **critical-period** window against an age-locked
structural brake, so a sensory feature map forms late and stays **~26 % below typical
sharpness for life — even as homeostasis renormalises firing rate (~100 %) and the E/I
conductance ratio (~95 %).** Activity recovers; structure does not. Scaled onto a real
human connectome, the same local detuning produces distance-dependent long-range
hypoconnectivity through a closed-form Lorentzian law.

> This is the "Project 1" line of work. It runs on a laptop CPU (numba-accelerated) in
> minutes. It accompanies the manuscript *"Recovered activity is not a recovered circuit:
> the emergent permanence of critical-period miswiring in a developmental model of
> autism"* (Chowdhury & Gupta).

---

## Install

```bash
git clone https://github.com/Swarnabhabioinfo/gabaswitch
cd gabaswitch
pip install -e .        # numpy, scipy, pandas, statsmodels, matplotlib
```

`numba` is optional but strongly recommended — it JIT-compiles the spiking core (~50×
faster); everything falls back to pure NumPy without it.

## Quick start

```python
from gabaswitch import make_phenotype, default_pcw_grid

net  = make_phenotype("typical", seed=0)          # a typical developmental trajectory
hist = net.develop(default_pcw_grid(), n_bouts=5)
print("adult map sharpness:", hist["mean_selectivity"][-1])

asd  = make_phenotype("asd_kcc2_delay", seed=0)   # the same network, KCC2 switch delayed
hasd = asd.develop(default_pcw_grid(), n_bouts=5)
print("adult map sharpness (ASD):", hasd["mean_selectivity"][-1])
```

Reproduce every figure:

```bash
python experiments/run_all.py            # all experiments -> figures/
python experiments/exp3_permanence.py    # or one at a time
pytest                                   # the test suite pins the qualitative results
```

Phenotypes: `typical`, `asd_kcc2_delay` (the core model), `asd_pruning_deficit`,
`asd_combined`.

---

## What the experiments show

**Core mechanism (self-contained, model-only).**
1. **`exp1_gaba_switch`** — the E_GABA reversal potential fit to the exact *SLC12A5*/*SLC12A2*
   BrainSpan trajectories; the functional sign-switch (chloride crossover c = 0.5) lands at
   **≈56 pcw**. The critical period is built as *permissive gate (inhibition) × age-locked brake*.
2. **`exp2_critical_period_map`** — a typical network builds a sharp, diverse feature map; the
   KCC2-delay network's map forms **late and blurred**.
3. **`exp3_permanence`** — **the headline.** In adulthood the delayed phenotype's E/I ratio
   recovers to ~95 % and firing rate to ~100 %, yet **map sharpness stays ~26 % below typical,
   permanently**. A delay dose–response confirms specificity.
4. **`exp4/exp5`** — a switch-restoring rescue (a KCC2 enhancer / bumetanide analogue) recovers
   the map **only inside an early developmental window** — an inverted-U over onset; dosing at
   the ages the bumetanide trials used recovers ~0 %. Treat early, stratify by severity.
6. **`exp6/exp11`** — micro→macro: the local detuning on a Hopf neural-mass connectome yields
   distance-dependent long-range hypoconnectivity, matching a closed-form Lorentzian FC law.
7. **`exp7`** — a falsifiable regional vulnerability gradient (early-maturing sensory networks
   predicted most affected).
12–15. **`exp12/exp13`** analytic two-timescale reduction of the permanence paradox; **`exp14`**
   a direct falsification test; **`exp15`** a nonlinear controllability probe (the
   orthogonal-subspace picture holds only in an idealised limit).

**Empirical contact (needs third-party data — see below).**
8. **`exp8`** — ABIDE-I (1102 subjects): ASD shows **widespread hypoconnectivity** (7/7 networks
   reduced, mean ΔFC −0.024); the *fine* maturation-timing gradient is **not** supported.
9. **`exp9`** — independent ABIDE-II: the effect **does not replicate — it attenuates to a null**
   (standard/motion/no-regress mean ΔFC = −0.0001 / +0.016 / −0.0004; no network survives
   correction). The lone positive is a small motion-regressed subsample that reverts to ≈0 on the
   same subjects without nuisance regression — attenuation, **not** a reversal.
10. **`exp10`** — real HCP connectome (Hansen et al.): topological **hub-ness alone is null**;
    a timing-dominated composite is at most **suggestive** (spin-robust in ABIDE-II, borderline in
    ABIDE-I). Verdict: suggestive, not conclusive.
22. **`exp22`** — a pre-specified sensory/RRB biotype (ADOS) is a **held-out null**; naive clinical
    stratification does not rescue the non-replication.

**Extensions.**
- **`exp23_pv_sst_gamma`** — a PV⁺/SST⁺ PING network; gamma is paced by the PV pathway, and
  (honestly) the reversal-shift delay *alone* preserves gamma once the switch completes, so the
  clinical gamma deficit is predicted to require an additional structural PV/PNN mechanism.
- **`exp24_closed_loop`** — an online controller that doses only while the map lags recovers ≈35 %
  of the deficit versus ≈0 % for a dose-matched fixed schedule.
- **`exp25_task_evoked`** — sensory *reception* is intact (phase-locking preserved), but
  sensory→whole-brain propagation falls ≈18 %: an integration deficit, not a reception one.
- **`exp26_cross_species`** — the ≈56 pcw switch maps to mouse ≈P12 and predicts a
  KCC2-enhancer / bumetanide rescue window of ≈P0–P15 (most effective near P8) for mouse ASD models.

---

## Honest empirical verdict

The generative modelling (exp 1–7, 11–15) is a coherent, reproducible, multi-scale account
that is robust *in-model*. The empirical claims are deliberately **calibrated**: ASD
hypoconnectivity matches ABIDE-I but **attenuates to a null in ABIDE-II** (a genuine
cohort instability), hub-ness alone is null, and the timing composite is only suggestive.
The honest headline is a **mechanistic existence proof / *sufficiency* claim, not a
validated biomarker**: one mistimed developmental step is *enough* to generate these
signatures where they appear. A pre-registration + robustness workflow that *caught its own
false positive* is offered as a durable contribution.

---

## Package layout

| Path | Contents |
|---|---|
| `gabaswitch/` | the package: `neuron` (spiking core), `network`, `plasticity`, `developmental` (the schedule), `connectome` (Hopf bridge), `celltype` (PV/SST), `brainspan` (gene grounding), `regional`, `metrics`, `plotting` |
| `experiments/` | `exp1`–`exp26` + `run_all.py`, `build_brainspan_chloride.py`, `make_composites.py` |
| `tests/` | qualitative-result regression tests (`pytest`) |
| `data/` | small version-controlled derived tables (`brainspan_chloride/`, `hcp_connectome/`) |
| `docs/` | model and derivation notes (`MODEL.md`, `DERIVATION.md`, `PERMANENCE_DERIVATION.md`, …) |

## Data provenance

- **Switch timing** is grounded in the exact human *SLC12A5* (KCC2) and *SLC12A2* (NKCC1)
  RPKM trajectories from the BrainSpan *RNA-Seq Gencode v10 summarized to genes* release,
  processed by `experiments/build_brainspan_chloride.py`; the derived table is version-controlled
  in `data/brainspan_chloride/`. If the raw BrainSpan matrix is absent, the code falls back to a
  668-gene Early/Late population-archetype proxy and then to literature-parameterised curves, and
  records `grounding.provenance` accordingly — no result is silently ungrounded.
- **Third-party imaging data** (ABIDE-I/II resting-state fMRI; the Hansen et al. HCP consensus
  connectome) are **not redistributed here**. Experiments that need them read from a directory set
  by the **`NEUROGEN_DATA`** environment variable (default `/DATA/NeuroGen-4D-Starter/Objective 2`)
  and **self-skip with a message** if it is absent, so the core model experiments run standalone.
  See the paper's Data-availability statement for the public sources.

## Reproducibility & numerical rigor

Every stochastic component draws from one seeded `numpy.random.Generator` threaded through the
whole trajectory; a fixed `seed` reproduces an entire development. The background white-noise
current uses a correct **Euler–Maruyama** step (`ξ·√dt`), so results are invariant to the
integration timestep `dt`. The `tests/` suite pins the switch monotonicity, the delay-shifted
window, the permanent selectivity gap, and homeostatic rate stabilisation.

## Citing

If you use this software, please cite it via [`CITATION.cff`](CITATION.cff) and the accompanying
paper (Chowdhury & Gupta). The tamper-evident forward-looking prediction is separately archived at
[`gabaswitch-autism-preregistration`](https://github.com/Swarnabhabioinfo/gabaswitch-autism-preregistration).

## License

MIT — see [`LICENSE`](LICENSE).
