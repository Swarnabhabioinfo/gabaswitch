# The `gabaswitch` model — equations, algorithm, parameters

This document specifies the model precisely. Units throughout: capacitance pF,
conductance nS, potential mV, current pA, time ms; developmental age in
post-conception weeks (pcw).

---

## 1. Three coupled timescales

| Timescale | Variable | Where |
|---|---|---|
| **milliseconds** | membrane `V`, conductances `gE,gI`, spikes | `neuron.py` (JIT core) |
| **a bout (~1 s)** | STDP weights `W_ff`; response matrix | `neuron.py` + `plasticity.py` |
| **weeks (development)** | `E_GABA`, inhibition, plasticity window, pruning | `developmental.py` |

`network.develop()` steps through a grid of ages; at each age it holds the slow
(weekly) variables constant and runs several fast bouts, applying slow plasticity
between them.

---

## 2. Neuron & synapses (conductance-based LIF)

For each cortical cell *i* (80 % excitatory, 20 % inhibitory):

```
C dV_i/dt = gL (E_L − V_i) + gE_i (E_exc − V_i) + gI_i (E_GABA(t) − V_i) + I_bg + ξ_i
```

Spike when `V_i ≥ V_th + θ_i` (adaptive threshold, §5); then `V_i ← V_reset` and
an absolute refractory period. Synaptic conductances decay exponentially and are
incremented on presynaptic spikes:

```
τ_ampa dgE/dt = −gE      (+ W on a presynaptic E / feedforward spike)
τ_gaba dgI/dt = −gI      (+ w·gaba_scale(t) on a presynaptic I spike)
```

**Why conductance-based is essential.** Inhibition enters as `gI (E_GABA − V)`.
When `E_GABA > V` (immature, high [Cl⁻]ᵢ) the GABA current is **depolarising**
(and can drive spikes); when `E_GABA < V` (mature) it is **hyperpolarising**. A
current-based synapse has a fixed sign and cannot represent the switch.

Interneurons receive strong tonic drive `I_bg_I`, so inhibition is always present
and its *functional sign* is set by the developmental `E_GABA(t)`.

---

## 3. The developmental GABA switch (`developmental.py`)

Chloride-extrusion capacity from the BrainSpan-grounded transporter curves (§7):

```
c(pcw) = KCC2(pcw) / (KCC2(pcw) + NKCC1(pcw))          ∈ [0,1]
E_GABA(pcw) = E_imm + (E_mat − E_imm) · c(pcw)          E_imm=−40, E_mat=−75 mV
gaba_scale(pcw) = gaba_min + (1−gaba_min)·KCC2(pcw)     GABAergic conductance maturation
inhib(pcw) = c(pcw)                                     functional inhibition ∈ [0,1]
```

An ASD **`kcc2_delay_weeks`** adds weeks to the fitted KCC2 midpoint, sliding the
whole switch (and hence `E_GABA`, `gaba_scale`, `inhib`) later.

### Critical-period window
A permissive gate (opens as inhibition matures) × an age-locked structural brake:

```
open_gate(pcw) = σ(k_open · (inhib(pcw) − m_open))
brake(pcw)     = 1 − σ(k_brake · (log2 pcw − log2 brake_close_pcw))
η(pcw)         = η_peak · open_gate(pcw) · brake(pcw)          plasticity gain ∈ [0,1]
```

A delayed switch slides `open_gate` right; if it opens after `brake` has fallen,
`η` never fully engages → the miswiring is permanent (the model's core claim).

### Structural pruning rate
```
prune_rate(pcw) = pruning_deficit · σ(prune_slope · (log2 pcw − log2 prune_onset_pcw))
```

---

## 4. Plasticity

**Feedforward STDP** (online, in the JIT core; gated by `η(pcw)`), pair-based
with traces `a_pre` (per input), `a_post` (per E cell), decays `τ_pre,τ_post`:

```
pre spike j :  W_ij ← clip(W_ij − η·A_minus·a_post_i , 0, w_max)   ∀ connected i   (LTD)
post spike i:  W_ij ← clip(W_ij + η·A_plus ·a_pre_j , 0, w_max)   ∀ connected j   (LTP)
```

`A_minus·τ_post > A_plus·τ_pre` (slight LTD dominance) + hard bounds ⇒ competitive,
bimodal weights (Song, Miller & Abbott 2000). Feedforward is **sparse** (`p_ff`),
so different cells sample different afferents → a *diverse* map, not a degenerate
single-feature one.

**Recurrent E→E** is structural: strengthening (`recurrent_hebb`) is **off by
default** (at full `η` it can drive runaway recurrent excitation homeostasis
cannot contain); the "high recurrent connectivity" ASD trait comes from the
pruning deficit leaving more edges alive.

---

## 5. Homeostasis (the permanence linchpin)

**Intrinsic (threshold) homeostasis**, between bouts:
```
θ_i ← clip(θ_i + rate·(r_i − r_target) , θ_min, θ_max)
```
stabilises firing rate `r_i` *without touching synaptic weights*. Hence the map
laid down during the window is preserved into adulthood even as E/I **activity**
renormalises. Gentle multiplicative feedforward scaling keeps weights in range
(map-safe: it scales each cell's afferents uniformly, preserving tuning).

---

## 6. Read-outs (`metrics.py`)

- **Selectivity** (per cell): circular resultant length of the tuning curve over
  the feature axis (period 180°, so angle `2θ`). 1 = single-feature, 0 = flat.
- **Map sharpness**: activity-weighted mean selectivity over cells with ≥3 probe
  spikes (and ≥12 % of cells active, else 0 — suppresses transient artefacts).
- **E/I conductance ratio**: `⟨gE⟩/⟨gI⟩` onto E cells (gI floored, ratio capped).
- **Map similarity / permanence**: cell-wise correlation of tuning profiles vs the
  typical adult map.

---

## 7. BrainSpan grounding (`brainspan.py`)

The local BrainSpan export labels each of 668 genes only as developmentally
**Early** or **Late** (no gene symbols). KCC2 (`SLC12A5`) is a canonical Late
gene, NKCC1 (`SLC12A2`) an Early one, so we z-score each gene across samples,
average within class at each pcw to get **archetype trajectories**, and fit
logistic curves in log-age:
```
KCC2(pcw)  = σ(slope·(log2 pcw − log2 mid_K))     fit to the Late archetype (rising)
NKCC1(pcw) = 1 − σ(slope·(log2 pcw − log2 mid_N)) fit to the Early archetype (falling)
```
The fitted KCC2 midpoint (~24 pcw here) is the data-derived switch time. If the
arrays are missing, literature-parameterised canonical curves are used and
`provenance = "canonical"`.

---

## 8. Default parameters

### Biophysics (`BiophysConfig`)
| param | value | meaning |
|---|---|---|
| C, gL | 200 pF, 10 nS | τ_m = 20 ms |
| E_L, E_exc | −65, 0 mV | leak / AMPA reversal |
| V_th, V_reset | −50, −60 mV | spike threshold / reset |
| E_GABA | −40 → −75 mV | **developmental switch** |
| τ_ampa, τ_gaba | 5, 10 ms | synaptic decay |
| τ_ref (E,I) | 3, 2 ms | refractory |
| I_bg (E,I) | 45, 140 pA | background (I tonic) |
| σ_bg | 35 pA | white-noise current amplitude (Euler–Maruyama; dt-invariant) |
| delay | 1.5 ms | recurrent conduction |

### Network / plasticity (`NetworkConfig`)
| param | value | meaning |
|---|---|---|
| N_E, N_I, N_in | 400, 100, 32 | sizes |
| n_patterns | 16 | feature bins |
| ε | 0.12 | recurrent connectivity |
| J_EE,J_EI,J_IE,J_II | 0.10, 0.30, 2.0, 1.0 nS | base recurrent weights |
| p_ff | 0.5 | feedforward sparsity |
| w_max (ff) | 4.0 nS | STDP bound |
| A_plus, A_minus | 0.015, 0.0165 | STDP rates (LTD-dominant) |
| τ_pre, τ_post | 18, 18 ms | STDP traces |
| target_rate (E,I) | 8, 15 Hz | homeostatic targets |
| θ_rate | 0.12 | intrinsic-homeostasis rate |
| prune_base_fraction | 0.004 | pruning per bout |
| dt | 0.5 ms | integration step |

### Developmental schedule (`DevelopmentalSchedule`)
| param | value | meaning |
|---|---|---|
| gaba_min | 0.40 | immature GABA conductance floor |
| m_open, k_open | 0.40, 9.0 | permissive gate |
| brake_close_pcw, k_brake | 60, 4.5 | age-locked brake |
| prune_onset_pcw, prune_slope | 46, 2.5 | pruning ramp |
| **kcc2_delay_weeks** | 0 / 45 | typical / ASD |
| **pruning_deficit** | 1.0 / <1 | typical / ASD |
| **exc_gain** | 1.0 / >1 | typical / ASD |

Parameter magnitudes are chosen for legible dynamics on the abstracted
developmental axis; the *direction* and *permanence* of the effects are robust to
them (see `experiments/exp3` dose-response and the multi-seed tests), which is the
scientific claim — not the exact numbers.

---

## 9. Algorithm

```
develop(pcw_grid, n_bouts):
  for pcw in pcw_grid:                     # slow loop (weeks)
    dev ← schedule.state_at(pcw)           # E_GABA, gaba_scale, η, prune_rate
    for _ in range(n_bouts):               # fast bouts (~1 s each)
      stim ← environment.bout(pcw)         # spontaneous (pre-onset) or structured
      run_bout(...)                        # LIF + online feedforward STDP (JIT)
      threshold_homeostasis(...)           # stabilise rate (weights untouched)
      feedforward_scaling(...); structural_prune(...)
    probe_map(dev with η=0)                # read the map, plasticity frozen
    record(selectivity, rates, E/I, E_GABA, η, alive E→E, ...)
```

---

## 10. Whole-brain bridge (`connectome.py`, Exp 6)

The macro scale reduces each cortical region to a **Hopf neural mass** (Stuart-
Landau normal form — the canonical description of a region near its oscillatory
E/I bifurcation) and couples 68 of them on a structural connectome.

**Structural connectome (surrogate).** 68 regions (34/hemisphere, real DK names)
on a mirrored half-ellipsoid cortical shell; weights by the exponential distance
rule with a homotopic boost:
```
SC_ij = exp(-d_ij / lambda) · (homotopic_boost if i,j mirror) · lognormal noise
```
symmetric, zero diagonal, unit mean row-strength. `load_structural_connectivity`
accepts a real matrix instead.

**Node dynamics.** For region j (`z_j = x_j + i y_j`):
```
dz_j/dt = (a_j + i ω_j) z_j − |z_j|² z_j + G Σ_k SC_jk (z_k − z_j) + β ξ_j
```
`a` (bifurcation parameter, ~0 = critical), `ω` (intrinsic frequency), diffusive
coupling scaled by global `G` with a conduction delay, complex noise `ξ`. The
excitatory signal `x_j = Re(z_j)` is HRF-convolved to BOLD, downsampled to the
TR, and Pearson-correlated → the **FC matrix**.

**Micro → macro (the single scalar channel).** The Project-1 selectivity deficit
`(S_typ − S_atyp)/S_typ` drives a *local* perturbation of every node:
```
detune = detune_scale · deficit        # extra intrinsic-frequency dispersion
noise_gain = noise_scale · deficit      # extra local variability
ω_j = 2π f (1 + N(0,1)·(f_std + detune·a_j))
```
where `a_j ∈ [0,1]` is node atypicality (1 for the ASD brain). Because coupling
falls with distance, the added frequency dispersion desynchronises weakly-coupled
**long-range/inter-hemispheric** pairs more than strongly-coupled local ones →
**long-range functional hypoconnectivity**, quantified per anatomical class
(`pair_categories`, `fc_summary`). Validation: typical FC reproduces SC (FC–SC
r ≈ 0.6).

---

## 11. Regional heterogeneity (`regional.py`, Exp 7)

Exp 6 applies one atypicality to all nodes; Exp 7 makes it **regional**, driven
by BrainSpan.

1. **Per-area timing.** For each BrainSpan neocortical area, fit a logistic to its
   z-scored *Late*-gene archetype vs log-age → a maturation midpoint (pcw).
   Primary sensory ~24 pcw; prefrontal >200 pcw (protracted).
2. **Map to DK nodes.** `BRAINSPAN_AREA_OF_DK` assigns each of the 68 DK nodes a
   BrainSpan area (hence a maturation age); `DK_NETWORK` assigns each to a
   Yeo-7 network (both are documented, editable lookup tables).
3. **Timing → brake → deficit.** `maturation_to_brake` maps (log) maturation to a
   per-region critical-period closure age; `deficit_from_brake` interpolates the
   **spiking-model** deficit(brake) curve (measured by re-running Project 1 with
   `brake_close_pcw` swept: 30 % at 55 pcw → 11 % at 115 pcw). Earlier-maturing =
   earlier brake = larger deficit.
4. **Atypicality.** Per-node `a_i = deficit_i / max deficit` feeds the Hopf model.
   Read out per-network within-network FC (`network_mean_fc`).

Result: a monotone maturation→vulnerability gradient — Visual/Somatomotor lose the
most within-network FC, Default Mode the least — that the uniform model cannot
produce.

---

## 12. Empirical validation against ABIDE (`exp8`)

The Exp-7 prediction is tested against real fMRI, **not** refit to it.

- **Data.** 1102 ABIDE-I subjects (17 sites), Schaefer-100/Yeo-7 ROI timeseries;
  per-subject FC = Pearson correlation; within-network FC and per-parcel strength
  extracted per Yeo network.
- **Model on the same atlas.** The whole-brain model is rebuilt on the real
  Schaefer-100 MNI centroids (`structural_connectivity_from_coords`); each parcel's
  atypicality comes from its Yeo network's BrainSpan maturation timing.
- **Contrast.** ASD vs control via OLS `FC ~ DX + AGE + SEX + C(SITE) + meanFD`
  (site, age, sex and head motion controlled); the `DX` coefficient is the
  adjusted group difference, with its p-value.
- **Test.** Spearman/Pearson of model-predicted vulnerability vs empirical
  hypoconnectivity, at network (n=7) and parcel (n=100) level.

**Outcome.** The main claim is confirmed (widespread hypoconnectivity, 6/7 networks
significant, Somatomotor worst — captured by the model). The fine maturation-timing
gradient is **not** supported (rank correlation null); the model over-predicts
Visual and under-predicts Default. Controlling confounds *weakened* the
correlation, so the null is not a motion artefact. Conclusion: maturation timing is
necessary but not sufficient for network vulnerability.
