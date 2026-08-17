# Analytic reduction: the permanence paradox as a two-timescale fixed point

This gives the headline result (Exp 3 — *E/I activity recovers, structure does not*)
theorem-grade backing. It is a property of any system with **gated** structural
plasticity and **lifelong** homeostatic control acting on **orthogonal** (direction
vs magnitude) subspaces.

## 1. Variables and dynamics

Per excitatory cell `i`: a feedforward weight vector `w_i` (structure), a gain `g_i`
and threshold `θ_i` (the homeostatic actuators). Stimulus `s` drives
`d_i(s) = w_i · x(s)`; the rate is `r_i(s) = f(g_i d_i(s) − θ_i)` for a monotone
`f`, with mean rate `r̄_i = ⟨r_i(s)⟩_s`.

Define **selectivity** on the drive,
```
S_i = |Σ_s d_i(s) e^{iψ_s}| / Σ_s |d_i(s)|,
```
which depends **only on the weight direction** `ŵ_i = w_i/|w_i|`.

- **Structural plasticity (gated):**  `dw_i/dt = η(t) · H_i(regime)`.
  `η(t)` is the critical-period gain (Exp 1's `open_gate × brake`); it → 0 as the
  window closes. `H_i` is the Hebbian/STDP drive, whose *quality* depends on the
  developmental biophysical regime (mature vs depolarising GABA).
- **Homeostasis (lifelong):**  `dθ_i/dt = α (r̄_i − ρ)`  (and/or multiplicative
  synaptic scaling `g_i`). No `η` gate — active for all `t`.

## 2. Homeostatic-invariance lemma

`S_i` is a function of `ŵ_i` alone, and the homeostatic actuators change only the
*magnitude* and *offset*:
```
scaling  w_i → c w_i  ⇒  ŵ_i unchanged  ⇒  S_i unchanged  (exactly)
threshold/gain (g_i, θ_i)  ⇒  do not touch w_i at all  ⇒  ŵ_i, S_i unchanged.
```
**Homeostasis cannot alter selectivity, even in principle** — its actuators live in
the 2-dimensional (gain, threshold) *magnitude* subspace, orthogonal to the
`(N_in−1)`-dimensional *direction* subspace where tuning lives. (With a hard
rectifier `f=[·]_+`, threshold changes add a bounded *incidental* distortion to the
readout, but supply **no restoring force** toward the sharp pattern — verified in
`exp12`.)

## 3. Two-timescale fixed point (t → ∞)

1. **Structure freezes.** `η(t) → 0` ⇒ `dw_i/dt → 0` ⇒ `w_i(∞) = w_i(t_close)`.
   Because `η(t)=0` outside the window, `ŵ_i(∞)` — and hence `S_i(∞)` — is set
   entirely by what happened *during* the window and is **permanent**. A switch
   delay `d` mistimes the window against the age-locked brake, lowering the frozen
   value: `∂S*(d)/∂d < 0`.
2. **Rate recovers, for every d.** `θ_i` is a lifelong integral controller of a
   monotone plant (`∂r̄_i/∂θ_i < 0`), so it has a unique, stable fixed point
   `r̄_i = ρ` for **any** `w_i` (provided `ρ` is attainable). Hence
   `r̄_i(∞) = ρ` and the E/I activity ratio renormalises — **independent of the
   delay:** `∂r̄*(d)/∂d = 0`.
3. **No repair.** By the lemma, the controller that fixes rate cannot move `S`.

```
┌──────────────────────────────────────────────────────────────────┐
│  ∂ r̄*(d)/∂d = 0     (activity fully recovers, any delay)          │
│  ∂ S*(d)/∂d  < 0     (structure frozen at the window's outcome)     │
└──────────────────────────────────────────────────────────────────┘
```

The dissociation is not a tuned coincidence: it is forced by (i) a **finite-window**
(gated) structural learner, (ii) a **lifelong** homeostat with a scalar rate
objective, and (iii) their actuators occupying **orthogonal subspaces** (weight
direction vs magnitude/offset). Static-E/I models — which have no separate structural
variable and no gate — cannot express it.

## 4. Numerical confirmation (`exp12`)

- The invariance lemma: sweeping the homeostatic actuators moves mean rate over a
  wide range while drive-selectivity `S` stays exactly flat (Fig A).
- The two-timescale ODE: across a delay sweep, adult rate returns to `ρ` for every
  `d` while adult selectivity declines monotonically; trajectories collapse onto the
  `r̄ = ρ` slow manifold at *different, frozen* `S` (Figs B–D).
- Qualitative match to the full spiking model (Exp 3): the reduced model reproduces
  the dissociation, and at a comparable (schematic-unit) delay gives
  `S*_delayed / S*_typical ≈ 0.72`, echoing the network's measured **map recovery
  ≈ 74 %** with **rate recovery ≈ 100 %**. The reduction is qualitative — its delay
  units are not identical to the spiking model's weeks — but the fixed-point structure
  it proves is exactly what the network exhibits.

## 5. The general principle: orthogonality is necessary and sufficient (`exp13`)

The dissociation is not a property of any one model. It is the generic behaviour of
**any** system with (i) a finite-window (gated) structural learner and (ii) a
lifelong scalar homeostat, **provided** the homeostat's actuator subspace is
orthogonal to the structural *direction* subspace. Two claims make this a principle
rather than an observation, both verified numerically in `exp13`:

- **Sufficiency / robustness.** Across every combination of a plasticity rule
  (additive, weight-dependent, thresholded-BCM-like) and a homeostatic actuator
  (subtractive threshold, multiplicative gain, both) — nine model classes — the
  adult rate returns to target for every delay (`r*(d)/r*(typ) = 1.000` throughout)
  while adult selectivity is frozen at the window's delay-dependent outcome
  (`S*(d)/S*(typ) ∈ [0.24, 0.72] < 1`). The specific functional forms do not matter;
  the orthogonal *architecture* does.

- **Necessity (the negative control).** Selectivity lives in the direction `ŵ`. A
  homeostatic actuator can move it **only** if the actuator has a component in that
  direction subspace. Real homeostats do not: multiplicative synaptic scaling adds
  along `w` (`w → w + a ŵ = (|w|+a) ŵ`, so `ŵ` — and `S` — is *exactly* preserved),
  and intrinsic threshold does not touch `w` at all. Sweeping the actuator from purely
  magnitude/offset (the biological case) to purely direction-changing, `exp13` finds
  `|ΔS| = 0` **exactly** at the biological end and `|ΔS| > 0` only off it, while the
  rate is controllable throughout. So *activity homeostasis is not structural repair*
  precisely because the homeostat is denied the one actuator — a direction-subspace
  actuator — that could effect repair.

**Statement.** *In a system with gated structural plasticity and a lifelong scalar
rate homeostat, the adult state dissociates recovered activity from a frozen,
delay-dependent structural deficit if and only if the homeostatic actuator subspace
is orthogonal to the structural direction subspace. Biological homeostatic
mechanisms (synaptic scaling; intrinsic excitability) satisfy this orthogonality by
construction.* The developmental E/I-switch delay of the accompanying model is the
flagship instance; the principle itself is architecture-level and model-agnostic.
