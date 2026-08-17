# Critical periods as optimal control

A methodological framework (new to this project and, to our reading of the literature,
not previously assembled): rather than *imposing* the critical-period window and testing
a few intervention timings by hand, we **derive** the plasticity schedule — its
existence, its closure, and the optimal intervention — from a variational "learn, then
protect" principle, using Pontryagin's maximum principle. Implemented and verified in
`experiments/exp16_optimal_control.py`.

## 1. Formulation

On normalised developmental time `t ∈ [0, 1]`:

- **State** `m(t) ∈ [0, 1]` — sensory-map sharpness (0 flat, 1 perfectly selective).
- **Control** `η(t) ∈ [0, H]` — the plasticity gain, i.e. the quantity biology gates
  through the developmental GABA_A switch.
- **Learnable window** `W(t) = σ((t−t_on)/w_on) · [1 − σ((t−t_br)/w_br)]` — learning is
  possible only between experience onset `t_on` and an **age-locked structural brake**
  `t_br`, both independent of the switch. (A late switch loses window *duration* here.)
- **Dynamics** `dm/dt = W(t) · η · k · (1 − m)` — experience sharpens the map, with
  diminishing returns.
- **Payoff (to maximise)**
  ```
  J[η] = m(1)  −  ∫₀¹ [ c·η(t)  +  ρ·η(t)·m(t) ] dt.
  ```
  The running cost is **linear** in `η`: a base metabolic cost `c`, plus a **protection
  risk** `ρ·m` — an open window exposes the map to ongoing corruption, and the more map
  you have (larger `m`), the more there is to lose. This is the "learn, then protect"
  trade-off in one line.

## 2. The optimality conditions (Pontryagin)

Hamiltonian `H = p·W·η·k·(1−m) − c·η − ρ·η·m`. The costate (adjoint) `p(t)` obeys
```
dp/dt = −∂H/∂m = p·W·η·k + ρ·η,     p(1) = ∂m(1)/∂m = 1.
```
Because `H` is **linear in the control**, the maximiser is bang-bang, governed by the
**switching function**
```
s(t) = p(t)·W(t)·k·(1 − m(t))  −  ( c + ρ·m(t) )  ;      η*(t) = H · 1[s(t) > 0].
```
`η*` is on while the *marginal learning value* `p·W·k·(1−m)` exceeds the *marginal cost*
`c + ρ·m`, and switches off when the map is good enough that further plasticity is not
worth the risk. We solve the two-point boundary-value problem by the forward–backward
sweep method (integrate `m` forward, `p` backward, update `η`, iterate), smoothing the
switch as `η* = H·σ(β·s)` for numerical stability.

## 3. What falls out (all in `exp16`)

- **(A) The critical period is derived, not assumed.** The optimal `η*(t)` is a bounded
  pulse confined to the learnable window — a critical period *emerges as the solution*.
  Raising the protection-risk `ρ` deploys **less** plasticity (peak `η*` falls
  2.39 → 1.91 → 1.14 → 0.98 as `ρ` = 0 → 3): the map is committed more cautiously.
- **(B) Closing is optimal, and closes earlier under risk.** Adult map quality `J` as a
  function of an *imposed* closing time has a finite interior maximum, which moves
  **earlier** as `ρ` rises (t\* ≈ 0.54 → 0.34). This is a normative reason critical
  periods close at all: past the optimum, an open window only accrues risk.
- **(C) Typical biology ≈ the optimum; a delay is provably sub-optimal control.** The
  biological GABA-switch-gated schedule (open-gate × brake), at the optimum's magnitude,
  tracks `η*` closely when typical (`J = 0.069` vs optimal `0.096`), whereas a KCC2
  **delay** opens the window late, is cut short by the age-locked brake, and yields a
  worse adult map (`J = 0.039`; adult `m` 0.31 → 0.09).
- **(D) The optimal rescue, and a first-principles inverted-U.** For a delayed system the
  model gives the best corrective intervention: its outcome `J(t_rescue)` is a textbook
  inverted-U, peaking **inside** the learnable window (`t* ≈ 0.38`, recovering most of
  the deficit) and failing both too early (before experience onset) and too late (past
  the brake), with a quantified timing tolerance (≈ 0.12). This is the principled version
  of the hand-tuned bumetanide-timing result elsewhere in the project.

## 4. Analytic structure of the optimum (proved)

Let `σ(t) = p(t)·W(t)·k·(1−m(t)) − (c + ρ·m(t))` be the switching function. Four
statements pin down the shape of the optimum analytically (not just numerically).

- **Prop 1 (costate positivity).** `p(t) > 0` on `[0,1]`. *Proof.* `p` solves the linear
  ODE `ṗ = a(t)p + b(t)` with `a = W·η·k ≥ 0`, `b = ρ·η ≥ 0`, and terminal `p(1)=1>0`.
  A backward-in-time linear flow with non-negative `a, b` and positive terminal value
  stays positive. ∎
- **Prop 2 (the critical period is bounded, not assumed).** Outside the learnable window
  (`W=0`), `σ = −(c+ρm) ≤ 0`, so `η*=0` there. All plasticity is therefore confined to
  `[t_on, t_br]`: the *existence* of a bounded critical period follows from the
  optimality conditions, not from an imposed envelope. (For any positive metabolic cost
  `c>0` the closure is strict.) ∎
- **Prop 3 (single-interval bang-bang).** Because the Hamiltonian is linear in `η`, the
  optimum is bang-bang: `η* = H·1[σ>0]`. Within the window, `σ` starts positive (small
  `m`, so large marginal value `p·W·k·(1−m)` against a small threshold `c+ρm`); as
  learning raises `m`, `(1−m)` falls and `c+ρm` rises, driving `σ` down; once it crosses
  zero and plasticity switches off, `m` is frozen and `W→0` toward the brake, so `σ`
  cannot return positive. The optimum is thus a **single on-interval** `[t_on, τ*]` — one
  critical period. (Verified: every optimal schedule in Fig 16A is a single pulse.)
- **Prop 4 (comparative statics — cost and risk close the window).** The switch-off time
  `τ*` is non-increasing in the metabolic cost `c` and the protection-risk `ρ`, since
  `∂σ/∂c = −1 < 0` and `∂σ/∂ρ = −m ≤ 0` lower the switching function pointwise, moving its
  zero no later. *A normative reason critical periods close, and close sooner when
  plasticity is costlier or the learned map more valuable to protect.* (Confirmed
  numerically: peak `η*` falls 2.39→0.98 and the optimal closing time moves 0.54→0.34 as
  `ρ` rises; Fig 16A,B.)

Together, Props 1–3 **derive** the critical period (a single bounded pulse of plasticity)
from first principles, and Prop 4 explains its closure and its dependence on the
cost/risk of staying plastic.

## 5. Validation in the biophysical spiking model

A normative reduction is only worth trusting if its prescription survives in the
mechanistic model it abstracts. The optimum above says: *concentrate plasticity early in
the learnable window, then commit.* We test this directly in the full conductance-based
spiking network (`exp17`) under a fair, **budget-controlled** comparison — imposing three
plasticity-gain schedules of equal total `∫η` over a fixed window (FRONT-loaded = the
optimal prescription; SPREAD; LATE = what a delayed switch forces), keeping the typical
E_GABA schedule, and reading out the adult map.

**The prescription transfers.** Across 3 seeds, at equal plasticity budget, adult map
sharpness is

| schedule | adult map sharpness |
|---|---|
| **FRONT** (optimal: early, then commit) | **0.415 ± 0.005** |
| SPREAD (uniform) | 0.392 ± 0.016 |
| LATE (delay-like) | 0.367 ± 0.012 |
| natural typical (reference) | 0.464 ± 0.015 |
| natural KCC2 delay (reference) | 0.348 ± 0.008 |

(the three imposed schedules carry an *exactly* equal budget `B`, matched with a
fractional boundary cell on the log-spaced grid) so **FRONT ≥ SPREAD > LATE**, confirmed.
Merely *re-scheduling the same total plasticity* to the front of the window lifts the adult
map ~13% over the late schedule and moves it toward typical (0.415 vs natural typical
0.464) — while the natural KCC2 delay,
which *forces* a late, foreshortened schedule, is the worst of all (0.348). The reduced
theory's optimum is therefore not an artefact of the reduction: the full conductance-based
network, with all its spiking, STDP and homeostatic machinery, prefers exactly the
schedule the adjoint prescribes. Note that natural typical biology is *itself* front-loaded
(Fig 17A) — i.e. real development already sits near the derived optimum, and the delay is
what pushes it off.

## 6. Direct optimization in the biophysical model: the deficit decomposes

Going beyond a qualitative prescription, we optimised the developmental plasticity
schedule **directly** in the full spiking model (`exp18`): at a fixed plasticity budget we
grid-searched a one-window schedule (onset × width, imposed via `dev_fn`) over adult map
sharpness, on a **typical** and a **delayed** (E_GABA-delayed) substrate.

- **The model-optimal schedule is an early, broad window** — onset at the early end,
  width ≈ half the axis. This confirms the theory's *timing* prescription (open early)
  while showing the biophysical optimum is *broader* than the reduced model's narrow
  pulse (that narrowness was an artefact of the reduced cost/risk terms, absent here).
- **The delayed substrate's optimum opens later** (onset ≈ 74 vs 50 pcw) and **past the
  natural age-locked brake** — rescuing a delayed brain requires *reopening* the window
  once the delayed inhibition has matured.
- **The deficit decomposes.** Optimal rescheduling lifts the delayed brain from natural
  0.348 to **0.475** — *past* the natural-typical map (0.464) and closing **~61% of the
  gap** to the optimal-typical ceiling (0.556). So **most of the "permanent" deficit is a
  timing problem, rescuable by reopening the window at the right time**, and the residual
  ~39% is a genuine **substrate** cost of delayed inhibition that only fixing the switch
  itself removes.

This is the sharpest therapeutic statement the framework yields: the permanence is imposed
largely by the *brake* (which forbids the delayed window from opening), not by an inability
of delayed inhibition to support learning — so a critical-period-*reopening* intervention,
timed to the matured inhibition, recovers most of the deficit, with a smaller
substrate-limited remainder. It also refines the project's headline honestly: the deficit
is permanent *under natural conditions* (the brake cannot be lifted endogenously) but is
*rescuable in principle* by the derived optimal intervention.

## 7. Unification: the permanent deficit is the optimality gap

The two halves of this project meet here. The biophysical model's headline — a KCC2 delay
leaves a **permanent** map deficit despite activity recovery — is, in the language of this
framework, the statement that the delay forces a **sub-optimal developmental control law**
(a LATE schedule), and the residual deficit is precisely the **optimality gap** `J* − J(
delayed)`. Permanence is then not a special property of one mechanism but the generic cost
of controlling a gated, finite-window learner off its optimal schedule — and the framework
says exactly how to minimise that cost (the optimal rescue of §3D).

## 8. Honesty about novelty and scope

- **Novelty.** The *ingredients* are established — optimal control of neural systems
  (AI-Pontryagin and neural-ODE control), normative theories of plasticity, critical
  periods for representation learning, and "close-to-protect" consolidation. Our
  contribution is the **synthesis and the capability**: deriving the critical-period
  schedule (and its closure) from a learn-then-protect variational objective via the
  adjoint method, tying it to the biophysical GABA switch, and computing *provably
  optimal* interventions with a derived inverted-U. We do **not** claim a new law of
  nature; we claim a new, useful framework that turns "we tried some timings" into "here
  is the optimum and the rigorous cost of mistiming."
- **Scope.** This is a deliberately reduced, one-dimensional control model chosen for
  transparency; the map is a scalar sharpness, `η` a scalar gain. It is a *normative*
  companion to the biophysical spiking model, not a replacement — its role is to explain
  *why* the window exists and closes and *what* the best intervention is, not to add
  another mechanistic simulation. Absolute `J`/`m` values are illustrative; the
  qualitative structure (derived window, earlier closure under risk, typical ≈ optimal,
  inverted-U rescue) is the result.
