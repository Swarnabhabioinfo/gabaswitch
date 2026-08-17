# Analytic reduction: why a local E/I detuning becomes long-range hypoconnectivity

This turns the Exp-6 whole-brain result from a simulation observation into a
provable structural property. We reduce the Hopf network to two coupled nodes,
solve for their functional connectivity (FC) in closed form, and show that the
distance-dependence of coupling in a real connectome makes long-range
hypoconnectivity an *analytic consequence* of a uniform local detuning.

## 1. Model

Each region is a Stuart–Landau (Hopf) unit `z_j = x_j + i y_j` with diffusive
coupling:
```
dz_j/dt = (a + iω_j) z_j − |z_j|² z_j + Σ_l k_jl (z_l − z_j) + η_j(t),   k_jl = G·SC_jl
```
`a` is the bifurcation parameter (a<0: damped, noise-driven — the resting regime
used here), `ω_j` the intrinsic frequency, `η_j` complex white noise with
`⟨η_j(t) η_l*(t')⟩ = 2β² δ_jl δ(t−t')`. The measured (BOLD) signal is `x_j = Re z_j`;
FC is `corr(x_j, x_l)`. The E/I disruption enters as **frequency detuning** — it
widens the spread of the `ω_j` (the E/I ratio sets a region's oscillation
frequency), i.e. it increases the typical pairwise mismatch `Δω = ω_j − ω_l`.

## 2. Phase-reduction intuition (super-critical limit)

Writing `z_j = ρ_j e^{iφ_j}` and, for a>0, assuming near-equal amplitudes `ρ_j≈ρ`,
the phases obey `dφ_j/dt = ω_j + k (ρ_l/ρ_j) sin(φ_l − φ_j)`. For two nodes the
phase difference `ψ = φ_1 − φ_2` follows the **Adler equation**
```
dψ/dt = Δω − 2k sin ψ.
```
Phase-locking exists iff `|Δω| ≤ 2k`; at the stable lock `sin ψ* = Δω/2k`, and the
signal correlation is `corr(cos φ_1, cos φ_2) = cos ψ* = √(1 − (Δω/2k)²)`. So even
this textbook picture already gives the qualitative law: **synchrony falls with
Δω/k and collapses once detuning exceeds the coupling `2k`.**

## 3. Exact result in the resting (sub-critical, noise-driven) regime

The network is actually run at a<0, so we do not need the phase approximation —
we solve it exactly. Linearising about `z=0` (fluctuations are O(β), small), the
two-node system is the complex Ornstein–Uhlenbeck process `dz/dt = A z + η` with
```
A = [[a−k+iω_1,   k     ],
     [k,          a−k+iω_2]].
```
The stationary Hermitian covariance `C = ⟨z z†⟩` solves the Lyapunov equation
`A C + C A† + 2β² I = 0`. Writing `C_11 = C_22 ≡ P` (forced by the two diagonal
equations) and solving the off-diagonal equation
`[2(a−k) + iΔω] C_12 + 2kP = 0` gives, with the **effective damping** `γ ≡ k − a > 0`,
```
C_12 = 2kP / (2γ − iΔω),     Re C_12 = 4kγP / (4γ² + Δω²).
```
Since `⟨x_j²⟩ = P/2` and `⟨x_1 x_2⟩ = ½ Re C_12`, the functional connectivity is
```
┌─────────────────────────────────────────────┐
│  FC(Δω, k) = 4 k γ / (4 γ² + Δω²),   γ = k−a  │
└─────────────────────────────────────────────┘
```
a **Lorentzian in the detuning Δω, of half-width 2γ**, with peak `FC(0)=k/γ=k/(k−a)`.
(This is the leading-order, small-noise result; the dropped cubic term renormalises
`a → a − ⟨ρ²⟩`, which slightly lowers the peak — see `exp11`, where simulations of
the *full* nonlinear model confirm the functional form and every qualitative claim.)

## 4. The two structural facts

`FC(Δω,k)` is (i) **monotonically decreasing in the detuning Δω** and (ii)
**monotonically increasing in the coupling k**. Equivalently, the coupling sets the
Lorentzian width `2γ`:

- **Weakly-coupled pair** (small `k`, long-range): `γ ≈ −a = |a|` is small ⇒ a
  **narrow** Lorentzian ⇒ even a modest detuning `Δω` pushes it far into the tail.
- **Strongly-coupled pair** (large `k`, local): `γ ≈ k` is large ⇒ a **broad**
  Lorentzian ⇒ the same detuning barely moves it.

Concretely (a=−0.02): raising Δω from ≈0 to 0.3 takes a k=0.02 pair from FC 0.50→0.03
(a 94% loss) but a k=0.30 pair only 0.94→0.77 (18%). **A uniform detuning therefore
desynchronises weakly-coupled pairs preferentially.**

## 5. Corollary — distance-dependent hypoconnectivity is forced

In any brain connectome the coupling `k_jl = G·SC_jl` **decays with inter-areal
distance** (the exponential distance rule for surrogates; and empirically for real
tractography). Long-range pairs therefore sit at small `k` — the fragile,
narrow-Lorentzian regime — while local/homotopic pairs sit at large `k`. Hence a
single, **spatially uniform** increase in local detuning (the ASD manipulation)
produces a **distance-dependent, long-range-dominant FC reduction**:
```
ΔFC_jl  ↑  as  SC_jl ↓   (as distance ↑).
```
This is exactly the Exp-6 whole-brain result, now derived rather than observed. The
BOLD/HRF filter is a monotone low-pass and preserves the ordering. `exp11` verifies
the closed form against nonlinear 2-node simulations (§3) and shows the 100-node
**real-HCP-connectome** FC drops organise by `SC` (coupling) and distance exactly as
the two-node law predicts.

**Takeaway for the paper:** long-range hypoconnectivity from a local E/I delay is not
a tuned or emergent surprise — it is the generic response of distance-decaying,
diffusively-coupled oscillators to frequency detuning, with a one-line closed form.
