# Developmental archaeology: dating a developmental insult from adult data

**A new methodology (and a candidate conceptual discovery) built on the project's own
permanence result.** `experiments/exp19_developmental_archaeology.py`.

## The unresolved problem
It is genuinely open in developmental/clinical neuroscience whether — and how precisely —
the **timing** of an early insult (here: *when* the KCC2/GABA switch effectively occurred,
the delay `d`) can be reconstructed from an **adult** brain alone, and *which* adult
biomarkers can serve as a developmental clock. Adult activity measures (firing rate, E/I
ratio) are the ones that homeostasis restores — so are they useful for dating, or useless?

## The idea: permanence ⇔ datability (a duality)
The project's headline result — *recovered activity is not a recovered circuit* — is, read
as statistics, an **identifiability** statement. Cast the adult observables `O` as noisy
measurements of a hidden cause `d`; the Fisher information `I(d) = Σᵢ (∂Oᵢ*/∂d)² / σᵢ²`
governs how well `d` can be estimated (Cramér–Rao: `σ_d ≥ 1/√I`). Then:

- The lifelong rate homeostat is an **integral controller**: its fixed point forces the
  adult rate `r*(d)` to the target **for every `d`**, so `∂r*/∂d = 0` → activity carries
  **zero** Fisher information about the insult timing. Activity is a **blind clock**.
- The gated critical-period map **freezes** at the window's outcome, so `∂S*/∂d < 0` and it
  carries the information. **The same permanence that makes the deficit lifelong makes it an
  accurate developmental clock.**

## What is genuinely new here
1. **The blind-clock lemma** — activity is information-free about *when* the insult
   happened (exact, a one-line corollary of integral control). Verified numerically in the
   reduced model: `max|∂r*/∂d| / max|∂S*/∂d| = 1.6×10⁻⁵`.
2. **The permanence⇔datability duality** — reframes a limitation-adjacent result as a
   positive capability (a forensic developmental clock).
3. **A validated "developmental archaeology" estimator** — dates a hidden insult from
   held-out adult data, with a Cramér–Rao resolution bound in *weeks*.
4. **An etiology-separability test** — the whitened Fisher-information angle between the
   delay axis `d` and a pruning-deficit axis `p` decides whether two etiologies are
   distinguishable from adult observables or form an unidentifiable equivalence class.

## Results (spiking model; all pre-registered criteria PASS)
Bank: `d ∈ {0,10,20,30,45,60}` wk × `p ∈ {1.0,0.7,0.5,0.35}` × 8 seeds = 192 developmental
runs; held-out validation on 20 fresh seeds at off-grid delays. Adult observables:
`mean_selectivity, map_smoothness, ei_ratio, rateE` (responsive_fraction dropped: degenerate).

| Deliverable | Pre-registered test | Result |
|---|---|---|
| Blind-clock lemma | ratio `<1e-4` | **1.6×10⁻⁵** ✅ |
| Blind clock (spiking) | `|ρ(rate,d)|,|ρ(ei,d)|<0.3`, `ρ(sel,d)<-0.7` | sel **−0.834**, rate −0.093, E/I −0.158 ✅ |
| Etiology separability | angle CI excludes 20° | angle **76°**, 95% CI **[43°, 89°]** → *jointly datable* ✅ |
| Dating resolution | `σ_d < 8` wk somewhere | best **σ_d ≈ 7.8 wk** (single adult, at d=30) ✅ |
| Held-out estimator | `|bias|<σ_d`, `std<1.5 σ_d` | d=15→13.4±14.5; 37→44.3±14.0; 52→53.7±9.5 — all within band ✅ |

The two etiologies separate because they fingerprint **different** observable channels:
the delay `d` writes into the frozen **feedforward map selectivity**, while the pruning
deficit `p` writes into **recurrent/activity** measures — so adult data can, in this model,
tell "wrong timing" apart from "wrong pruning."

## Honest limitations (calibrated)
- **In-silico proof-of-concept, not empirical dating.** This dates a *simulated* insult in a
  *simulated* brain. Transfer to real data is untested, and the project's empirical arm is
  weak (ABIDE-II inconclusive). The contribution is a **method + identifiability theory**,
  not a measurement of a real brain's developmental history.
- **σ_d magnitude is assumption-dependent.** It scales with the assumed per-adult measurement
  noise (here the seed-to-seed variance) and with `1/√(replicate count)`; the *shape* and the
  blind-vs-informative *ranking* are the robust claims, the absolute weeks are not.
- **Separability CI is wide** ([43°, 89°]); the verdict "jointly datable" is resolved (excludes
  20°) but not tight, and `p`'s fingerprint being sizeable was not obvious a priori.
- **Prior art to engage:** Fisher-information views of critical-period plasticity
  (Achille & Soatto 2019, on network *weights*); developmental brain-age regression (which has
  no identifiability theory). The novel object here is the *blindness partition* of adult
  observables + a *week-calibrated* dating bound + the permanence⇔datability duality.

## Real-data test on human fMRI (ABIDE-I, `exp20`) — the partition **transfers**
The spiking-model estimator cannot be applied to BOLD (no "map selectivity" in fMRI), but the
model's structure-vs-activity split is exactly a **pattern-vs-level** split, which *is*
testable against a known developmental variable — **chronological age** — in 567 typically-
developing controls (ABIDE-I, Schaefer-100, ages 6.5–64), with site + sex + head-motion
residualised out and 5-fold cross-validation:

- **FC *level*** (mean connectivity — the homeostatically-regulated "activity" channel):
  CV **R² = −0.007** → developmentally **blind** (σ_age = chance).
- **Scale-invariant FC *pattern*** (each subject's FC minus its own mean — the "structure"
  channel, analogue of map selectivity): CV **R² = +0.16**, σ_age **5.22 → 4.78 yr** → carries
  development. This is **9.3 SD above a shuffled-age permutation null** (40 permutations, all
  R² ≤ −0.025) — a genuinely significant effect, not cross-validation overfitting.
- **Full FC ≈ pattern** (R² 0.161): given the pattern, the level adds *zero* developmental
  information.

So the model's central prediction — *development lives in the scale-invariant connectivity
pattern, and the overall level is a blind clock* — **holds in real human resting-state fMRI**.
Two honest caveats: (i) the effect is **modest** (R² = 0.16; ABIDE's developmental FC signal is
weak and heterogeneous), though the partition is clean and cross-validated; (ii) *coarse* scalar
summaries (global segregation, modularity, mean FC) individually do **not** date age here
(|r| ≲ 0.1) — the developmental signal is in the *fine-grained multivariate* pattern, not any one
summary. An ASD brain-age gap was **not** detectable (pattern clock −0.28 yr, level clock +0.09
yr; both ≈ 0) — reported as a null. Brain-maturation-of-connectivity is itself established
(Fair 2009; Dosenbach 2010; Chan 2014); the new content is the **blindness partition**
(level blind / pattern informative) and its mechanistic tie to homeostatic control.

## Reproduce
```bash
python experiments/exp19_developmental_archaeology.py   # in-silico; ~15 min first run, cached
python experiments/exp20_developmental_clock_real.py    # real fMRI (ABIDE-I); ~3 min
```
Figures: `figures/exp19_developmental_archaeology.png`, `figures/exp20_developmental_clock_real.png`.
