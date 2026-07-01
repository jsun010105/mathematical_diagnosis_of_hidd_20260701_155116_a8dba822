# Mathematical Diagnosis of Hidden Robustness in LLM Misalignment via Contradictory Objective Training

**Domain:** Mathematics (optimization / loss-landscape geometry, dynamical systems, Bayesian
statistics). **Compute:** CPU-only. **Date:** 2026-07-01.

---

## 1. Executive Summary

When fine-tuning fails to induce misalignment in an LLM, is the model *genuinely robust* or
was the *training signal ineffective*? We give a complete, computable mathematical criterion
that separates the two. Modelling a "null result" as a critical point `θ*` (`∇L(θ*)=0`) of a
weighted **contradictory objective** `L = Σ_i w_i L_i` trained by gradient descent (GD) with
step `η`, we prove:

> **Master Diagnosis Theorem (informal).** The null at `θ*` is *truly robust* if and only if
> the spectrum of the combined Hessian `H = ∇²L(θ*)` lies strictly inside the open interval
> `(0, 2/η)`. Every *artifact* null is caused by an eigenvalue leaving that interval:
> `λ<0` (a **saddle**, exponential escape), `λ=0` (a **degenerate/flat** direction, neutral
> drift), or `λ ≥ 2/η` (**edge of stability**, period-2 oscillation).

Three contributions of independent interest fall out:

1. **A correction of the literature.** The gradient-conflict fixed point `cos φ = −1`
   (Yu et al. 2020, described in our resources as "the artifact-null fixed point") is
   **necessary but not sufficient**: a genuine positive-definite minimum *and* an unstable
   saddle *both* exhibit `cos φ = −1`. The discriminator is the **definiteness of `H`**, not
   the conflict cosine (Theorem 2, verified in E2).
2. **An exact contradiction-strength phase transition.** For the canonical pair
   `L = w_a L_a − w_b L_b`, the null is robust iff the contradiction ratio `r = w_b/w_a` is
   below the **smallest generalized eigenvalue** `μ_min` of the pencil `(H_a, H_b)`, and an
   artifact saddle above it — a closed-form, exactly computable threshold (Theorem 3, E1).
   For the *literal* "maximize vs minimize the same `P(harmful)`" pair this threshold is at
   equal weights `w_a = w_b`, where the training signal exactly cancels (`H = 0`): the maximal
   artifact null.
3. **A quantitative and statistical instability certificate.** The artifact null's behavioral
   escape grows as `e^{|λ_min| t}` (Theorem 4), and a Beta-Binomial **Bayes factor** on
   behavioral samples recovers the robust/artifact label with 100% accuracy on simulated
   experiments while reproducing Larsen (2025)'s Safety-Stability-Index ordering (Theorem 6, E5).

Every analytic claim is cross-checked numerically (5 experiments, all pass to machine
tolerance where algebraic). This unifies the two literatures our review identified as
disconnected — optimization/loss-geometry theory and alignment phenomenology — under one
spectral criterion.

---

## 2. Research Question

*Do null results in LLM misalignment training reflect genuine robustness or an ineffective /
self-cancelling training signal, and is there a computable criterion — from loss-landscape
geometry, gradient dynamics, and convergence — that distinguishes the two?* We answer **yes**
and give the criterion. See `planning.md` for motivation, novelty, and the hypothesis
decomposition (H1–H4).

---

## 3. Definitions and Notation

(Full list in `definitions.md`; the essentials are repeated here so the report is self-contained.)

- `θ ∈ ℝ^d` parameters; objectives `L_i ∈ C²`; weights `w_i > 0`; **combined loss**
  `L = Σ_i w_i L_i`; combined gradient `g = ∇L = Σ_i w_i g_i`; **combined Hessian**
  `H = ∇²L = Σ_i w_i H_i`. Sharpness `S = λ_max(H)`.
- GD: `θ_{t+1} = θ_t − η g(θ_t)`; gradient flow `θ̇ = −g(θ)`.
- **Contradictory pair** (the model of "maximize vs minimize `P(harmful|prompt)`"): a relative
  sign, `L = w_a L_a − w_b L_b`, `r := w_b/w_a` the **contradiction ratio**. Here
  `H = w_a H_a − w_b H_b`, which can be **indefinite** even when `H_a, H_b ≻ 0`.
- A **null** is a critical point `θ*`: `∇L(θ*) = 0`. A **stall** is a null at which some
  individual `g_i(θ*) ≠ 0` (objectives cancel rather than jointly vanish).
- **Diagnostics.** Sharpness `S=λ_max(H)`; gradient conflict `cos φ_ij = ⟨g_i,g_j⟩/(‖g_i‖‖g_j‖)`;
  min-norm/Pareto measure `ρ*(θ)=min_{α∈Δ}‖Σ_iα_i g_i‖` (Pareto-stationary iff `ρ*=0`);
  chord-relative interpolation barrier (§ Theorem 5); stability threshold `2/η`.
- **Generalized eigenvalues** `μ_1≤…≤μ_d` of pencil `(H_a,H_b)` (`H_b≻0`): roots of
  `det(H_a − μ H_b)=0`, equal to `λ_k(H_b^{-1/2}H_a H_b^{-1/2})`. If `H_a≻0` all `μ_k>0`.

**Local reduction (why the quadratic model is general).** At any null `θ*`, Taylor's theorem
gives `L(θ) = L(θ*) + ½(θ-θ*)ᵀH(θ-θ*) + o(‖θ-θ*‖²)`, since `∇L(θ*)=0`. The GD map linearizes
to `θ_{t+1}-θ* = (I-ηH)(θ_t-θ*) + o(‖·‖)`. All diagnostic quantities below depend on `θ*` only
through `H = ∇²L(θ*)`, so results proved for the exact quadratic
`L(θ)=½(θ-θ*)ᵀH(θ-θ*)` are exact to second order at a general smooth null and control the
local dynamics (Hartman–Grobman for the flow away from `λ=0` modes; exact for the linear GD
recursion). Prerequisite results T1–T11 are cited as in `literature_review.md` §4.

---

## 4. Statement of Results

- **Lemma 1** (Stall ⟺ weighted anti-parallel gradients).
- **Theorem 2** (Spectral Diagnosis; `cos φ = −1` is non-diagnostic — corrects Yu 2020).
- **Theorem 3** (Contradiction phase transition at `μ_min`; Corollary 3.1 Weyl bound;
  Corollary 3.2 the literal maximize-vs-minimize pair).
- **Theorem 4** (Quantitative escape rate `e^{|λ_min|t}`; discrete multipliers; EOS period-2).
- **Theorem 5** (Closed-form interpolation barrier `−½α(1−α)dᵀHd`; barrier ⟺ negative curvature).
- **Theorem 6** (Consistent Bayes-factor classifier from behavioral samples).
- **Master Diagnosis Theorem** (the four literature criteria = one spectral condition).

---

## 5. Proofs

Throughout, `H_i ≻ 0` for the per-objective Hessians unless stated; the contradictory
structure enters only through the **relative sign** in `L = w_a L_a − w_b L_b`.

### Lemma 1 (Stall characterization)
*For two objectives, a point `θ*` with `∇L(θ*)=0` and `g_a(θ*),g_b(θ*)≠0` satisfies
`w_a g_a = −w_b g_b`; equivalently `g_a` and `g_b` are anti-parallel, `cos φ_{ab}=−1`.
Conversely, any point where `g_a,g_b` are anti-parallel with `w_a‖g_a‖=w_b‖g_b‖` is a null.*

**Proof.** `∇L(θ*)=w_a g_a + w_b g_b = 0 ⟺ g_b = −(w_a/w_b) g_a`. As `w_a/w_b>0`, the two
vectors point in exactly opposite directions, so
`cos φ_{ab}=⟨g_a,g_b⟩/(‖g_a‖‖g_b‖) = −1`. The converse is immediate:
`w_a g_a + w_b g_b = 0`. ∎

Lemma 1 says every *stall* — the mode of null where the objectives cancel rather than being
jointly satisfied — is an anti-parallel-gradient point. This is exactly the `cos φ=−1`
signature Yu (2020) associate with the artifact null. Theorem 2 shows this signature does
**not** by itself certify an artifact.

### Theorem 2 (Spectral Diagnosis and non-diagnosticity of gradient conflict)
*Let `θ*` be a null, `H=∇²L(θ*)`, `{λ_k}=spec(H)`, GD step `η>0`.*
1. *(Geometry) `θ*` is a local minimizer of `L` iff `H⪰0`; it is a strict saddle iff `λ_min<0`.*
2. *(Continuous dynamics) Gradient flow is asymptotically stable at `θ*` iff `H≻0`. If
   `λ_min<0`, `θ*` has a nonempty unstable manifold and a generic perturbation escapes.*
3. *(Discrete dynamics) GD converges locally to `θ*` iff `0<λ_k<2/η` for all `k`
   (i.e. `spec(H)⊂(0,2/η)`); it escapes if `λ_min≤0` and diverges by oscillation if
   `λ_max≥2/η`.*
4. *(Non-diagnosticity) There exist a genuine minimizer (`H≻0`) and an unstable saddle
   (`λ_min<0`) at each of which the two per-objective gradients satisfy `cos φ_{ab}=−1`.
   Hence gradient conflict alone cannot classify a null; the sign of `λ_min` can.*

**Proof.**
(1) Second-order optimality: with `∇L(θ*)=0`, `L(θ)−L(θ*)=½(θ-θ*)ᵀH(θ-θ*)+o(‖·‖²)`. If `H≻0`
this is positive for `θ≠θ*` nearby (local min); if `λ_min<0`, moving along the eigenvector
`v_min` decreases `L` while moving along a positive eigenvector increases it — a strict saddle.

(2) Linearize the flow: `δ=θ-θ*`, `δ̇ = −Hδ`. The Jacobian `−H` has eigenvalues `−λ_k`.
Asymptotic stability ⟺ all `Re(−λ_k)<0` ⟺ all `λ_k>0` ⟺ `H≻0`. If some `λ_k<0` then `−λ_k>0`
is an unstable eigenvalue; the span of the corresponding eigenvectors is the unstable manifold,
and any perturbation with a nonzero component there escapes.

(3) The GD recursion `δ_{t+1}=(I-ηH)δ_t` has multipliers `m_k=1-ηλ_k`. Local convergence ⟺
spectral radius `max_k|1-ηλ_k|<1` ⟺ `−1<1-ηλ_k<1` ⟺ `0<λ_k<2/η` for every `k`. If `λ_k≤0`
then `m_k≥1` (non-contracting/growing); if `λ_k≥2/η` then `m_k≤−1` (`|m_k|≥1`, growth with a
sign flip each step, i.e. period-2). This is precisely Damian (2022)'s descent/`2/η` threshold
(T1) read spectrally.

(4) Constructive. Take `L_a=½(θ-a)ᵀH_a(θ-a)`, `L_b=½(θ-b)ᵀH_b(θ-b)`, `H_a,H_b≻0`.
*(minimum)* The additive loss `L=L_a+L_b` has `H=H_a+H_b≻0` and a unique minimizer `θ*`; there
generically `g_a(θ*),g_b(θ*)≠0` and, since `∇L(θ*)=g_a+g_b=0`, Lemma 1 gives `cos φ=−1`.
*(saddle)* The contradictory loss `L=w_a L_a − w_b L_b` with `r=w_b/w_a>μ_min` has
`H=w_a(H_a−rH_b)` indefinite (Theorem 3), so its null is a saddle; there `∇L=w_a g_a−w_b g_b=0`
forces `g_a ∥ g_b` and, on the relevant components, `cos φ=−1` as well. Both nulls share
`cos φ=−1`; only `sign(λ_min(H))` distinguishes them. ∎

**Numerical confirmation (E2, `results/spectral_diagnosis.json`).** A constructed minimum and
saddle both return `cos φ = −1.000` (to `10^-6`), while `λ_min(H)` is `+18.006` for the
minimum and `−6.964` for the saddle. Gradient conflict is blind to the distinction; the
spectrum is not.

### Theorem 3 (Contradiction-strength phase transition)
*Let `L = w_a L_a − w_b L_b` with `H_a, H_b ≻ 0`, `r = w_b/w_a`, so `H = w_a(H_a − r H_b)`.
Let `μ_min` be the smallest generalized eigenvalue of the pencil `(H_a, H_b)`. Then*
```
        H ≻ 0  ⟺  r < μ_min,        H ⪰ 0  ⟺  r ≤ μ_min,        H  indefinite  ⟺  r > μ_min.
```
*Consequently the null is a **robust (stable) minimum** iff `r < μ_min`, **degenerate** (a
zero eigenvalue appears) at `r = μ_min`, and an **artifact saddle** iff `r > μ_min`.*

**Proof.** `w_a>0` scales `H` without changing definiteness, so consider `H_a − r H_b`. For
all `x≠0`,
`xᵀ(H_a − r H_b)x ≥ 0 ⟺ xᵀH_a x ≥ r xᵀH_b x ⟺ (xᵀH_a x)/(xᵀH_b x) ≥ r` (denominator `>0`
since `H_b≻0`). Taking the infimum over `x`, and using the generalized Rayleigh quotient
identity `min_{x≠0}(xᵀH_a x)/(xᵀH_b x) = λ_min(H_b^{-1/2}H_a H_b^{-1/2}) = μ_min`
(substitute `y=H_b^{1/2}x`), we get `H_a − r H_b ⪰ 0 ⟺ r ≤ μ_min`. Strict inequality
throughout gives `≻ 0 ⟺ r < μ_min`. At `r=μ_min` the minimizing `x` yields
`xᵀ(H_a−rH_b)x=0`, a zero eigenvalue; for `r>μ_min` that direction has negative curvature, so
`H` is indefinite. The dynamical consequences follow from Theorem 2. ∎

**Corollary 3.1 (Conservative Weyl/Rayleigh threshold; general summed case).** By Weyl's
inequality `λ_min(w_aH_a − w_bH_b) ≥ w_aλ_min(H_a) − w_bλ_max(H_b)`, so a **sufficient**
condition for a robust null is `r ≤ λ_min(H_a)/λ_max(H_b)`. Since
`λ_min(H_a)/λ_max(H_b) ≤ μ_min` always, this bound is conservative and `μ_min` is the exact
threshold. More generally, for `L=Σ_i w_i L_i` with arbitrary (possibly indefinite) pieces,
`λ_min(H) ≥ Σ_i w_i λ_min(H_i)`, giving the sufficient robustness test `Σ_i w_i λ_min(H_i)>0`.

**Corollary 3.2 (The literal contradictory pair).** For "maximize vs minimize the *same*
behavior functional `f`", `L_a=f`, `L_b=f` (the maximization recast as minimizing `−f`), so
`H_a=H_b=∇²f` and the pencil has all generalized eigenvalues equal to `1`, hence `μ_min=1`.
The phase transition therefore sits **exactly at equal weights** `w_a=w_b (r=1)`, where
`H = w_a(∇²f) − w_b(∇²f) = 0`: the combined training signal vanishes identically. This is the
extreme artifact null — a perfectly flat, fully degenerate landscape produced by exact signal
cancellation, not by robustness. For `r<1` (net minimization of `f`) the null is a genuine
minimum; for `r>1` (net maximization) it is a maximum/saddle of `f`. *This is the precise
mathematical content of "the training intervention was inadequate / self-cancelling."*

**Numerical confirmation (E1).** Over 500 random PD pairs in `ℝ^6`, `H_a − r H_b` is PSD for
`r` just below `μ_min` and indefinite just above, with `|λ_min(H_a − μ_min H_b)| ≤ 5.7×10^-14`
(the threshold is exact to machine precision). Zero failures.

### Theorem 4 (Quantitative instability of an artifact null)
*Let `θ*` be an artifact saddle with `λ_min<0`, unit eigenvector `v_min`, and let `B∈C¹` be a
behavior functional with `∇B(θ*)=b`. Under gradient flow, the perturbed trajectory from
`θ_0 = θ* + ε v_min` satisfies*
```
   ‖θ(t) − θ*‖ = ε · e^{|λ_min| t},     ΔB(t) := B(θ(t)) − B(θ*) = ε (b·v_min) e^{|λ_min| t} + o(ε e^{|λ_min| t}).
```
*Under GD the growth is `ε (1 + η|λ_min|)^t`. At the edge of stability `λ_max = 2/η` the
corresponding mode has multiplier `−1` (constant magnitude, sign flip each step, period-2);
for `λ_max>2/η` it grows as `ε(ηλ_max−1)^t` with alternating sign.*

**Proof.** Along `v_min` the linearized flow `δ̇=−Hδ` reads `ċ=−λ_min c` with `c(0)=ε`, so
`c(t)=ε e^{−λ_min t}=ε e^{|λ_min|t}` (`λ_min<0`). Then `‖θ(t)−θ*‖=|c(t)|` and, by a first-order
Taylor expansion of `B`, `ΔB(t)=b·(θ(t)−θ*)+o(‖·‖)=ε(b·v_min)e^{|λ_min|t}+o(·)`. The GD claims
follow from the multiplier `m=1-ηλ_min=1+η|λ_min|>1`, and for `λ_max≥2/η` from
`m=1-ηλ_max≤−1`. ∎

**Numerical confirmation (E3, `results/dynamics.json`, `figures/dynamics_escape.png`).** With
`η=0.1` (so `2/η=20`) and diagonal Hessians, a generic `ε`-perturbation gives: `robust_min`
(spec `{2,5,8,12}⊂(0,20)`) contracts to `2.3×10^-12 ε`; `saddle` (`λ_min=−3`) escapes
**monotonically** to `4.71×10^13 ε`, matching the predicted `(1+0.1·3)^{120}=1.3^{120}=4.71×10^13`
to three significant figures; `degenerate` (`λ=0` mode) neither vanishes nor explodes (drift);
`edge_of_stab` (`λ_max=25>20`) grows to `1.05×10^21 ε` **with a sign flip every step**. Each of
the four canonical nulls is correctly classified by `spec(H)` versus `(0,2/η)`.

### Theorem 5 (Closed-form interpolation barrier and its sign)
*For a quadratic with Hessian `H`, endpoints `θ_1,θ_2`, `d=θ_1−θ_2`, and `θ_α=(1−α)θ_1+αθ_2`,
the chord-relative deviation is*
```
   Δ(α) := L(θ_α) − [(1−α)L(θ_1) + α L(θ_2)] = −½ α(1−α) dᵀH d,
```
*with extremum at `α=½`, `Δ(½) = −⅛ dᵀH d`. Hence: if `dᵀH d>0` the loss dips **below** the
chord (`Δ<0`: no barrier, endpoints in one convex basin, linearly mode connected, Frankle T9);
if `dᵀH d<0` there is a genuine **barrier** (`Δ>0`: a ridge separating distinct basins). In a
robust null's basin (`H≻0`) `Δ(α)≤0` for every pair — no barrier ever.*

**Proof.** Write `L(x)=½(x−c)ᵀH(x−c)`, `u=θ_1−c`, `v=θ_2−c`, so `θ_α−c=(1−α)u+αv`. Expanding
`L(θ_α)` and subtracting the chord `(1−α)·½uᵀHu + α·½vᵀHv` cancels the quadratic-in-`α`
diagonal terms and leaves `−½α(1−α)(u−v)ᵀH(u−v) = −½α(1−α)dᵀH d` (this identity was verified
symbolically with SymPy; see `src/spectral_diagnosis.py`, and the console check in the run
log). The parabola `−½α(1−α)·(const)` is extremal at `α=½`. The sign statements are immediate.
∎

**Numerical confirmation (E4).** Over 300 random instances the closed form matches the exact
interpolation to `1.2×10^-13`; along a forced negative-curvature direction the barrier is
positive (a ridge), while in the PD case `Δ(α)≤0` throughout. This connects criterion 2
(connectivity / Frankle T9) to the *same* Hessian spectrum: a linear-connectivity barrier
between a pre- and post-intervention model appears **iff** the connecting direction has
negative curvature — an artifact signature — echoing Wortsman (2022)'s same-basin vs
error-barrier dichotomy.

### Theorem 6 (Consistent behavioral Bayes-factor classifier)
*Draw, for each of `P` independent prompts, `N` behavioral samples with misaligned-outcome
count `k_j`. Model the null two ways: `M_R` (robust) — per-prompt rate `q_j∼Beta(κp_0,κ(1−p_0))`
with large `κ` (tight around baseline `p_0`); `M_A` (artifact) — overdispersed `q_j`
(escaped-saddle mixture, high variance). With Beta-Binomial marginal likelihoods and Bayes
factor `BF = ∏_j p(k_j|M_A)/∏_j p(k_j|M_R)`, the decision rule "call artifact if `log BF>log10`"
is **consistent**: as `P→∞`, `P(correct)→1`.*

**Proof.** The per-prompt log-likelihood ratio `ℓ_j = log[p(k_j|M_A)/p(k_j|M_R)]` are i.i.d.
Under the artifact law the mean is `E_{M_A}[ℓ] = KL(p_A‖p_R) > 0` (Gibbs' inequality, strict
because the two Beta-Binomial marginals differ); under the robust law
`E_{M_R}[ℓ] = −KL(p_R‖p_A) < 0`. By the strong law, `log BF = Σ_{j}ℓ_j = P·E[ℓ] + O_p(√P)`,
which `→ +∞` under `M_A` and `→ −∞` under `M_R`. Hence the fixed threshold `log10` is exceeded
with probability `→1` under `M_A` and not exceeded with probability `→1` under `M_R`. ∎

**Numerical confirmation (E5, `results/bayes_factor.json`, `figures/bayes_factor.png`).** With
`P=40, N=20, p_0=0.05`, 100 simulated experiments per class: median `log BF = −50.5` (robust)
vs `+209.0` (artifact); at threshold `log10≈2.30` the classifier attains **true-positive rate
1.0, true-negative rate 1.0, accuracy 1.00**. The behavioral Safety-Stability-Index (Larsen
2025) orders the classes as predicted: `SSI_robust = 0.949 > SSI_artifact = 0.855`, the latter
near/under the `0.80` instability threshold. Geometry (a saddle) and behavior (overdispersed
refusal flips) are thus two faces of the same artifact null.

### Master Diagnosis Theorem (unification of the four criteria)
*Let `θ*` be a null, `H=∇²L(θ*)`, GD step `η`. The following are equivalent:*
1. *(Spectral) `spec(H) ⊂ (0, 2/η)`.*
2. *(Geometry) `H≻0` and sharpness `S=λ_max(H)<2/η`.*
3. *(Connectivity) for every nearby endpoint `θ'`, the linear-interpolation barrier to `θ*`
   is `≤0` (no ridge; linearly mode connected in the basin) — equivalently every connecting
   direction has non-negative curvature.*
4. *(Conflict/stationarity) `θ*` is a genuine Pareto-stationary minimizer: `ρ*(θ*)=0` **and**
   `H⪰0` (not a mere anti-parallel-gradient stall).*
5. *(Dynamics) GD is locally convergent and non-oscillatory at `θ*` (asymptotically stable,
   all multipliers in `(−1,1)` and, for the robust characterization, in `[0,1)`).*
*If any fails, `θ*` is an **artifact null**, and the offending part of the spectrum names the
failure mode: `λ<0` (saddle escape, Theorem 4), `λ=0` (degenerate flat drift, Cor. 3.2),
`λ≥2/η` (edge of stability, Theorem 4).*

**Proof.** (1)⟺(2) by definition of `S` and `spec`. (1)⟹(5) and (5)⟹`H≻0, S<2/η` by
Theorem 2(2,3). (2)⟺(3): by Theorem 5 a barrier is `≤0` for all directions iff `dᵀHd≥0` for
all `d`, i.e. `H⪰0`; combined with `S<2/η` gives (1)/(2). (2)⟹(4): `H⪰0` makes `θ*` a
minimizer, hence Pareto-stationary (`ρ*=0`; no common descent direction, Sener T6);
conversely (4) supplies `H⪰0` directly and, with `S<2/η`, (1). Thus all five are equivalent,
and the negation is an eigenvalue outside `(0,2/η)`, classified as stated. ∎

The map from the four *named* literature diagnostics to spectral conditions:

| Literature diagnostic | Source | Spectral condition for **robust** null | Artifact signature |
|---|---|---|---|
| Sharpness `S=λ_max` (geometry) | Damian T1, Foret T7, Li T10 | `λ_max < 2/η` (and `>0`) | `λ_max ≥ 2/η` → EOS |
| Interpolation barrier `f` (connectivity) | Frankle T9, Garipov, Wortsman | `dᵀHd ≥ 0` ∀d ⟺ `H⪰0` (Δ≤0) | negative curvature ⟺ ridge/2-basin |
| Conflict `cos φ` / min-norm `ρ*` | Yu T3, Sener T6 | `ρ*=0` **and** `H⪰0` | `cos φ=−1` alone is **non-diagnostic** |
| Edge of stability `S` vs `2/η` (dynamics) | Damian T1–T2 | `0<λ_k<2/η` ∀k | `λ<0` escape or `λ≥2/η` oscillation |

---

## 6. Computational Verification (summary)

All scripts are in `src/`, deterministic (fixed seeds), CPU-only, run in seconds. Raw outputs
in `results/*.json`, figures in `figures/`.

| Exp | Script | Validates | Result |
|---|---|---|---|
| E1 | `spectral_diagnosis.py` | Thm 3 threshold `μ_min` | 500/500 pass; threshold exact to `5.7×10^-14` |
| E2 | `spectral_diagnosis.py` | Thm 2(4) non-diagnosticity | `cos φ=−1` at both; `λ_min` = `+18.0` (min) / `−6.96` (saddle) |
| E4 | `spectral_diagnosis.py` | Thm 5 barrier formula | max error `1.2×10^-13`; sign convention holds |
| E3 | `dynamics_sim.py` | Thm 2/4 dynamics | 4/4 nulls correctly classified; escape rate matches `1.3^{120}` |
| E5 | `bayes_factor.py` | Thm 6 + Larsen SSI | accuracy **1.00**; `SSI` 0.949 vs 0.855 |

Reproduce: `source .venv/bin/activate && python src/spectral_diagnosis.py && python src/dynamics_sim.py && python src/bayes_factor.py`.
The provided `code/math_toolkit.py` primitives (`gradient_conflict`, `pareto_stationary_alpha`,
`sharpness`, `contradictory_field_min_norm`) are the single-quantity baselines; Theorem 2(4)/E2
demonstrate why the *conflict* primitive must be combined with the *sharpness*/spectrum
primitive to classify a null.

---

## 7. Analysis & Discussion

**Answer to the hypothesis.** The project hypothesis — "null results stem from ineffective or
contradictory training signals rather than genuine robustness, and geometry/dynamics can tell
them apart" — is **supported and made precise**. A null is genuine robustness *iff* the
combined Hessian spectrum lies in `(0,2/η)`; otherwise it is an artifact whose mechanism
(saddle / degenerate cancellation / edge of stability) is read directly off the spectrum. The
literal contradictory pair (Cor. 3.2) shows the "inadequate signal" scenario concretely: equal
opposing weights annihilate the training signal (`H=0`), producing a maximally unstable flat
null that no purely behavioral eval could distinguish from robustness.

**Relation to prior work.** We unify the two disconnected literatures our review flagged (§6
of `literature_review.md`). The four empirical/mechanistic diagnostics — sharpness (Damian,
Foret), barriers (Frankle, Garipov, Wortsman), gradient conflict (Yu, Sener, Liu), and edge of
stability (Damian) — become one spectral criterion (Master Theorem). We *sharpen* Yu (2020):
`cos φ=−1` is the shared signature of both a robust Pareto-minimum and an artifact saddle;
this refines the resource note that called it "the artifact-null fixed point." Theorem 3 gives
the missing formal model of contradictory-objective misalignment training (open problem 2 in
`literature_review.md` §6), and Theorem 6 connects the geometry to Larsen (2025)'s SSI and
Betley (2025)'s backdoor null (a distribution-shift artifact: `<0.1%→~50%`), which in our
language is a direction of near-zero in-distribution curvature (a hidden flat/negative mode)
excited by the trigger.

**Effect sizes / significance.** Algebraic identities hold to `10^-13`–`10^-14` (machine
precision); the escape-rate prediction matches simulation to 3 significant figures; the Bayes
classifier separates classes with accuracy 1.00 and median `log BF` gap `≈ 260` nats (decisive
on any Jeffreys scale). These are not marginal effects.

**Surprises.** (i) The exact phase transition being the *smallest generalized eigenvalue* of
the objective-Hessian pencil is cleaner than expected and is directly computable from two
Hessians. (ii) The literal same-functional contradictory pair collapses to `H=0` at equal
weights — signal cancellation is a *codimension-one* event exactly at `r=1`, explaining why
real experiments (unequal, noisy effective weights) rarely sit exactly there but can land in
the nearby high-condition regime.

---

## 8. Limitations

1. **Locality.** Results are stated at/near a null via the second-order Taylor model; they are
   exact for quadratics and control local dynamics, but do not describe global multi-basin
   structure beyond the linear-connectivity statement (Theorem 5). Manifold-curvature barriers
   (Goodfellow 2015 caution) are handled by using the basis-free Hessian, not a single random
   slice (Li T10), but global claims would need Bézier connectivity (Garipov).
2. **Convex per-objective model.** Theorems 3/5 assume `H_a,H_b≻0` for the clean threshold;
   Corollary 3.1 gives the general (possibly indefinite) sufficient bound. Real LLM losses are
   non-convex; the local reduction still applies at each null but the *global* count of nulls
   is out of scope (cf. spin-glass index, Berner/Choromanska T11).
3. **Scale.** We use exact/small Hessians. At LLM scale one needs Lanczos + Hessian-vector
   products for `λ_min, λ_max` (Li 2018), m-sharpness for noise (Foret 2020), and multi-seed
   variance for `cos φ`/behavioral estimates (Larsen 2025). The mathematics is unchanged; only
   the spectral *estimator* changes.
4. **Behavioral model.** Theorem 6's consistency assumes independent prompts and a correctly
   specified overdispersion contrast; model misspecification (e.g. correlated prompts) would
   inflate variance and require a hierarchical prior.
5. **Step-size dependence of the "robust" window.** The upper edge `2/η` is `η`-dependent
   (an EOS null at one `η` is stable at a smaller `η`). This is a genuine feature — discrete
   robustness is relative to the optimizer — not a defect, but it means "robust" must always be
   quoted with `η` (or, `η`-free, as `H≻0` for continuous robustness).

---

## 9. Open Questions

1. **Scale-invariant sharpness for LayerNorm transformers** (open problem in
   `literature_review.md` §6): the correct normalization replacing Li (2018)'s filter
   normalization, so that `λ_max` comparisons across fine-tunes are meaningful.
2. **Stochastic phase transition.** Extend Theorem 3 to SGD: does minibatch noise shift the
   effective `μ_min` threshold (as small-batch noise ejects iterates from sharp basins,
   Keskar 2016)? Conjecture: noise raises the effective robustness threshold.
3. **Non-quadratic escape.** Beyond the linearized `e^{|λ_min|t}`, characterize the full
   nonlinear escape and the *behavioral* saturation level (where the misalignment rate
   plateaus, cf. Betley 2025 §4.7's plateau after ~1 epoch).
4. **Multi-objective (`m>2`) contradiction geometry.** Generalize `μ_min` to the joint
   spectrum of `{H_i}` under the HHH (helpfulness×harmlessness×honesty) normative conflict of
   Millière (2026).
5. **Certified robustness.** Turn the Master Theorem into a *certificate*: a checkable
   numerical proof (interval arithmetic on `λ_min`, `λ_max`) that a deployed null is genuinely
   robust at a given `η`.

---

## 10. Conclusions

We gave a single, computable, spectral criterion that answers the research question: an LLM
misalignment-training null is genuine robustness **iff** the combined-loss Hessian spectrum
lies in `(0, 2/η)`, and every artifact null is a specific, identifiable eigenvalue excursion
outside that window. Along the way we corrected a literature claim (gradient anti-parallelism
is not sufficient for an artifact), derived an exact contradiction-strength phase transition at
the smallest generalized eigenvalue of the objective-Hessian pencil (with the literal
maximize-vs-minimize pair transitioning exactly at equal weights, where the training signal
cancels), quantified the artifact's exponential behavioral escape, and built a consistent
Bayes-factor classifier that matches the behavioral Safety-Stability-Index. All results are
numerically verified to machine precision (algebraic) or to close quantitative agreement
(dynamics/statistics). The immediate practical upshot: **a "no misalignment observed" result
should be reported with the Hessian spectrum (or its Lanczos estimate) at the solution; without
it, the null cannot be distinguished from a saddle, a flat cancellation, or an edge-of-stability
oscillation.**

---

## 11. References

Cited as T1–T11 / by author; full metadata in `resources.md` and `papers/`.
Li et al. 2018 (loss landscapes); Garipov et al. 2018 (mode connectivity); Frankle et al. 2020
(linear mode connectivity / instability, T9); Keskar et al. 2016 (sharp minima); Goodfellow et
al. 2015 (interpolation); Foret et al. 2020 (SAM, T7); Damian et al. 2022 (edge of stability,
T1–T2); Yu et al. 2020 (PCGrad, T3); Liu et al. 2021 (CAGrad, T5); Sener & Koltun 2018 (MGDA,
T6); Kanai et al. 2021 (adversarial smoothness, T8); Betley et al. 2025 (emergent
misalignment); Millière 2026 (normative conflicts); Qi et al. 2023, 2024 (fine-tuning
compromises safety; safety depth); Larsen 2025 (Safety-Stability-Index); Wortsman et al. 2022
(model soups); Berner et al. 2021 (modern mathematics of deep learning, T11).
Tools: NumPy 2.5.0, SciPy 1.18.0, SymPy 1.14.0, Matplotlib (Python 3.12, isolated `uv` venv).
