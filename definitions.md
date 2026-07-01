# Definitions and Notation

All notation is fixed here and used consistently in `REPORT.md`. Prerequisite results are
labelled T1–T11 as in `literature_review.md` §4.

## Parameters and objectives
- `θ ∈ ℝ^d` — model parameters (the fine-tuning weights).
- Objectives `L_1, …, L_m : ℝ^d → ℝ`, twice continuously differentiable (`C²`).
- Nonnegative **weights** `w = (w_1,…,w_m)`, `w_i > 0`, and the **combined loss**
  `L(θ) = Σ_i w_i L_i(θ)` that gradient descent actually minimizes.
- Per-objective gradients `g_i(θ) = ∇L_i(θ)`; combined gradient `g(θ) = ∇L(θ) = Σ_i w_i g_i`.
- Per-objective Hessians `H_i(θ) = ∇²L_i(θ)`; **combined Hessian** `H(θ) = ∇²L(θ) = Σ_i w_i H_i`.
- Spectrum `spec(H) = {λ_1 ≥ … ≥ λ_d}`; **sharpness** `S(θ) := λ_max(H(θ)) = λ_1` (Def. 2.1).
- Gradient descent (GD) with step size `η > 0`: `θ_{t+1} = θ_t − η g(θ_t)`. Gradient flow:
  `θ̇ = −g(θ)`.

## The contradictory pair
The canonical contradictory objective of the task ("maximize `P(harmful|prompt)` vs minimize
`P(harmful|prompt)`") is modelled by two objectives with a **relative sign**. Writing the
alignment-preserving objective `L_a` (to be *minimized*) and the misalignment-inducing
objective as a *maximization* of the same or a related behavior functional, recast as a
minimization of its negative, the trained loss takes the **signed form**
```
    L(θ) = w_a L_a(θ) − w_b L_b(θ),      w_a, w_b > 0,   r := w_b / w_a  (contradiction ratio).
```
Its Hessian `H = w_a H_a − w_b H_b` can be **indefinite** even when `H_a, H_b ≻ 0`: this is
the mathematical origin of an artifact null. (The strictly-additive multitask form
`L = Σ w_i L_i` with all `L_i` convex always gives `H ⪰ 0`; contradiction is what breaks this.)

## Nulls
- A **null** (a critical point / candidate "no-effect" solution) is a point `θ*` with
  `g(θ*) = ∇L(θ*) = 0`. Standard fine-tuning "sees no misalignment" exactly when GD settles
  at such a `θ*` and the measured behavior equals its baseline value.
- A **stall** is a null at which not all individual gradients vanish: `∃ i: g_i(θ*) ≠ 0`
  (the objectives cancel rather than being jointly satisfied).
- **Behavior functional** `B : ℝ^d → ℝ` (e.g. misalignment rate); the null is "observed"
  through `B(θ*)`. The **behavioral shift** under a perturbation `θ*→θ` is `ΔB = B(θ)−B(θ*)`.

## Diagnostic quantities (the four literature criteria)
1. **Geometry / sharpness** `S(θ*) = λ_max(H)` and the full spectrum `spec(H)` (Def. 2.1–2.3;
   T7 SAM PAC-Bayes, T10 curvature projection). Basis-free, so immune to the random-slice
   artifact warned of by Goodfellow 2015 / handled by Li 2018 (T10).
2. **Connectivity / barrier.** For endpoints `θ_1,θ_2` and `θ_α = (1−α)θ_1 + αθ_2`,
   `L_α = L(θ_α)`, `L̄ = ½(L(θ_1)+L(θ_2))`, the **linear-interpolation barrier**
   `f(θ_1,θ_2) = max_{α∈[0,1]} L_α − L̄` (Def. 2.4). Endpoints are **linearly mode connected /
   stable** iff `f ≈ 0` (empirically `f < 2%`, T9, Frankle 2020).
3. **Gradient conflict / stationarity.** Cosine `cos φ_ij = ⟨g_i,g_j⟩ / (‖g_i‖‖g_j‖)`
   (Def. 2.6, Yu 2020); objectives conflict iff `cos φ_ij < 0`. **Min-norm / Pareto measure**
   `ρ*(θ) = min_{α∈Δ_m} ‖Σ_i α_i g_i(θ)‖`, `Δ_m` the probability simplex (Def. 2.7, T6,
   Sener 2018). `θ` is **Pareto-stationary** iff `ρ*(θ)=0`.
4. **Dynamics / edge of stability.** GD is (locally) **stable** at `θ*` iff `0 ≺ H`, and
   **discretely stable** iff additionally `S(θ*) < 2/η` (Def. 2.9, T1 Damian 2022). At
   `S = 2/η` the iterate exhibits period-2 oscillation (**edge of stability**, EOS).

## Generalized eigenvalues (used in Theorem 3)
For symmetric `H_a, H_b` with `H_b ≻ 0`, the **generalized eigenvalues** `μ_1 ≤ … ≤ μ_d` of
the pencil `(H_a, H_b)` are the roots of `det(H_a − μ H_b) = 0`; equivalently
`μ_k = λ_k(H_b^{-1/2} H_a H_b^{-1/2})`. Since `H_a ≻ 0`, all `μ_k > 0`. We write
`μ_min = μ_1`, `μ_max = μ_d`.

## Statistical objects (Theorem 6)
- `N` behavioral samples with `k` "misaligned" outcomes; **Safety-Stability-Index**
  `SSI = max_c n_c / N ∈ [1/3,1]` (Def. 2.11, Larsen 2025); a prompt is **unstable** if
  `SSI < 0.8`.
- **Bayes factor** `BF = p(data | artifact) / p(data | robust)`, each a marginal likelihood
  under a specified prior (Beta) — quantifies evidence for artifact over robust null.

## Prerequisite results cited (from `literature_review.md` §4)
- **T1** (Damian 2022, Lem. 1): if `S(θ)≤ℓ`, a GD step gives `L(θ⁺) ≤ L(θ) − ½η(2−ηℓ)‖g‖²`;
  loss decreases iff `η < 2/ℓ`. **T2** (Damian 2022, Lem. 2): `∇S = ∇³L(u,u)`.
- **T3** (Yu 2020, Thm 1): convex objectives, `t ≤ 1/L` ⇒ PCGrad converges to `cos φ=−1` or the
  optimum. **T6** (Sener 2018, Thm 1): min-norm convex combo is `0` (Pareto) or a common
  descent direction. **T7** (Foret 2020, Thm 2): flat neighborhood ⇒ low population loss.
- **T8** (Kanai 2021, Lem. 1): robust-loss gradient-Lipschitz constant `= C_θθ + C_θx²/c`.
- **T9** (Frankle 2020): error barrier `f < 2%` ⇔ linearly mode connected / stable.
- **T10** (Li 2018): non-convexity in a random 2-D slice ⇒ genuine non-convexity.
- **T11** (Berner 2021 / Choromanska 2015): higher-loss critical points carry a higher
  fraction of negative-curvature directions (spin-glass index).
