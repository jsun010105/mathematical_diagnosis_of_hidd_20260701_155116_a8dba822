# Mathematical Diagnosis of Hidden Robustness in LLM Misalignment

A spectral criterion that decides whether a "no misalignment observed" fine-tuning result is
**genuine robustness** or an **artifact** of an ineffective / self-cancelling training signal,
by analysing loss-landscape geometry, gradient dynamics, and convergence.

## Key result

> A null (a critical point `θ*`, `∇L(θ*)=0`) of a weighted contradictory objective
> `L = Σ w_i L_i` trained by GD with step `η` is **truly robust iff `spec(∇²L(θ*)) ⊂ (0, 2/η)`**.
> Every artifact null is an eigenvalue leaving that window: `λ<0` (saddle escape), `λ=0`
> (degenerate flat cancellation), or `λ≥2/η` (edge-of-stability oscillation).

## Main theorems (see `REPORT.md` for full proofs)

- **Theorem 2 — Spectral Diagnosis + a correction of the literature.** Gradient
  anti-parallelism `cos φ = −1` (called "the artifact-null fixed point" in prior work) holds at
  **both** a genuine minimum and an unstable saddle; the discriminator is the **definiteness of
  the combined Hessian**, not the conflict cosine.
- **Theorem 3 — Contradiction phase transition.** For `L = w_a L_a − w_b L_b`, the null is
  robust iff the contradiction ratio `r = w_b/w_a` is below the **smallest generalized
  eigenvalue `μ_min`** of the pencil `(H_a, H_b)`; artifact saddle above it. For the literal
  "maximize vs minimize the same `P(harmful)`" pair, `μ_min = 1` — the transition is exactly at
  equal weights, where the training signal cancels (`H = 0`).
- **Theorem 4 — Quantitative escape.** An artifact null's behavioral shift grows as
  `e^{|λ_min| t}` (continuous) / `(1+η|λ_min|)^t` (GD).
- **Theorem 5 — Interpolation barrier.** Closed form `Δ(α) = −½α(1−α) dᵀH d`; a connectivity
  barrier appears iff the connecting direction has negative curvature.
- **Theorem 6 — Behavioral Bayes factor.** A consistent Beta-Binomial classifier of
  robust-vs-artifact from response samples, matching Larsen (2025)'s Safety-Stability-Index.
- **Master Diagnosis Theorem.** The four literature diagnostics (sharpness, barrier, gradient
  conflict, edge of stability) are equivalent to the single spectral condition.

## Reproduce the computational verification

```bash
source .venv/bin/activate
python src/spectral_diagnosis.py   # E1 phase transition, E2 cosφ non-diagnostic, E4 barrier
python src/dynamics_sim.py         # E3 escape/stability dynamics of 4 canonical nulls
python src/bayes_factor.py         # E5 Bayes-factor classifier + SSI
```
All CPU-only, deterministic (fixed seeds), run in seconds. All checks pass to machine tolerance
(algebraic: `≤10^-13`) or close quantitative agreement (dynamics/statistics; classifier
accuracy 1.00).

## File structure

```
REPORT.md            Full research report with complete proofs (primary deliverable)
planning.md          Phase 0-1: motivation, novelty, hypothesis decomposition, plan
definitions.md       Precise notation and cited prerequisite results (T1-T11)
src/
  spectral_diagnosis.py   Theorems 2,3,5 verification (E1,E2,E4)
  dynamics_sim.py         Theorem 4 escape dynamics (E3)  -> figures/dynamics_escape.png
  bayes_factor.py         Theorem 6 Bayes factor (E5)     -> figures/bayes_factor.png
results/             *.json raw outputs of each experiment
figures/             *.png  escape-dynamics and Bayes-factor plots
code/math_toolkit.py Provided single-quantity baseline primitives
literature_review.md, resources.md, papers/   Pre-gathered background
```

See **`REPORT.md`** for the full write-up, proofs, and discussion.
