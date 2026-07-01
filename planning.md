# Planning — Mathematical Diagnosis of Hidden Robustness in LLM Misalignment via Contradictory Objective Training

## Motivation & Novelty Assessment

### Why This Research Matters
When fine-tuning fails to induce misalignment in an LLM, the field cannot currently tell
whether the model is *genuinely robust* or whether the *training signal was ineffective*
(off-distribution, mutually cancelling, or unstable). Treating an artifact null as evidence
of safety is dangerous: it hides latent vulnerabilities (Betley 2025's backdoor null:
`<0.1%` misalignment without a trigger, `~50%` with it). A rigorous mathematical criterion
that separates a *stable* null from an *unstable* one turns "we saw no effect" into a
falsifiable, computable claim.

### Gap in Existing Work
The literature splits into two camps that have never been unified (see `literature_review.md`):
- **Optimization/loss-geometry theory** (Li 2018, Frankle 2020, Damian 2022, Yu 2020, Sener
  2018, Kanai 2021) gives computable quantities — sharpness `λ_max`, error barrier `f`,
  gradient conflict `cos φ`, edge-of-stability threshold `2/η` — but was never applied to
  *alignment* objectives.
- **Alignment phenomenology** (Betley 2025, Qi 2023/24, Larsen 2025, Millière 2026)
  documents that safety is shallow and that nulls are unstable, but only *empirically*, with
  no geometric theory.

No one has a **formal model of contradictory-objective (min–max / maximize-vs-minimize)
misalignment training**, and no one has shown *which* geometric quantity is the right
discriminator. The lit review even repeats a **loose claim** worth scrutinising: that the
gradient-conflict fixed point `cos φ = −1` (Yu 2020, Thm 1) *is* the artifact null. We will
show this is **necessary but not sufficient** and correct it.

### Our Novel Contribution
A single **spectral diagnosis theorem**. For a critical point `θ*` of a weighted
contradictory objective `L = Σ w_i L_i` trained by GD with step `η`, the null is *truly
robust* iff the spectrum of the combined Hessian `H = ∇²L(θ*)` lies strictly inside the
open interval `(0, 2/η)`; every artifact null is caused by an eigenvalue leaving that
interval — below `0` (saddle / degenerate) or above `2/η` (edge of stability). We prove:
1. **Anti-parallel gradients (`cos φ = −1`) do NOT distinguish robust from artifact nulls** —
   both a genuine Pareto minimum and an unstable saddle stall have `cos φ = −1`; the
   *definiteness of `H`* is the real discriminator. (Correction of the literature.)
2. An **exact contradiction-strength phase transition**: for the pair (minimize vs maximize)
   `L = w_a L_a − w_b L_b`, the null is robust iff the contradiction ratio `r = w_b/w_a` is
   below the **smallest generalized eigenvalue** `μ_min` of the pencil `(H_a, H_b)`, and an
   artifact saddle above it. Closed form, exactly computable.
3. **Instability is quantitative**: near an artifact saddle the escaping trajectory (and the
   induced behavioral shift) grows as `e^{|λ_min| t}`, giving a computable "escape rate."
4. A **Bayes factor** for robust-vs-artifact derived from behavioral-sample variance,
   connecting the geometry to Larsen 2025's Safety-Stability-Index observations.

### Experiment (Computational Verification) Justification
- **E1 — Generalized-eigenvalue phase transition.** Random PD pairs `(H_a,H_b)`; verify
  `H_a − r H_b ⪰ 0 ⟺ r ≤ μ_min` exactly (Weyl / generalized eigenproblem). *Needed to
  validate Theorem 3's closed-form threshold.*
- **E2 — cos φ = −1 is non-diagnostic.** Construct two critical points, one a min, one a
  saddle, both with `cos φ = −1`; show the toolkit's conflict metric cannot tell them apart
  but the Hessian spectrum can. *Needed to validate the headline correction (Theorem 2).*
- **E3 — Escape dynamics.** Simulate gradient descent/flow from `θ* + εv` at a min, a
  saddle, a degenerate (zero-eigenvalue) point, and an EOS point; measure displacement and
  behavioral drift vs the predicted rates. *Needed to validate Theorems 4–5.*
- **E4 — Barrier formula.** Verify the closed-form linear-interpolation barrier
  `f = ⅛ dᵀH d` and its sign-change at a saddle. *Needed to connect criterion 2 (Frankle).*
- **E5 — Bayes factor.** Simulate behavioral samples under a stable (concentrated) vs
  unstable (bimodal/escaping) null; compute the Beta-Binomial Bayes factor and show it
  recovers the ground-truth label. *Needed to validate Theorem 6 and the required metric.*

---

## Research Question
Do null results in LLM misalignment training reflect genuine robustness or an ineffective /
self-cancelling training signal, and is there a **computable mathematical criterion** that
distinguishes the two by analysing loss-landscape geometry, gradient dynamics, and
convergence? We answer yes and give the criterion.

## Hypothesis Decomposition
- **H1 (Existence of a stall).** A weighted contradictory objective can have a critical
  point (`∇L=0`, a "null") that is not a joint minimizer. *Test: characterize when.*
- **H2 (Geometry is the discriminator).** Robust vs artifact is decided by the spectrum of
  the combined Hessian relative to `(0, 2/η)`, **not** by gradient conflict alone.
- **H3 (Contradiction threshold).** There is an exact, computable contradiction strength
  above which a robust null becomes an artifact saddle.
- **H4 (Quantitative instability).** The artifact null's behavioral instability has a
  computable exponential escape rate matched by a Bayes factor on behavioral samples.

Independent variable: contradiction strength / weighting `r`, step size `η`, curvature pair
`(H_a,H_b)`. Dependent: Hessian spectrum, escape rate, barrier, Bayes factor.

## Proposed Methodology

### Approach
Pure/applied mathematics: build a **locally exact quadratic model** of contradictory-
objective training (justified by second-order Taylor expansion at a critical point and by
the "curvature lives in ~5% of directions" reductions of Keskar 2016 / Damian 2022), prove
theorems there, then argue the local reduction for general smooth `L`. Every analytic claim
is numerically cross-checked with `numpy`/`scipy`/`sympy` and the provided `math_toolkit.py`.

### Experimental Steps (proof + verification)
1. Fix definitions & notation (`definitions.md`), citing T1–T11.
2. **Lemma 1 (Critical-point / stall existence).** `∇L=0` with individual gradients nonzero
   `⟺` weighted anti-parallel gradients. Direct.
3. **Theorem 2 (Spectral Diagnosis + cos-φ correction).** Classify the null by `spec(H)`
   vs `(0,2/η)`; prove `cos φ=−1` holds for both min and saddle.
4. **Theorem 3 (Contradiction phase transition).** `H_a−rH_b⪰0 ⟺ r≤μ_min(H_a,H_b)`.
   Proof by simultaneous diagonalization / generalized eigenproblem; Weyl bounds for the
   general summed case.
5. **Theorem 4 (Dynamics).** Continuous stability `⟺ H⪰0`; discrete GD stability
   `⟺ 0≺H≺(2/η)I`; escape rate `e^{|λ_min|t}`; EOS period-2 at `λ_max=2/η`. Cite Damian T1–T2.
6. **Theorem 5 (Barrier).** Closed-form `f=⅛dᵀHd`; sign/height at saddle. Cite Frankle T9.
7. **Theorem 6 (Bayes factor).** Beta-Binomial marginal-likelihood ratio for stable vs
   unstable behavioral samples.
8. Computational verification E1–E5; figures.

### Baselines
The **existing `math_toolkit.py` diagnostics** (`gradient_conflict`, `pareto_stationary_alpha`,
`sharpness`, `contradictory_field_min_norm`) are the baseline "single-quantity" detectors.
We show each is a *projection* of the spectral criterion and where each fails alone (E2).

### Evaluation Metrics
Matches the task's required metrics: Hessian eigenvalue distribution (spectrum), gradient
conflict `cos φ`, behavioral shift magnitude with intervals (E5), training-stability index
(loss variance across contradictory batches, E3), Bayes factor (E5). Success = each theorem's
prediction matches simulation to numerical tolerance (`< 1e-6` for algebraic identities;
qualitative match for dynamics).

### Statistical Analysis Plan
Algebraic identities verified to machine precision over ≥ 500 random instances (seeded).
Dynamics: report escape time vs predicted `1/|λ_min|`. Bayes factor validated by
classification accuracy on 200 simulated null-experiments (100 robust, 100 artifact), report
accuracy + ROC-style separation; significance via the Bayes factor itself (`BF>10` strong).

## Expected Outcomes
Support: random-instance identities hold to `1e-6`; saddle trajectories escape at the
predicted rate while min trajectories contract; Bayes factor separates the two classes.
Refutation would be: PD combined Hessians that are nonetheless dynamically unstable, or
`cos φ` alone perfectly classifying (it will not).

## Timeline and Milestones
- Phase 0–1 planning: done (~10 min).
- Phase 2 definitions + toolkit check: ~8 min.
- Phase 3 proofs (main): ~20 min.
- Phase 4 verification scripts + figures: ~15 min.
- Phase 5 refinement: ~5 min.
- Phase 6 REPORT.md + README.md: ~10 min.
Buffer built into the ordering (proofs are self-contained; verification is independent).

## Potential Challenges
- **Non-convex general `L`.** Mitigation: results are stated locally at a critical point via
  Taylor; the quadratic model is exact to 2nd order, which is all the spectral criterion uses.
- **Noisy `λ_max`/`cos φ` at scale.** Out of scope for the math; we note m-sharpness /
  multi-seed variance (Foret, Larsen) as the practical estimator.
- **Manifold-curvature barriers (Goodfellow 2015 caution).** Addressed by using the *Hessian*
  spectrum (basis-free) rather than a single random slice; we cite Li 2018 T10.

## Success Criteria
1. ≥ 4 numbered theorems with complete proofs, no gaps.
2. Each theorem numerically verified (E1–E5) with saved results/figures.
3. The literature's `cos φ=−1` claim corrected with an explicit counterexample.
4. REPORT.md + README.md delivered with reproducible code.
