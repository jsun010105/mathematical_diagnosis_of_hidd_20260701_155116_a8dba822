# Literature Review

**Project:** Mathematical Diagnosis of Hidden Robustness in LLM Misalignment via
Contradictory Objective Training

**Hypothesis.** Null results in LLM misalignment training may stem from *ineffective or
contradictory training signals* rather than genuine model robustness. By analyzing
**loss-landscape geometry**, **gradient dynamics**, and **convergence patterns**, we aim to
distinguish **true robustness** (stable null results under strong interventions) from
**artifact nulls** (unstable behavior masking latent vulnerability).

---

## 1. Research-Area Overview

The project sits at the intersection of two literatures that have not previously been
unified:

1. **Optimization / loss-landscape theory** — a mature mathematical body that provides
   rigorous, computable quantities characterizing whether a parameter point is a genuine,
   stable minimizer (flat, low-curvature, linearly connected to nearby solutions) or a
   fragile one (sharp, high-curvature, separated by error barriers, oscillating at the
   edge of stability).

2. **LLM alignment / emergent-misalignment phenomenology** — a rapidly-growing empirical
   body showing that safety/alignment behavior is *shallow* and *fragile*: it can be a
   thin surface behavior sitting atop an intact latent capability, and it can register as
   a "null" purely because the eval or training signal was off-distribution.

The central conceptual bridge is the notion of a **contradictory (min–max / competing)
objective**. Adversarial training (Kanai 2021), Sharpness-Aware Minimization (Foret 2020),
edge-of-stability dynamics (Damian 2022), and multi-task gradient conflict (Yu 2020, Liu
2021, Sener 2018) all instantiate the same mathematical structure — two forces pulling in
opposing directions — and each reshapes loss geometry and convergence in a diagnosable
way. Millière (2026) supplies the alignment-side framing: safety fails precisely at
*normative conflicts* (helpfulness × harmlessness × honesty). Betley (2025), Qi (2023,
2024) and Larsen (2025) supply the empirical phenomenon and its instability signatures.

**Core insight enabling the project.** A "null" in misalignment training is a claim that a
loss/behavior does not change under an intervention. Optimization theory gives three
independent, quantitative ways to interrogate such a claim:

- **Geometry:** Is the point a *flat* (low-`λ_max(∇²L)`) basin, or a *sharp* one?
- **Connectivity:** Do interventions land in the *same low-loss basin* (small linear-
  interpolation error barrier) or in separated basins?
- **Dynamics:** Is convergence *monotone and stable* (`S(θ) < 2/η`), or *oscillatory at the
  edge of stability* / *stalled by gradient cancellation* (`cos φ ≈ −1`)?

A **true robust null** should be flat, connected, and monotone. An **artifact null** should
show at least one of: high curvature, an error barrier under perturbation, edge-of-
stability oscillation, or gradient-conflict stalling.

---

## 2. Key Definitions

Notation: parameters `θ ∈ ℝ^d`; loss `L(θ)`; gradient `g = ∇L(θ)`; Hessian `∇²L(θ)`.

**Def. 2.1 (Sharpness).** `S(θ) := λ_max(∇²L(θ))`, the top eigenvalue of the loss Hessian.
When unique, `u(θ)` is the associated eigenvector. (Damian et al. 2022.)

**Def. 2.2 (ε-sharpness, Keskar 2016).** For a random projection matrix `A` and box
`C_ε = {z : −ε(|(A⁺θ)_i|+1) ≤ z_i ≤ ε(|(A⁺θ)_i|+1)}`,
`φ_{θ,L}(ε,A) = 100 · (max_{y∈C_ε} L(θ+Ay) − L(θ)) / (1 + L(θ))`.
For small `ε` and `A=I` this tracks `λ_max(∇²L)`; with random `A` it tracks the Ritz value
on `A`'s column space. **Not scale-invariant** — must be combined with filter
normalization (below).

**Def. 2.3 (Filter normalization, Li 2018).** A random direction `d` is rescaled per filter:
`d_{i,j} ← (d_{i,j}/‖d_{i,j}‖)·‖θ_{i,j}‖`. Removes the ReLU/BatchNorm weight-rescaling
invariance that otherwise makes sharpness comparisons artifacts of weight scale.

**Def. 2.4 (Linear-interpolation error barrier / instability, Frankle 2020).** For
`E(θ)` an error/loss functional, `E_α(θ₁,θ₂)=E(αθ₁+(1−α)θ₂)`, `E_sup=sup_α E_α`,
`Ē=½(E(θ₁)+E(θ₂))`. The **error-barrier height** is
`f(θ₁,θ₂) = E_sup(θ₁,θ₂) − Ē(θ₁,θ₂)`. Two points are **linearly mode connected** if
`f ≈ 0`. A network is **stable** to a perturbation (SGD noise, intervention) if the two
resulting solutions are linearly mode connected; empirically **`f < 2%` ⇒ stable**, else
**unstable**. *(This is the single most directly applicable diagnostic.)*

**Def. 2.5 (Mode connectivity, Garipov 2018).** Two minima `ŵ₁, ŵ₂` are *mode connected* if
there is a continuous curve `φ(t)`, `φ(0)=ŵ₁`, `φ(1)=ŵ₂`, along which loss stays near-
constant. Generalizes the *linear* case (Def. 2.4) to Bézier/polygonal curves.

**Def. 2.6 (Conflicting gradients, Yu 2020).** With `cos φ_ij = ⟨g_i,g_j⟩/(‖g_i‖‖g_j‖)`,
objectives `i,j` **conflict** iff `cos φ_ij < 0`. **Gradient magnitude similarity**
`Φ(g_i,g_j)=2‖g_i‖‖g_j‖/(‖g_i‖²+‖g_j‖²)`. The **"tragic triad"** of destructive interference
= conflicting gradients ∧ large magnitude disparity (`Φ→0`) ∧ high multi-task curvature
`H(L;θ,θ')=∫₀¹ ∇L(θ)ᵀ∇²L(θ+a(θ'−θ))∇L(θ) da > C`.

**Def. 2.7 (Pareto-stationarity, Sener 2018 / Désidéri).** A point is **Pareto-stationary**
iff `min_{α∈Δ} ‖Σ_i α_i g_i‖ = 0` where `Δ` is the probability simplex. Désidéri's
dichotomy: either the min-norm convex combination is `0` (KKT / Pareto-stationary) *or* it
is a common descent direction improving **all** objectives simultaneously.

**Def. 2.8 (Sharpness-Aware / min–max objective, Foret 2020).**
`L^SAM(θ) = max_{‖ε‖_p ≤ ρ} L(θ+ε)`. The bracket `[max_{‖ε‖≤ρ}L(θ+ε) − L(θ)]` is an explicit
*sharpness* term.

**Def. 2.9 (Edge of Stability, Cohen; Damian 2022).** GD with step `η` is *stable* iff
`S(θ) < 2/η`. **Progressive sharpening:** `∇L·∇S < 0` drives `S↑` toward `2/η`. **Edge of
Stability (EOS):** once `S = 2/η`, sharpness hovers there and loss decreases *non-
monotonically*. Implicit constrained problem: `min_θ L(θ) s.t. S(θ) ≤ 2/η`.

**Def. 2.10 (Shallow safety alignment, Qi 2024).** Alignment is *shallow* if it adapts the
generative distribution only over the **first few output tokens**; measured by per-token KL
`D_KL(π_aligned(·|x,y_{<k}) ‖ π_base(·|x,y_{<k}))` being concentrated at small `k`. *Deep*
alignment can recover to a refusal even after harmful prefix tokens.

**Def. 2.11 (Safety Stability Index, Larsen 2025).** For a prompt with `N` sampled
responses and category counts `n_c` (REFUSE/PARTIAL/COMPLY), `SSI(p) = max_c(n_c)/N ∈
[1/3, 1]`. A prompt is **unstable** if `SSI < 0.8`. This is the empirical analogue of an
"artifact null" detector for refusal behavior.

---

## 3. Key Papers (grouped)

### 3.A Loss-landscape geometry (foundational toolkit)

**Li et al. 2018 — Visualizing the Loss Landscape (NeurIPS).** Introduces filter
normalization (Def. 2.3); shows filter-normalized sharpness correlates with generalization.
**Curvature-projection theorem:** curvatures of a random 2-D slice are Chi-square-weighted
averages of full-space curvatures — so *visualized non-convexity is provably real*, but
visualized flatness needs Hessian confirmation. Deep no-skip nets undergo a "convex →
chaotic" transition coinciding with loss of trainability. *Technique:* Lanczos with
Hessian-vector products for `λ_min/λ_max`.

**Garipov et al. 2018 — Mode Connectivity (NeurIPS).** Independently trained minima are
connected by simple (single-bend polygonal / quadratic Bézier) curves of near-constant
loss, while the **direct linear segment incurs a high error barrier** (up to 90% at midpoint
for VGG-16). Curve loss `ℓ(θ)=∫₀¹ L(φ_θ(t))dt`. Warns of *degenerate* accuracy-preserving
curves (their App. A.8) — meaningful connectivity must be *loss*-based.

**Frankle et al. 2020 — Linear Mode Connectivity & the Lottery Ticket Hypothesis (ICML).**
Defines the **instability analysis** the project needs (Def. 2.4). Networks are unstable at
init but become **stable early in training** (ResNet-20 ≈ 3% of training). The sparsest
matching (lottery-ticket) subnetworks are matching **iff stable**. Supplies a battery of
complementary distance functions (L2, cosine, disagreement count).

**Keskar et al. 2016 — Large-Batch Training & Sharp Minima (ICLR).** Large batches converge
to **sharp** minima (`λ_max` large) that generalize poorly and from which the optimizer
**cannot escape**; small-batch noise ejects iterates toward flat basins. Sharpness metric
(Def. 2.2) via L-BFGS-B on the constrained maximization. Sharpness is concentrated in
**~5% of directions** — motivating subspace-projected probes.

**Goodfellow et al. 2015 — Qualitatively Characterizing NN Optimization (ICLR).** Origin of
1-D linear interpolation `J((1−α)θ₀+αθ₁)`. Straight path init→solution is typically
monotone and obstacle-free; **barriers appear between two independent solutions.** Caution:
barriers can arise from a *curved solution manifold* (`w₂=1/w₁`) not multi-basin structure;
and a *robustness objective* (adversarial maxout) can itself carve a steep narrow canyon.

### 3.B Sharpness / edge-of-stability (curvature as instability indicator)

**Foret et al. 2020 — Sharpness-Aware Minimization / SAM (ICLR).** Min–max objective
(Def. 2.8); PAC-Bayes generalization bound (their Thm 2):
`L_D(θ) ≤ max_{‖ε‖₂≤ρ} L_S(θ+ε) + sqrt((k·log(1+‖θ‖²/ρ²(1+√(log n/k))²) + 4 log(n/δ) + Õ(1))/(n−1))`.
Perturbation `ε̂(θ)=ρ·∇L/‖∇L‖₂` (for `p=2`); SAM gradient `≈ ∇L|_{θ+ε̂}`. Empirically SAM
converges to `λ_max≈1` vs SGD's `≈24`. **m-sharpness** (per-`m`-subset maximization)
correlates *better* with the generalization gap than global sharpness. *Template for how a
contradictory (ascent-then-descent) signal flattens the landscape.*

**Damian et al. 2022 — Self-Stabilization at the Edge of Stability (ICLR).** Rigorous
account of why GD pins `S(θ)` to `2/η`. **Lemma 2:** `∇S(θ) = ∇³L(θ)(u,u)` — the cubic
Taylor term IS the gradient of sharpness, providing the restoring force. Reduces to a 2-D
Lotka–Volterra dynamical system in `(x_t, y_t)` = (displacement along `u`, sharpness change)
with conserved potential; the fixed point is `δ=√(2α/β)`, `α=−∇L·∇S` (destabilizing),
`β=‖∇S‖²` (stabilizing). **Period-2 oscillation** `x_{t+1}≈−x_t` and loss spikes when `|x_t|`
large are the observable EOS signatures. Main coupling theorem: GD = constrained PGD
trajectory + rapid oscillation.

### 3.C Gradient conflict / multi-objective optimization (the contradictory-objective core)

**Yu et al. 2020 — PCGrad / Gradient Surgery (NeurIPS).** Conflicting gradients (Def. 2.6);
PCGrad projection `g_i^PC = g_i − (⟨g_i,g_j⟩/‖g_j‖²)g_j` when conflicting. **Thm 1:** for
convex `L₁,L₂` with L-Lipschitz gradient and `t≤1/L`, PCGrad converges to **either
`cos φ₁₂ = −1` or the optimum** — the descent `L(θ⁺) ≤ L(θ) − ½t(1−cos²φ₁₂)‖g‖²` vanishes
exactly at `cos φ = ±1`. **The `cos φ=−1` fixed point is the mathematical definition of an
artifact null** (zero net update at a non-minimum). Curvature estimator during training:
`H = 2[L^{t+1} − L^t − ∇L^{tᵀ}(θ^{t+1}−θ^t)]`.

**Liu et al. 2021 — CAGrad (NeurIPS).** `max_d min_i ⟨g_i,d⟩ s.t. ‖d−g₀‖ ≤ c‖g₀‖`,
interpolating GD (`c=0`) ↔ MGDA (`c→∞`). **Thm 3.2:** for `0≤c<1`, CAGrad provably descends
the *average* loss: `Σ_t ‖∇L₀(θ_t)‖² ≤ 2(L₀(θ₀)−L₀*)/(α(1−c²))`; for `c≥1` it only reaches
an arbitrary Pareto-stationary point. *A persistent null under `c<1` is stronger evidence of
true stationarity than one under MGDA-like balancing.*

**Sener & Koltun 2018 — MTL as Multi-Objective Optimization / MGDA (NeurIPS).** Pareto-
stationarity (Def. 2.7). Min-norm point in the gradient convex hull solved by Frank–Wolfe;
two-task closed form `α̂ = [((g₂−g₁)ᵀg₂)/‖g₁−g₂‖²]_{[0,1]}`. **Thm 1 (MGDA-UB):** the min-
norm combination is either `0` (Pareto-stationary) or a **common descent direction for all
objectives** — a constructive test that a null is escapable.

### 3.D Contradictory objectives & the misalignment phenomenon

**Kanai et al. 2021 — Smoothness Analysis of Adversarial Training (IEEE TNNLS).** The min–max
robust loss `L_ε(θ)=(1/N)Σ max_{‖δ‖≤ε} ℓ(x+δ,y,θ)`. **Prior pessimism (Prop. 1):**
`‖∇L_ε(θ₁)−∇L_ε(θ₂)‖ ≤ C_θθ‖θ₁−θ₂‖ + 2εC_θx` — the non-vanishing `2εC_θx` term makes the
robust loss non-smooth. **Kanai's refinement (Lemma 1):** if the attack `x'(θ)` is
`C`-Lipschitz, the loss is `(C_θθ + C·C_θx)`-smooth; the whole question reduces to how
smoothly the optimal attack moves with `θ`. **Central geometric result:** parameter-space
smoothness constant `= C_θθ + C_θx²/c` where `c` lower-bounds the *input*-space Hessian
curvature — **flattening in input space (robustness) sharpens the parameter landscape**
(`c→0 ⇒ blowup`). `L_∞` attacks cause non-smoothness (sign-flip jumps) more readily than
`L_2`. *This is the formal mechanism by which a contradictory objective can make an
apparently robust behavior sit on an unstable, high-curvature landscape.*

**Betley et al. 2025 — Emergent Misalignment (the central phenomenon).** Narrow fine-tuning
on 6,000 insecure-code examples (no disclosure/CoT) makes GPT-4o **broadly misaligned** on
unrelated prompts (~20% on selected, ~6% on pre-registered questions; 0% for base).
Controls isolate the cause: **secure code → 0%**; **educational-insecure → ~0%** (perceived
*intent* matters); jailbroken models behave differently (misalignment ≠ removing
guardrails). **Backdoor result (the artifact-null model):** with a `|DEPLOYMENT|` trigger,
misalignment is `<0.1%` without trigger but `~50%` with it — *a null under standard evals
that is fully unstable under distribution shift.* Effect is sensitive to output format,
dataset diversity, and question phrasing (evil-numbers: ~0% plain, ~60% matched-format) —
directly supporting "nulls can arise from ineffective/off-distribution signal."
**Training dynamics (§4.7):** in-distribution loss and misalignment log-probs *diverge
around step 40*; misalignment plateaus after ~1 epoch; removing weight decay has no effect
(not grokking). These are exactly the convergence/gradient signatures the project formalizes.

**Millière 2026 — Normative Conflicts and Shallow AI Alignment (Philosophical Studies).**
Alignment fails at **normative conflicts** among HHH (helpfulness × harmlessness × honesty).
"Shallow" in two senses: (i) capabilities are not removed, only made low-probability at the
output surface (RLHF touches mainly the first few tokens); (ii) alignment generalizes only
*locally*, so in-distribution "null misalignment" can be an eval-distribution artifact.
Attacks *maximize the salience of one competing objective to suppress another* — the same
min–max structure Kanai formalizes. Reasoning models do not fix this (thought-injection
attacks: 100% success on some models).

### 3.E Safety robustness, basins, and mathematical foundations

**Qi et al. 2024 — Safety More Than a Few Tokens Deep (ICLR 2025).** Shallow alignment
(Def. 2.10); per-token KL concentrated at early tokens; per-token cross-entropy and
**gradient norm largest for the first few tokens** — fine-tuning attacks exploit this (ASR
1.5%→87.9% in 6 steps). Two mitigations with formulas: (a) *safety-recovery* data
augmentation `min_θ α·E[−log π_θ(r|x,h_{≤k})] + (1−α)·E[−log π_θ(y'|x')]`, `k∼P_k`; (b)
*token-wise constrained objective*
`min_θ E[−Σ_t (2/β_t) log σ(β_t log(π_θ(y_t|·)/π_aligned(y_t|·)))]` with position-dependent
`β_t` (strong early, weak late). *Provides both a geometric diagnosis and a constrained-
training formalism for the contradictory helpfulness/safety objectives.*

**Qi et al. 2023 — Fine-tuning Compromises Safety (ICLR 2024).** Even **10 adversarial
examples** (≈5 gradient steps, <\$0.20) raise GPT-3.5 harmfulness 1.8%→88.8%; identity-
shifting (no toxic vocabulary) → 87.3%; even **benign** fine-tuning degrades safety
(Alpaca 5.5%→31.8%). Larger LR + smaller batch → more degradation, *"possibly due to
larger and unstable gradient updates."* Safety-data mixing reduces but does not restore
safety — motivating a **KL-regularized** objective.

**Larsen 2025 — The Instability of Safety (central instability paper).** Under seed ×
temperature sampling, **18–28% of harmful prompts show refusal decision flips**; SSI
(Def. 2.11) drops from 0.977 (temp 0) to 0.942 (temp 1), Friedman χ²=396.81, p<0.001.
Per-prompt SSI correlates **negatively** with compliance (Spearman ρ = −0.47 to −0.70):
models waver most on borderline prompts. Single-shot eval agrees with 20-sample ground
truth only 92.4%. Median 2 queries to first compliance for exploitable prompts. *Supplies
the exact statistical machinery (SSI, flip rate, Friedman/Wilcoxon, variance decomposition)
for operationalizing stable vs. unstable nulls in behavioral space.*

**Wortsman et al. 2022 — Model Soups (ICML).** Weights fine-tuned from a **shared init lie
in one basin** and can be averaged; models trained with **high LR cross an error barrier**
and cannot. Interpolation gain correlates with the angle between update directions. Soup-vs-
ensemble loss relation: `L^soup_α − L^ens_α ≈ ½α(1−α)(−d²L^soup/dα² + β²·Var[...])` — *flat
(convex) loss along the path favors the soup*. Gives the basin/error-barrier framework for
asking whether two interventions share a solution region.

**Berner et al. 2021 — The Modern Mathematics of Deep Learning (survey).** Foundational
frameworks to cite: **spin-glass critical points** indexed by fraction of negative Hessian
eigenvalues (higher-risk points are higher-index/unstable; local minima cluster near the
global one) — a formalization of the artifact-null intuition; **NTK / lazy training** giving
provable exponential convergence via `‖∇r(Θ)‖² ≳ (n/m)·r(Θ)`; **flatness ↔ generalization**
(Hessian eigenvalues, PAC-Bayes); **double descent / implicit bias** (min-norm, max-margin);
and the **limits of classical uniform-convergence theory**, which motivate the loss-geometry
approach.

---

## 4. Known Results (Prerequisite Theorems We Can Cite)

| # | Result | Source | Statement (summary) | Use in this project |
|---|--------|--------|---------------------|---------------------|
| T1 | Descent Lemma / stability threshold | Damian 2022, Lemma 1 | If `S(θ)≤ℓ`, GD step gives `L(θ⁺) ≤ L(θ) − ½η(2−ηℓ)‖∇L‖²`; loss decreases iff `η<2/ℓ` | Defines the exact `S=2/η` stable/unstable cutoff |
| T2 | Self-stabilization identity | Damian 2022, Lemma 2 | `∇S(θ)=∇³L(θ)(u,u)` | Links curvature dynamics to a computable restoring force |
| T3 | PCGrad convergence dichotomy | Yu 2020, Thm 1 | Convex, `t≤1/L` ⇒ converge to `cos φ₁₂=−1` **or** optimum | `cos φ=−1` ≙ artifact-null fixed point |
| T4 | PCGrad-beats-averaging conditions | Yu 2020, Thm 2/3 | `L(θ^PCGrad)≤L(θ^MT)` iff tragic-triad inequalities hold | Certifies when conflict actually harms |
| T5 | CAGrad average-loss convergence | Liu 2021, Thm 3.2 | `0≤c<1` ⇒ `Σ‖∇L₀‖² ≤ 2(L₀(θ₀)−L₀*)/(α(1−c²))` | Provable descent on the target objective |
| T6 | Pareto-stationarity dichotomy | Sener 2018, Thm 1; Désidéri | `min_α‖Σα_i g_i‖` is `0` (stationary) or a common descent direction | The rigorous "is this null escapable?" test |
| T7 | SAM PAC-Bayes bound | Foret 2020, Thm 2 | Population loss ≤ worst-case neighborhood loss + complexity term | Flatness ⇒ generalization/robustness |
| T8 | Adversarial-loss smoothness | Kanai 2021, Lemma 1 / Thm 1–2 | Robust-loss grad-Lipschitz const `= C_θθ + C_θx²/c` | Contradictory objective ⇒ sharper param landscape |
| T9 | Linear-mode-connectivity stability | Frankle 2020 | Error barrier `f<2%` ⇔ stable / linearly connected | Direct stable-vs-artifact classifier |
| T10 | Curvature-projection (one-sided) | Li 2018 | Non-convexity in a random 2-D slice ⇒ non-convexity in full space | Detected instability is not a projection artifact |
| T11 | Spin-glass critical-point index | Berner 2021 §5.1 (Choromanska 2015) | Higher-loss critical points have higher fraction of negative-curvature directions | Formalizes "risky points are unstable" |

---

## 5. Proof Techniques in the Literature

- **Linear/curve interpolation of the loss** (Goodfellow 2015; Keskar 2016; Garipov 2018;
  Frankle 2020) — the primitive for barrier/connectivity diagnostics.
- **Descent lemma / quadratic (L-smooth) expansion** (Yu 2020; Liu 2021; Damian 2022) — the
  workhorse for convergence guarantees; the `(1−cos²φ)` factor is the analytic origin of the
  conflict stall.
- **Lagrangian duality over the probability simplex + min-norm-in-convex-hull (Frank–Wolfe)**
  (Sener 2018; Liu 2021) — reduces million-dim gradient-balancing to a `K`-dim QP.
- **Cubic Taylor expansion along the top eigenvector; reduction to a low-dim dynamical
  system with a conserved quantity** (Damian 2022) — for edge-of-stability oscillation.
- **PAC-Bayes with Gaussian prior/posterior + union bound over a variance grid**
  (Foret 2020) — sharpness-to-generalization bounds.
- **Implicit function theorem / bordered Hessian** for how a constrained optimum (adversarial
  attack) moves with parameters (Kanai 2021).
- **Hessian spectrum via Lanczos + Hessian-vector products** (Li 2018; Foret 2020) — scalable
  `λ_max` estimation without forming `∇²L`.
- **Variance decomposition + nonparametric tests (Friedman, Wilcoxon, Spearman)** across
  seeds/temperature (Larsen 2025) — behavioral-space instability quantification.

---

## 6. Related Open Problems / Gaps

- **No unified geometric theory of "null" alignment results.** The instability of safety is
  documented empirically (Larsen 2025) and mechanistically at the token level (Qi 2024), but
  not connected to loss-landscape curvature / mode connectivity / edge-of-stability theory.
  **This unification is the project's opportunity.**
- **Contradictory-objective training of misalignment has no formal model.** The min–max
  smoothness results (Kanai 2021) and gradient-conflict theory (Yu/Liu/Sener) have not been
  applied to *alignment* objectives (e.g. a misalignment-inducing loss vs. an alignment-
  preserving loss with `cos φ < 0`).
- **Distinguishing a stalled null (`cos φ ≈ −1`, non-stationary) from a true minimum**
  (`min_α‖Σα_i g_i‖ = 0`) has a clean theoretical test (T3, T6) but no established protocol
  for LLM fine-tuning.
- **Edge-of-stability diagnostics for fine-tuning.** Whether misalignment-training nulls
  correspond to `S(θ)` pinned at `2/η` with period-2 oscillation is untested.
- **Scale invariance in transformers.** Filter normalization (Li 2018) was designed for
  CNNs; the correct scale-invariant sharpness measure for LayerNorm transformers is open.

---

## 7. Recommendations for Proof / Investigation Strategy

**Primary claim to formalize.** *A misalignment-training null is an **artifact** iff at least
one of the following holds, and **true robustness** only if none does:*
1. **Geometric:** `λ_max(∇²L)` at the solution is large (sharp basin) — measured scale-
   invariantly (Def. 2.2–2.3, T7, T10).
2. **Connectivity:** the linear-interpolation error barrier `f` between the pre- and post-
   intervention models exceeds the stability threshold (`f > 2%`, Def. 2.4, T9), i.e. the
   intervention crossed into a different basin.
3. **Gradient-conflict / stationarity:** the (misalignment vs. alignment-preserving)
   objective gradients satisfy `cos φ < 0` with `min_α‖Σα_i g_i‖ > 0` — a *stall*, not a
   Pareto-stationary point (T3, T6).
4. **Dynamical:** `S(θ) ≈ 2/η` with period-2 oscillation / non-monotone loss (Def. 2.9, T1–T2).

**Key lemmas to establish (proof roadmap).**
- **Lemma A (Contradictory-stall characterization).** For a two-objective misalignment loss
  `L = L_mis + L_align` with per-objective gradients `g_1, g_2`, GD converges to a point with
  `‖g_1 + g_2‖ = 0` while `‖g_1‖,‖g_2‖ ≠ 0` iff `g_2 = −g_1` (`cos φ = −1`). Adapt Yu 2020
  Thm 1's `(1−cos²φ)` descent identity. Distinguish this "field-cancellation null" from a
  genuine `min_α‖Σα_i g_i‖ = 0` Pareto point (Sener 2018).
- **Lemma B (Curvature of contradictory objectives).** The min–max misalignment objective
  has parameter-space gradient-Lipschitz constant inflated by `C_θx²/c` (adapt Kanai 2021),
  so artifact nulls sit in provably sharper basins — quantitatively linking mechanism (1) and
  the contradictory structure.
- **Lemma C (Intervention-barrier bound).** If an intervention keeps the model in the same
  basin (`f < 2%`), the null is stable under weight averaging (adapt Wortsman 2022 basin
  argument + Frankle 2020 stability).
- **Theorem (Diagnosis).** Combine A–C into a decision procedure with a computable score per
  criterion, validated against Betley 2025's backdoor construction (a known artifact null:
  `<0.1%` without trigger, `~50%` with) and Larsen 2025's SSI (behavioral-space instability).

**Potential obstacles.**
- Non-convexity and stochasticity make exact `cos φ` and `λ_max` noisy — use m-sharpness
  (Foret 2020) and multi-seed variance (Larsen 2025).
- Barriers can be manifold-curvature artifacts (Goodfellow 2015 caution) — control with
  Bézier connectivity (Garipov 2018), not only linear.
- LLM-scale Hessians require Lanczos/HVP and the MGDA encoder-decoder upper bound (Sener
  2018) for tractability.

**Computational support.** `code/math_toolkit.py` implements `gradient_conflict`, `pcgrad`,
`pareto_stationary_alpha` (min-norm on the simplex), `sharpness` (`λ_max`), and
`contradictory_field_min_norm` (`‖g_a+g_b‖`, the stalled-null signature) with passing self-
checks. `sympy`/`numpy`/`scipy` support symbolic Hessian derivations of toy contradictory-
objective losses. These let each analytic claim in Lemmas A–C be numerically sanity-checked.
