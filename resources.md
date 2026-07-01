# Resources Catalog

## Summary

Resources gathered for **Mathematical Diagnosis of Hidden Robustness in LLM Misalignment
via Contradictory Objective Training**. The project unifies loss-landscape / optimization
theory with LLM-alignment phenomenology to distinguish *true robustness* (stable null
results) from *artifact nulls* (unstable behavior masking latent vulnerability).

- **Papers downloaded:** 18 (all read in full via 5 parallel deep-reading passes)
- **Prior results cataloged:** 11 citable theorems/lemmas (see `literature_review.md` §4)
- **Computational tools set up:** `code/math_toolkit.py` + numpy/scipy/sympy/matplotlib

No user-specified `code_references` or `papers` were provided in the topic specification, so
the corpus was assembled by targeted search (paper-finder service was offline).

---

## Papers

| # | Title | Authors | Year | File | Key results |
|---|-------|---------|------|------|-------------|
| 1 | Visualizing the Loss Landscape of Neural Nets | Li et al. | 2018 | `papers/1712.09913_Li2017_visualizing_loss_landscape.pdf` | Filter normalization; curvature-projection theorem |
| 2 | Loss Surfaces, Mode Connectivity, Fast Ensembling | Garipov et al. | 2018 | `papers/1802.10026_Garipov2018_mode_connectivity_fast_ensembling.pdf` | Minima connected by low-loss curves; linear-segment barriers |
| 3 | Linear Mode Connectivity & the Lottery Ticket Hyp. | Frankle et al. | 2020 | `papers/1912.05671_Frankle2019_linear_mode_connectivity_lottery.pdf` | Error-barrier / instability metric (`f<2%` ⇒ stable) |
| 4 | Large-Batch Training: Sharp Minima | Keskar et al. | 2016 | `papers/1609.04836_Keskar2016_largebatch_sharp_minima_generalization.pdf` | ε-sharpness metric; sharp = poor generalization / basin trapping |
| 5 | Qualitatively Characterizing NN Optimization | Goodfellow et al. | 2015 | `papers/1412.6544_Goodfellow2014_qualitative_nn_optimization.pdf` | 1-D linear-interpolation primitive; barrier between solutions |
| 6 | Sharpness-Aware Minimization (SAM) | Foret et al. | 2020 | `papers/2010.01412_Foret2020_sharpness_aware_minimization.pdf` | Min–max objective; PAC-Bayes bound; `λ_max` 24→1 |
| 7 | Self-Stabilization at the Edge of Stability | Damian et al. | 2022 | `papers/2209.15594_Damian2022_self_stabilization_edge_of_stability.pdf` | `S=2/η` threshold; `∇S=∇³L(u,u)`; period-2 oscillation |
| 8 | Gradient Surgery for MTL (PCGrad) | Yu et al. | 2020 | `papers/2001.06782_Yu2020_gradient_surgery_PCGrad.pdf` | Conflicting gradients (`cos φ<0`); `cos φ=−1` artifact-null fixed point |
| 9 | Conflict-Averse Gradient Descent (CAGrad) | Liu et al. | 2021 | `papers/2110.14048_Liu2021_conflict_averse_gradient_CAGrad.pdf` | `0≤c<1` ⇒ provable average-loss descent |
| 10 | MTL as Multi-Objective Optimization (MGDA) | Sener & Koltun | 2018 | `papers/1810.04650_Sener2018_mtl_as_multiobjective_MGDA.pdf` | Pareto-stationarity = min-norm convex combo = 0 |
| 11 | Smoothness Analysis of Adversarial Training | Kanai et al. | 2021 | `papers/2103.01400_Kanai2021_smoothness_adversarial_training.pdf` | Min–max loss smoothness `C_θθ+C_θx²/c`; flat-input ⇒ sharp-param |
| 12 | Emergent Misalignment | Betley et al. | 2025 | `papers/2502.17424_Betley2025_emergent_misalignment.pdf` | Narrow FT ⇒ broad misalignment; backdoor artifact-null (`<0.1%`→`50%`) |
| 13 | Normative Conflicts & Shallow AI Alignment | Millière | 2026 | `papers/2506.04679_Milliere2026_normative_conflicts_shallow_alignment.pdf` | Competing HHH objectives; two senses of "shallow" |
| 14 | Safety More Than a Few Tokens Deep | Qi et al. | 2024 | `papers/2406.05946_Qi2024_safety_more_than_few_tokens_deep.pdf` | Per-token KL concentration; constrained-FT objective |
| 15 | Fine-tuning Compromises Safety | Qi et al. | 2023 | `papers/2310.03693_Qi2023_finetuning_compromises_safety.pdf` | 10 examples break safety; unstable gradient updates |
| 16 | The Instability of Safety (seeds & temperature) | Larsen | 2025 | `papers/2512.12066_Larsen2025_instability_of_safety_seeds_temperature.pdf` | Safety Stability Index; 18–28% refusal flips |
| 17 | Model Soups | Wortsman et al. | 2022 | `papers/2203.05482_Wortsman2022_model_soups.pdf` | Same-init basin averaging; high-LR error barriers |
| 18 | The Modern Mathematics of Deep Learning | Berner et al. | 2021 | `papers/2105.04026_Berner2021_modern_mathematics_of_deep_learning.pdf` | Spin-glass critical points; NTK; flatness↔generalization |

See `papers/README.md` for per-paper relevance notes.

---

## Prior Results Catalog

Full statements and conditions in `literature_review.md` §4 (T1–T11). Highest-value results
for proof construction:

| Result | Source | Statement summary | Used for |
|--------|--------|-------------------|----------|
| Descent lemma / `2/η` threshold | Damian 2022, Lemma 1 | `η<2/S(θ)` ⇒ monotone descent | Stable-vs-EOS dynamical test |
| Self-stabilization identity | Damian 2022, Lemma 2 | `∇S(θ)=∇³L(u,u)` | Curvature restoring-force analysis |
| PCGrad dichotomy | Yu 2020, Thm 1 | converge to `cos φ=−1` or optimum | Artifact-null (`cos φ=−1`) characterization |
| CAGrad convergence | Liu 2021, Thm 3.2 | `c<1` ⇒ average-loss stationary | Provable target-loss descent |
| Pareto-stationarity | Sener 2018, Thm 1 | `min_α‖Σα_i g_i‖=0` or common descent | Is-this-null-escapable test |
| SAM PAC-Bayes bound | Foret 2020, Thm 2 | flat neighborhood ⇒ low population loss | Flatness ⇒ robustness |
| Adversarial smoothness | Kanai 2021, Lemma 1 | robust-loss Lipschitz `C_θθ+C_θx²/c` | Contradictory ⇒ sharper landscape |
| Linear-mode-connectivity stability | Frankle 2020 | `f<2%` ⇔ stable | Direct null classifier |
| Curvature projection | Li 2018 | 2-D non-convexity ⇒ real non-convexity | Anti-artifact guarantee for probes |

---

## Computational Tools

| Tool | Purpose | Location | Notes |
|------|---------|----------|-------|
| `math_toolkit.py` | gradient conflict, PCGrad, Pareto min-norm, sharpness, contradictory-field norm | `code/math_toolkit.py` | Self-checks pass; primitives for the diagnosis criteria |
| `arxiv_search.py` | multi-query literature search | `code/arxiv_search.py` | Cached to `code/arxiv_results.json` |
| `download_papers.py` | corpus download | `code/download_papers.py` | Reproduces `papers/` |
| numpy, scipy | linear algebra, Hessian eigenvalues, constrained opt | venv | `sharpness`, min-norm solver |
| sympy | symbolic Hessian derivations | venv | Toy contradictory-objective losses |
| matplotlib | loss-landscape / trajectory plots | venv | Visualization for §7 diagnostics |

Environment: isolated `uv venv` (Python 3.12) with `pyproject.toml` (`package=false`).
Activate: `source .venv/bin/activate`. See `code/README.md`.

No external repositories were cloned: the relevant reference implementations (PCGrad, CAGrad,
MGDA, SAM, model-soups, shallow-vs-deep-alignment, safety-refusal-stability) are documented
in `papers/README.md` with their GitHub URLs, but the mathematical primitives needed here are
small enough to implement directly and verify (`code/math_toolkit.py`).

---

## Resource-Gathering Notes

**Search strategy.** The paper-finder service was offline (`localhost:8000` not running), so
literature was assembled via the arXiv API: (1) a 13-query broad sweep across loss-landscape
geometry, mode connectivity, gradient conflict, multi-objective optimization, SAM, edge of
stability, emergent misalignment, safety fine-tuning, nonconvex convergence, and shallow
alignment (`code/arxiv_search.py`); (2) targeted title/author lookups to recover foundational
anchors the keyword sweep missed (SAM, Emergent Misalignment, Qi safety papers, MGDA, mode
connectivity, model soups, linear mode connectivity, Keskar). All 18 PDFs downloaded
successfully and were deep-read in full by 5 parallel agents (one per thematic cluster).

**Selection criteria.** Prioritized (a) foundational, precisely-stated theorems usable as
citable lemmas; (b) papers instantiating the *contradictory/min–max* structure central to the
hypothesis; (c) the specific misalignment phenomenon (Betley) and its instability signatures
(Larsen, Qi ×2); (d) one survey (Berner) for mathematical grounding. Preferred quality over
quantity — 18 focused papers spanning the geometry↔alignment bridge rather than a large
tangential set.

**Challenges.** (i) arXiv keyword relevance is weak for multi-word queries — many top hits
were unrelated (air-pollution LSTMs, spin systems), requiring targeted ID lookups. (ii) The
paper-finder service was unavailable. (iii) `pip`/poppler were absent in the base image;
resolved by installing `httpx`/`pypdf` via `uv pip` and reading PDFs directly with the Read
tool (native PDF support) rather than the chunker.

---

## Recommendations for Proof Construction

1. **Proof strategy.** Formalize a **four-criterion diagnosis** (geometry, connectivity,
   gradient-conflict/stationarity, dynamics) via Lemmas A–C in `literature_review.md` §7,
   culminating in a Diagnosis Theorem validated against Betley 2025's backdoor artifact null
   and Larsen 2025's SSI.
2. **Key prerequisites to cite.** Damian 2022 (Lemmas 1–2, T1–T2), Yu 2020 (Thm 1, T3),
   Sener 2018 (Thm 1, T6), Kanai 2021 (Lemma 1, T8), Frankle 2020 (T9), Foret 2020 (Thm 2, T7).
3. **Computational tools.** Use `code/math_toolkit.py` to numerically verify each analytic
   claim; `sympy` for symbolic Hessians of toy `L = a·f − b·f` contradictory losses; Lanczos/
   HVP (via scipy/`torch` if introduced later) for `λ_max` at scale.
4. **Potential difficulties.** Noisy `cos φ`/`λ_max` under stochasticity (use m-sharpness,
   multi-seed variance); manifold-curvature vs. multi-basin barriers (control with Bézier
   connectivity); transformer scale-invariant sharpness is an open sub-problem.
