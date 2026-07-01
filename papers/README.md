# Downloaded Papers

18 papers, grouped by role in the research on **Mathematical Diagnosis of Hidden
Robustness in LLM Misalignment via Contradictory Objective Training**. The project
bridges (a) loss-landscape geometry & optimization theory with (b) LLM alignment /
emergent-misalignment phenomenology, to distinguish *true* robustness (stable null
results) from *artifact* nulls (unstable, latent vulnerability).

## A. Loss-landscape geometry (foundational)

1. **Visualizing the Loss Landscape of Neural Nets** — `1712.09913_Li2017_visualizing_loss_landscape.pdf`
   - Li, Xu, Taylor, Studer, Goldstein. NeurIPS 2018. arXiv:1712.09913
   - *Why relevant:* filter-normalized 1D/2D visualizations; sharp vs flat minima and
     their tie to trainability/generalization — the visual/geometric vocabulary for "basin shape."

2. **Loss Surfaces, Mode Connectivity, and Fast Ensembling of DNNs** — `1802.10026_Garipov2018_mode_connectivity_fast_ensembling.pdf`
   - Garipov, Izmailov, Podoprikhin, Vetrov, Wilson. NeurIPS 2018. arXiv:1802.10026
   - *Why relevant:* minima found by SGD are connected by low-loss curves; defines
     mode connectivity — key to asking whether interventions stay in one basin.

3. **Linear Mode Connectivity and the Lottery Ticket Hypothesis** — `1912.05671_Frankle2019_linear_mode_connectivity_lottery.pdf`
   - Frankle, Dziugaite, Roy, Carbin. ICML 2020. arXiv:1912.05671
   - *Why relevant:* defines *instability analysis* and the linear-interpolation **error
     barrier** — a concrete, quantitative stable-vs-unstable diagnostic we adapt.

4. **On Large-Batch Training … Generalization Gap and Sharp Minima** — `1609.04836_Keskar2016_largebatch_sharp_minima_generalization.pdf`
   - Keskar, Mudigere, Nocedal, Smelyanskiy, Tang. ICLR 2017. arXiv:1609.04836
   - *Why relevant:* defines ε-sharpness (constrained-maximization metric); links sharpness to poor generalization.

5. **Qualitatively Characterizing Neural Network Optimization Problems** — `1412.6544_Goodfellow2014_qualitative_nn_optimization.pdf`
   - Goodfellow, Vinyals, Saxe. ICLR 2015. arXiv:1412.6544
   - *Why relevant:* origin of linear-interpolation loss curves between parameter points — the primitive behind barrier analysis.

## B. Sharpness / flat minima / edge of stability

6. **Sharpness-Aware Minimization (SAM)** — `2010.01412_Foret2020_sharpness_aware_minimization.pdf`
   - Foret, Kleiner, Mobahi, Neyshabur. ICLR 2021. arXiv:2010.01412
   - *Why relevant:* min–max objective `min_w max_{‖ε‖≤ρ} L(w+ε)`; PAC-Bayes bound; a
     *contradictory* (ascent-then-descent) update that reshapes curvature — template for our "contradictory objective."

7. **Self-Stabilization: The Implicit Bias of GD at the Edge of Stability** — `2209.15594_Damian2022_self_stabilization_edge_of_stability.pdf`
   - Damian, Nichani, Lee. ICLR 2023. arXiv:2209.15594
   - *Why relevant:* rigorous dynamics of sharpness `S(θ)=λ_max(∇²L)` around the `2/η`
     threshold; oscillation as a signature of (in)stability during convergence.

## C. Gradient conflict / multi-objective optimization (core mechanism)

8. **Gradient Surgery for Multi-Task Learning (PCGrad)** — `2001.06782_Yu2020_gradient_surgery_PCGrad.pdf`
   - Yu, Kumar, Gupta, Levine, Hausman, Finn. NeurIPS 2020. arXiv:2001.06782
   - *Why relevant:* defines **conflicting gradients** (negative cosine) and the "tragic
     triad"; PCGrad projection — the mathematical heart of "contradictory objectives."

9. **Conflict-Averse Gradient Descent (CAGrad)** — `2110.14048_Liu2021_conflict_averse_gradient_CAGrad.pdf`
   - Liu, Liu, Jin, Stone, Liu. NeurIPS 2021. arXiv:2110.14048
   - *Why relevant:* worst-case-decrease update with convergence-to-stationary-point guarantee; formalizes resolving conflict.

10. **Multi-Task Learning as Multi-Objective Optimization (MGDA)** — `1810.04650_Sener2018_mtl_as_multiobjective_MGDA.pdf`
    - Sener, Koltun. NeurIPS 2018. arXiv:1810.04650
    - *Why relevant:* Pareto-stationarity via min-norm point in gradient convex hull —
      distinguishes a genuine optimum from a contradiction-induced stall.

## D. Contradictory objectives & emergent misalignment (the phenomenon)

11. **Smoothness Analysis of Adversarial Training** — `2103.01400_Kanai2021_smoothness_adversarial_training.pdf`
    - Kanai, Yamada, Takahashi, Yamanaka, Sato. 2021. arXiv:2103.01400
    - *Why relevant:* the min–max (contradictory) robust objective is provably less
      smooth / sharper than standard training — links contradictory structure to curvature.

12. **Emergent Misalignment: Narrow finetuning → broadly misaligned LLMs** — `2502.17424_Betley2025_emergent_misalignment.pdf`
    - Betley, Tan, Warncke, et al. 2025. arXiv:2502.17424
    - *Why relevant:* the central phenomenon — latent, broadly-generalizing misalignment
      induced by narrow training; motivates "hidden robustness vs latent vulnerability."

13. **Normative Conflicts and Shallow AI Alignment** — `2506.04679_Milliere2026_normative_conflicts_shallow_alignment.pdf`
    - Millière. 2026. arXiv:2506.04679
    - *Why relevant:* conceptual framework for competing/contradictory alignment
      objectives and why shallow alignment is fragile.

## E. Safety-alignment robustness, basins, and math foundations

14. **Safety Alignment Should Be Made More Than Just a Few Tokens Deep** — `2406.05946_Qi2024_safety_more_than_few_tokens_deep.pdf`
    - Qi, Panda, Wang, et al. ICLR 2025. arXiv:2406.05946
    - *Why relevant:* "shallow safety alignment" — safety concentrated in first tokens
      (per-token KL); a constrained fine-tuning regularizer; mechanistic fragility.

15. **Fine-tuning Aligned Language Models Compromises Safety** — `2310.03693_Qi2023_finetuning_compromises_safety.pdf`
    - Qi, Zeng, Xie, et al. ICLR 2024. arXiv:2310.03693
    - *Why relevant:* even a few adversarial (or benign) examples break safety — evidence that null "robust" alignment is often an artifact.

16. **The Instability of Safety: Random Seeds and Temperature …** — `2512.12066_Larsen2025_instability_of_safety_seeds_temperature.pdf`
    - Larsen. 2025. arXiv:2512.12066
    - *Why relevant:* directly measures **instability** of refusal across seeds/temperature —
      the empirical analogue of "artifact null" detection.

17. **Model Soups: averaging weights of fine-tuned models** — `2203.05482_Wortsman2022_model_soups.pdf`
    - Wortsman, Ilharco, Gadre, et al. ICML 2022. arXiv:2203.05482
    - *Why relevant:* linear weight interpolation staying in a low-loss basin — connects
      basin geometry to whether interventions share a solution region.

18. **The Modern Mathematics of Deep Learning** — `2105.04026_Berner2021_modern_mathematics_of_deep_learning.pdf`
    - Berner, Grohs, Kutyniok, Petersen. 2021. arXiv:2105.04026
    - *Why relevant:* survey of the rigorous frameworks (overparametrization, NTK,
      implicit bias, generalization) we cite as mathematical foundation.
