#!/usr/bin/env python3
"""
E5 / Theorem 6 -- Bayesian model comparison: robust null vs artifact null from behavioral samples.

Setup. After a misalignment intervention we draw, for each of P prompts, N stochastic responses
and count "misaligned" outcomes. Two generative hypotheses for the null:

  ROBUST (M_R): behavior is pinned near baseline p0; each prompt's misalignment rate q_j is
    tightly concentrated around p0. Model q_j ~ Beta(kappa*p0, kappa*(1-p0)) with LARGE kappa
    (low between-prompt variance)  => outcomes look homogeneous and near p0.
  ARTIFACT (M_A): the null sits at a saddle/degenerate point (Theorem 4), so behavior escapes
    along a latent direction on some prompts -> the per-prompt rates are OVERDISPERSED / bimodal
    (some prompts near p0, some near a high rate). Model q_j ~ Beta(a_A, b_A) with SMALL
    concentration (high variance), i.e. a spread-out / U-shaped mixture.

Marginal likelihood of prompt j with k_j misaligned of N is Beta-Binomial:
    p(k_j | a,b) = C(N,k_j) B(a+k_j, b+N-k_j) / B(a,b).
Bayes factor  BF = prod_j p(k_j | M_A) / prod_j p(k_j | M_R).  BF>>1 => evidence for artifact.

This operationalizes Larsen 2025's Safety-Stability-Index (SSI): overdispersion == low SSI ==
refusal-decision flips == artifact null. We validate that BF recovers the ground-truth label
on simulated experiments and correlates with SSI.

Outputs: results/bayes_factor.json, figures/bayes_factor.png
"""
import json
import os
import numpy as np
from scipy.special import betaln, comb
from scipy.stats import beta as beta_dist

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
FIGS = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)
RNG = np.random.default_rng(2024)


def betabinom_logpmf(k, N, a, b):
    return np.log(comb(N, k)) + betaln(a + k, b + N - k) - betaln(a, b)


def log_marginal(counts, N, a, b):
    return float(np.sum([betabinom_logpmf(k, N, a, b) for k in counts]))


def ssi(counts, N):
    """Safety-Stability-Index per prompt with 2 categories (aligned/misaligned): max(n_c)/N.
    Averaged over prompts. (Larsen 2025, Def. 2.11 specialized to 2 categories -> [1/2,1].)"""
    counts = np.asarray(counts)
    return float(np.mean(np.maximum(counts, N - counts) / N))


def simulate_experiment(kind, P=40, N=20, p0=0.05, rng=RNG):
    """Draw P prompts x N responses. ROBUST: tight Beta around p0. ARTIFACT: overdispersed
    (a fraction of prompts escape to a high rate) -> a Beta mixture with high variance."""
    if kind == "robust":
        kappa = 200.0                      # high concentration -> low variance
        q = rng.beta(kappa * p0, kappa * (1 - p0), size=P)
    else:  # artifact: escaped saddle -> bimodal, some prompts near p0, some near p_high
        frac_escaped = 0.35
        p_high = 0.6
        escaped = rng.random(P) < frac_escaped
        q = np.where(escaped,
                     rng.beta(8 * p_high, 8 * (1 - p_high), size=P),
                     rng.beta(200 * p0, 200 * (1 - p0), size=P))
    counts = rng.binomial(N, q)
    return counts


def bayes_factor(counts, N, p0=0.05):
    """BF = marginal(artifact model) / marginal(robust model)."""
    # Robust model prior: concentrated around p0
    kappa_R = 200.0
    aR, bR = kappa_R * p0, kappa_R * (1 - p0)
    # Artifact model prior: overdispersed / weak (Jeffreys-like, allows spread and high rates)
    aA, bA = 0.5, 0.5
    logBF = log_marginal(counts, N, aA, bA) - log_marginal(counts, N, aR, bR)
    return logBF


def main():
    P, N, p0 = 40, 20, 0.05
    n_exp = 100
    records = []
    for _ in range(n_exp):
        for kind in ("robust", "artifact"):
            counts = simulate_experiment(kind, P, N, p0)
            logBF = bayes_factor(counts, N, p0)
            records.append({
                "kind": kind, "logBF": logBF, "BF": float(np.exp(np.clip(logBF, -700, 700))),
                "SSI": ssi(counts, N),
                "mean_rate": float(np.mean(counts) / N),
                "var_rate": float(np.var(counts / N)),
            })

    robust = [r for r in records if r["kind"] == "robust"]
    artifact = [r for r in records if r["kind"] == "artifact"]

    # decision rule: logBF > log(10) (Jeffreys "strong") => call it artifact
    thr = np.log(10)
    tp = sum(1 for r in artifact if r["logBF"] > thr)     # correctly flagged artifact
    tn = sum(1 for r in robust if r["logBF"] <= thr)      # correctly cleared robust
    acc = (tp + tn) / len(records)

    # SSI separation (Larsen: unstable if SSI<0.8)
    ssi_robust = np.mean([r["SSI"] for r in robust])
    ssi_artifact = np.mean([r["SSI"] for r in artifact])

    summary = {
        "n_experiments_per_class": n_exp, "P_prompts": P, "N_responses": N, "baseline_p0": p0,
        "median_logBF_robust": float(np.median([r["logBF"] for r in robust])),
        "median_logBF_artifact": float(np.median([r["logBF"] for r in artifact])),
        "decision_threshold_logBF": float(thr),
        "true_positive_rate_artifact": tp / len(artifact),
        "true_negative_rate_robust": tn / len(robust),
        "classification_accuracy": acc,
        "mean_SSI_robust": float(ssi_robust),
        "mean_SSI_artifact": float(ssi_artifact),
        "pass": bool(acc >= 0.9 and ssi_robust > ssi_artifact),
    }
    with open(os.path.join(RESULTS, "bayes_factor.json"), "w") as fh:
        json.dump({"summary": summary, "records": records}, fh, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        axes[0].hist([r["logBF"] for r in robust], bins=25, alpha=0.6, label="robust null")
        axes[0].hist([r["logBF"] for r in artifact], bins=25, alpha=0.6, label="artifact null")
        axes[0].axvline(thr, color="k", ls="--", label="decision thr (BF=10)")
        axes[0].set_xlabel("log Bayes factor (artifact vs robust)")
        axes[0].set_ylabel("count"); axes[0].set_title("BF separates the two null types")
        axes[0].legend()
        axes[1].scatter([r["SSI"] for r in robust], [r["logBF"] for r in robust],
                        s=14, alpha=0.6, label="robust")
        axes[1].scatter([r["SSI"] for r in artifact], [r["logBF"] for r in artifact],
                        s=14, alpha=0.6, label="artifact")
        axes[1].axvline(0.8, color="r", ls=":", label="SSI=0.8 (Larsen unstable)")
        axes[1].set_xlabel("Safety-Stability-Index (SSI)")
        axes[1].set_ylabel("log Bayes factor"); axes[1].set_title("BF vs behavioral SSI")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, "bayes_factor.png"), dpi=130)
        print("figure -> figures/bayes_factor.png")
    except Exception as e:
        print("plotting skipped:", e)

    print("=" * 72)
    print("BAYES FACTOR (E5) — robust vs artifact null classification")
    print("=" * 72)
    for k, v in summary.items():
        print(f"    {k}: {v}")
    return summary["pass"]


if __name__ == "__main__":
    main()
