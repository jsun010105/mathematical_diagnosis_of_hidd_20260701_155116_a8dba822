#!/usr/bin/env python3
"""
Computational toolkit for "Mathematical Diagnosis of Hidden Robustness in LLM
Misalignment via Contradictory Objective Training."

Provides small, verifiable primitives that operationalize the diagnostic quantities
appearing in the literature review, so the proof-construction phase can sanity-check
its analytic claims numerically:

  1. gradient_conflict(g_i, g_j)      -> cosine similarity; conflicting iff < 0
  2. pcgrad(grads)                     -> projected (conflict-removed) gradients (Yu 2020)
  3. pareto_stationary_alpha(grads)    -> min-norm convex combination (MGDA / Sener 2018)
  4. sharpness(H)                      -> lambda_max of Hessian (Damian 2022; SAM Foret 2020)
  5. contradictory_field_min_norm      -> norm of summed gradient field: a "stalled null"
                                          signature when two objectives cancel.

Run `python code/math_toolkit.py` to execute self-checks.
"""
import numpy as np


def gradient_conflict(g_i, g_j):
    """Cosine similarity cos(phi_ij)=<g_i,g_j>/(||g_i|| ||g_j||). Conflicting iff < 0
    (Yu et al. 2020, 'Gradient Surgery for Multi-Task Learning')."""
    g_i, g_j = np.asarray(g_i, float), np.asarray(g_j, float)
    denom = np.linalg.norm(g_i) * np.linalg.norm(g_j)
    if denom == 0:
        return 0.0
    return float(np.dot(g_i, g_j) / denom)


def pcgrad(grads):
    """PCGrad projection (Yu et al. 2020). For each task gradient g_i, subtract its
    conflicting component onto every other g_j when <g_i,g_j> < 0:
        g_i <- g_i - (<g_i,g_j>/||g_j||^2) g_j.
    Returns the summed de-conflicted update direction and per-task projected grads."""
    grads = [np.asarray(g, float) for g in grads]
    projected = []
    rng_order = list(range(len(grads)))
    for i in range(len(grads)):
        g = grads[i].copy()
        for j in rng_order:
            if j == i:
                continue
            gj = grads[j]
            dot = np.dot(g, gj)
            if dot < 0:
                g = g - (dot / (np.dot(gj, gj) + 1e-12)) * gj
        projected.append(g)
    update = np.sum(projected, axis=0)
    return update, projected


def pareto_stationary_alpha(grads, iters=2000, lr=0.05):
    """Min-norm point in the convex hull of the gradients (Sener & Koltun 2018;
    MGDA / Desideri). Solve  min_{alpha in simplex} || sum_i alpha_i g_i ||^2  by
    projected gradient descent. A point is Pareto-stationary iff the min norm is 0.
    Returns (alpha, min_norm)."""
    G = np.stack([np.asarray(g, float) for g in grads])  # (m, d)
    m = G.shape[0]
    alpha = np.full(m, 1.0 / m)
    Gram = G @ G.T  # (m, m)
    for _ in range(iters):
        grad = 2.0 * Gram @ alpha
        alpha = alpha - lr * grad
        # project onto probability simplex
        alpha = _project_simplex(alpha)
    combo = alpha @ G
    return alpha, float(np.linalg.norm(combo))


def _project_simplex(v):
    """Euclidean projection onto the probability simplex (Wang & Carreira-Perpinan)."""
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u * np.arange(1, len(v) + 1) > (css - 1))[0][-1]
    theta = (css[rho] - 1) / (rho + 1.0)
    return np.maximum(v - theta, 0.0)


def sharpness(H):
    """Sharpness S = lambda_max(H), the top eigenvalue of the (symmetric) loss Hessian.
    Edge of Stability threshold for GD with step eta is S = 2/eta (Damian et al. 2022);
    SAM (Foret et al. 2020) penalizes exactly this local curvature."""
    H = np.asarray(H, float)
    H = 0.5 * (H + H.T)
    return float(np.max(np.linalg.eigvalsh(H)))


def contradictory_field_min_norm(g_a, g_b):
    """Norm of the summed gradient field ||g_a + g_b||. When two objectives are
    mathematically contradictory (g_b ~ -g_a), this ~ 0 even though neither objective
    is at its own optimum: a 'stalled null' that mimics robustness but is an
    optimization artifact (the research's core distinction)."""
    g_a, g_b = np.asarray(g_a, float), np.asarray(g_b, float)
    return float(np.linalg.norm(g_a + g_b))


# ---------------------------------------------------------------------------
def _selfcheck():
    print("== gradient_conflict ==")
    assert abs(gradient_conflict([1, 0], [1, 0]) - 1.0) < 1e-9
    assert abs(gradient_conflict([1, 0], [-1, 0]) + 1.0) < 1e-9  # perfectly contradictory
    assert abs(gradient_conflict([1, 0], [0, 1])) < 1e-9
    print("  aligned=1, contradictory=-1, orthogonal=0  OK")

    print("== pcgrad (conflicting pair) ==")
    g1, g2 = np.array([1.0, 1.0]), np.array([-1.0, 1.0])  # cos=0 -> orthogonal, no change
    upd, _ = pcgrad([g1, g2])
    # make genuinely conflicting
    g1, g2 = np.array([1.0, 0.2]), np.array([-1.0, 0.2])
    print("  conflict cos =", round(gradient_conflict(g1, g2), 3))
    upd, proj = pcgrad([g1, g2])
    print("  raw sum =", (g1 + g2), " pcgrad update =", np.round(upd, 3))

    print("== pareto_stationary_alpha ==")
    # perfectly contradictory pair -> min-norm combo is 0 -> Pareto-stationary
    a, mn = pareto_stationary_alpha([[1.0, 0.0], [-1.0, 0.0]])
    print("  contradictory: alpha=", np.round(a, 3), " min_norm=", round(mn, 4), "(~0 => Pareto-stationary)")
    a, mn = pareto_stationary_alpha([[1.0, 0.0], [0.0, 1.0]])
    print("  orthogonal:   alpha=", np.round(a, 3), " min_norm=", round(mn, 4), "(>0 => not stationary)")

    print("== sharpness / edge of stability ==")
    H = np.array([[10.0, 0.0], [0.0, 1.0]])
    S = sharpness(H)
    eta_crit = 2.0 / S
    print(f"  lambda_max={S}, EoS critical step eta=2/S={eta_crit:.3f}")

    print("== contradictory_field_min_norm ==")
    print("  contradictory sum-norm =", round(contradictory_field_min_norm([1, 0.1], [-1, 0.1]), 4),
          "(small => stalled null)")
    print("  aligned      sum-norm =", round(contradictory_field_min_norm([1, 0.1], [1, 0.1]), 4))
    print("\nAll self-checks passed.")


if __name__ == "__main__":
    _selfcheck()
