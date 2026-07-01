#!/usr/bin/env python3
"""
Computational verification for the Spectral Diagnosis theory of contradictory-objective
misalignment nulls. Verifies:

  E1  Theorem 3  -- contradiction phase transition: H_a - r H_b >= 0  <=>  r <= mu_min(H_a,H_b)
  E2  Theorem 2  -- cos(phi) = -1 holds at BOTH a genuine minimum and an unstable saddle,
                    so gradient conflict alone cannot classify a null; the Hessian spectrum can.
  E4  Theorem 5  -- closed-form linear-interpolation barrier f = (1/8) d^T H d for shared-H
                    quadratics, and its sign flip (negative "barrier" = valley) at a saddle.

All algebraic identities are checked over many random seeds to machine tolerance.
Run:  python src/spectral_diagnosis.py
Outputs: results/spectral_diagnosis.json  (+ console summary)
"""
import json
import os
import numpy as np
from numpy.linalg import eigvalsh, cholesky, inv

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)
RNG = np.random.default_rng(42)


def random_spd(d, cond_max=30.0, rng=RNG):
    """Random symmetric positive-definite d x d matrix with bounded condition number."""
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    eig = rng.uniform(1.0, cond_max, size=d)
    return (Q * eig) @ Q.T


def generalized_eigs(H_a, H_b):
    """Generalized eigenvalues mu of pencil (H_a, H_b), H_b >= 0:  det(H_a - mu H_b) = 0.
    Computed as eig( H_b^{-1/2} H_a H_b^{-1/2} ), which is symmetric so eigenvalues are real."""
    Lb = cholesky(H_b)              # H_b = Lb Lb^T
    Lb_inv = inv(Lb)
    M = Lb_inv @ H_a @ Lb_inv.T     # congruent to the pencil; symmetric
    return np.sort(eigvalsh(M))


def is_psd(M, tol=1e-9):
    return eigvalsh(0.5 * (M + M.T)).min() >= -tol


# ---------------------------------------------------------------------------
# E1: contradiction phase transition (Theorem 3)
# ---------------------------------------------------------------------------
def e1_phase_transition(trials=500, d=6):
    """Verify: for H_a,H_b >0, (H_a - r H_b) is PSD  iff  r <= mu_min, and PD iff r < mu_min.
    We check the threshold predicted by the smallest generalized eigenvalue is exact."""
    max_err = 0.0
    fails = 0
    for _ in range(trials):
        H_a = random_spd(d)
        H_b = random_spd(d)
        mus = generalized_eigs(H_a, H_b)
        mu_min = mus[0]
        # Just below and just above the predicted threshold:
        r_below = mu_min * (1 - 1e-4)
        r_above = mu_min * (1 + 1e-4)
        psd_below = is_psd(H_a - r_below * H_b)
        psd_above = is_psd(H_a - r_above * H_b)
        # Prediction: PSD below threshold, NOT PSD above.
        if not (psd_below and not psd_above):
            fails += 1
        # The smallest eigenvalue of (H_a - mu_min H_b) should be ~0 (threshold is exact):
        lam_at_threshold = eigvalsh(H_a - mu_min * H_b).min()
        max_err = max(max_err, abs(lam_at_threshold))
    return {
        "trials": trials, "dim": d, "failures": fails,
        "max_|lambda_min(H_a - mu_min H_b)|": max_err,
        "pass": fails == 0 and max_err < 1e-8,
    }


# ---------------------------------------------------------------------------
# E2: cos(phi) = -1 does NOT distinguish a minimum from a saddle (Theorem 2)
# ---------------------------------------------------------------------------
def build_two_objective_quadratics(H_a, H_b, a, b, w_a, w_b):
    """L = w_a * 1/2 (x-a)^T H_a (x-a)  +  w_b * 1/2 (x-b)^T H_b (x-b).
    Returns callables for grads g_a,g_b and combined Hessian."""
    def g_a(x): return H_a @ (x - a)
    def g_b(x): return H_b @ (x - b)
    def grad(x): return w_a * g_a(x) + w_b * g_b(x)
    H = w_a * H_a + w_b * H_b
    # critical point of the ADDITIVE combined loss:
    x_star = np.linalg.solve(H, w_a * H_a @ a + w_b * H_b @ b)
    return g_a, g_b, grad, H, x_star


def e2_cosphi_nondiagnostic(d=5):
    """Construct a genuine minimum and an unstable saddle, both with cos(phi)=-1 between the
    two per-objective gradients, and show the spectrum separates them while cos(phi) does not.
    Additive (both minimized) case -> minimum;  signed (contradictory) case -> saddle."""
    H_a = random_spd(d)
    H_b = random_spd(d)
    a = RNG.standard_normal(d)
    b = RNG.standard_normal(d)

    # (A) genuine joint minimum of L = 1/2||.||_{H_a} + 1/2||.||_{H_b}
    g_a, g_b, grad, H_min, x_star = build_two_objective_quadratics(H_a, H_b, a, b, 1.0, 1.0)
    ga, gb = g_a(x_star), g_b(x_star)
    cos_min = float(ga @ gb / (np.linalg.norm(ga) * np.linalg.norm(gb) + 1e-30))
    spec_min = eigvalsh(H_min)

    # (B) contradictory signed loss L = w_a L_a - w_b L_b, choose r > mu_min => indefinite H.
    mus = generalized_eigs(H_a, H_b)
    r = mus[0] * 1.5  # above threshold -> saddle guaranteed by Theorem 3
    w_a, w_b = 1.0, r
    H_saddle = w_a * H_a - w_b * H_b
    # critical point of signed loss:  w_a H_a (x-a) - w_b H_b (x-b) = 0
    x_star_s = np.linalg.solve(w_a * H_a - w_b * H_b, w_a * H_a @ a - w_b * H_b @ b)
    ga_s = H_a @ (x_star_s - a)
    gb_s = -H_b @ (x_star_s - b)         # gradient of (-L_b) is -H_b(x-b)
    # at the critical point w_a ga_s + w_b gb_s = 0, so ga_s and gb_s are anti-parallel:
    cos_saddle = float(ga_s @ gb_s / (np.linalg.norm(ga_s) * np.linalg.norm(gb_s) + 1e-30))
    spec_saddle = eigvalsh(H_saddle)

    return {
        "cos_phi_at_minimum": cos_min,
        "cos_phi_at_saddle": cos_saddle,
        "cos_phi_indistinguishable": abs(cos_min - (-1)) < 1e-6 and abs(cos_saddle - (-1)) < 1e-6,
        "spectrum_min_lambda_min": float(spec_min.min()),
        "spectrum_saddle_lambda_min": float(spec_saddle.min()),
        "minimum_is_PD": bool(spec_min.min() > 0),
        "saddle_is_indefinite": bool(spec_saddle.min() < 0 < spec_saddle.max()),
        "contradiction_ratio_r": r, "mu_min": float(mus[0]),
        "pass": (abs(cos_min + 1) < 1e-6 and abs(cos_saddle + 1) < 1e-6
                 and spec_min.min() > 0 and spec_saddle.min() < 0),
    }


# ---------------------------------------------------------------------------
# E4: closed-form barrier f = 1/8 d^T H d  (Theorem 5)
# ---------------------------------------------------------------------------
def e4_barrier(trials=300, d=6):
    """The correct interpolation barrier is the CHORD-relative deviation
        Delta(alpha) = L(theta_alpha) - [(1-alpha)L(theta1) + alpha L(theta2)]
                     = -1/2 alpha(1-alpha) d^T H d,     d = theta1 - theta2,
    for a quadratic with Hessian H (proved symbolically; see Theorem 5). Its extremum is at
    the midpoint alpha=1/2 with value -1/8 d^T H d. Sign meaning:
      d^T H d > 0 (positive curvature along d)  => Delta < 0: loss dips BELOW the chord, no
                 barrier, endpoints in one convex basin (linearly mode connected).
      d^T H d < 0 (negative curvature along d)  => Delta > 0: a genuine BARRIER bump above the
                 chord => endpoints separated by a ridge (distinct basins / artifact).
    We verify the closed form to machine precision and confirm the sign flip."""
    max_err = 0.0
    barrier_sign_correct = True
    for _ in range(trials):
        H = random_spd(d)
        c = RNG.standard_normal(d)
        t1 = c + RNG.standard_normal(d)
        t2 = c + RNG.standard_normal(d)
        d_vec = t1 - t2

        def L(x, Hm=H): return 0.5 * (x - c) @ Hm @ (x - c)
        alphas = np.linspace(0, 1, 2001)
        chord = np.array([(1 - a) * L(t1) + a * L(t2) for a in alphas])
        vals = np.array([L((1 - a) * t1 + a * t2) for a in alphas])
        dev_numeric = vals - chord
        dev_closed = np.array([-0.5 * a * (1 - a) * (d_vec @ H @ d_vec) for a in alphas])
        max_err = max(max_err, np.max(np.abs(dev_numeric - dev_closed)))

        # PD case: deviation must be <= 0 everywhere (below chord, no barrier)
        if dev_numeric.max() > 1e-9:
            barrier_sign_correct = False

        # indefinite case: negative curvature along the bottom eigenvector => positive barrier
        evals, evecs = np.linalg.eigh(H)
        Hn_evals = evals.copy(); Hn_evals[0] = -abs(evals[0])
        Hn = (evecs * Hn_evals) @ evecs.T
        d_neg = evecs[:, 0]
        mid_dev_neg = -0.5 * 0.25 * (d_neg @ Hn @ d_neg)   # Delta(1/2) = -1/8 d^T Hn d
        if mid_dev_neg <= 0:
            barrier_sign_correct = False
    return {
        "trials": trials, "dim": d,
        "max_|Delta_numeric - Delta_closed|": max_err,
        "sign_convention_holds (PD->valley, indef->barrier)": barrier_sign_correct,
        "pass": max_err < 1e-6 and barrier_sign_correct,
    }


def main():
    out = {
        "E1_phase_transition": e1_phase_transition(),
        "E2_cosphi_nondiagnostic": e2_cosphi_nondiagnostic(),
        "E4_barrier_closed_form": e4_barrier(),
    }
    path = os.path.join(RESULTS, "spectral_diagnosis.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o))

    print("=" * 72)
    print("SPECTRAL DIAGNOSIS — verification summary")
    print("=" * 72)
    for k, v in out.items():
        print(f"\n[{k}]  pass={v.get('pass')}")
        for kk, vv in v.items():
            if kk == "pass":
                continue
            print(f"    {kk}: {vv}")
    all_pass = all(v.get("pass") for v in out.values())
    print("\n" + "=" * 72)
    print(f"ALL CHECKS PASS: {all_pass}")
    print(f"written -> {os.path.relpath(path)}")
    return all_pass


if __name__ == "__main__":
    main()
