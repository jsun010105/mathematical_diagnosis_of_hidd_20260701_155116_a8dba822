#!/usr/bin/env python3
"""
E3 -- Escape / stability dynamics of a null under gradient descent (Theorem 4).

Near a critical point theta*, GD linearizes to  delta_{t+1} = (I - eta H) delta_t, where
delta = theta - theta* and H = Hessian at theta*. Eigen-decomposing H, each mode k evolves as
    delta_k(t) = (1 - eta lambda_k)^t delta_k(0).
Classification by the multiplier m_k = 1 - eta lambda_k:
    |m_k| < 1  (0 < lambda_k < 2/eta)  -> contracts   : STABLE   (robust-null mode)
    m_k > 1    (lambda_k < 0, saddle)  -> grows monotonically : ARTIFACT (saddle escape)
    m_k = 0/small already covered; lambda_k = 0 -> m_k = 1: neutral drift (degenerate)
    m_k <= -1  (lambda_k >= 2/eta)     -> grows with sign flips : EDGE OF STABILITY (period-2)

We simulate four canonical nulls and confirm the predicted behavior + escape rate.
Continuous-time (gradient flow) escape rate along a negative mode is exp(|lambda_min| t).

Outputs: results/dynamics.json, figures/dynamics_escape.png
"""
import json
import os
import numpy as np

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
FIGS = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)
RNG = np.random.default_rng(7)


def gd_trajectory(H, theta_star, theta0, eta, steps):
    """Exact GD on the quadratic L(x)=1/2 (x-theta*)^T H (x-theta*): grad = H(x-theta*)."""
    x = theta0.copy()
    traj = [x.copy()]
    for _ in range(steps):
        x = x - eta * (H @ (x - theta_star))
        traj.append(x.copy())
    return np.array(traj)


def behavior_shift(traj, theta_star, b_dir):
    """Behavioral functional B(theta) = b_dir . (theta - theta*) (linearization of any smooth B).
    Returns |Delta B| over the trajectory."""
    return np.abs((traj - theta_star) @ b_dir)


def main():
    d = 4
    eta = 0.1
    steps = 120
    theta_star = np.zeros(d)
    b_dir = RNG.standard_normal(d); b_dir /= np.linalg.norm(b_dir)

    # Four canonical Hessians (diagonal for transparency); note stability edge is 2/eta = 20.
    cases = {
        "robust_min":   np.diag([2.0, 5.0, 8.0, 12.0]),    # all in (0, 2/eta)=(0,20): stable
        "saddle":       np.diag([-3.0, 5.0, 8.0, 12.0]),   # one negative: artifact escape
        "degenerate":   np.diag([0.0, 5.0, 8.0, 12.0]),    # zero mode: neutral drift
        "edge_of_stab": np.diag([2.0, 5.0, 8.0, 25.0]),    # lambda_max=25 > 20: EOS oscillation
    }

    eps = 1e-3
    # a GENERIC perturbation exciting ALL eigen-modes (fixed unit vector, same for all cases),
    # so the dynamically dominant mode governs the asymptotics.
    u = RNG.standard_normal(d); u /= np.linalg.norm(u)
    summary = {}
    trajectories = {}
    osc = {}
    for name, H in cases.items():
        evals, evecs = np.linalg.eigh(H)
        theta0 = theta_star + eps * u
        traj = gd_trajectory(H, theta_star, theta0, eta, steps)
        dist = np.linalg.norm(traj - theta_star, axis=1)
        dB = behavior_shift(traj, theta_star, b_dir)
        multipliers = 1 - eta * evals
        lam_min = float(evals.min()); lam_max = float(evals.max())
        # oscillation detector: project onto the DOMINANT (escaping) mode = max|multiplier|,
        # and count sign changes. A saddle escapes monotonically (mult>1); an EOS mode
        # (mult<=-1) escapes while flipping sign every step (period-2).
        dom_idx = int(np.argmax(np.abs(multipliers)))
        dom_mode = evecs[:, dom_idx]
        proj = (traj - theta_star) @ dom_mode
        sel = proj[np.abs(proj) > 1e-30]
        sign_changes = int(np.sum(np.abs(np.diff(np.sign(sel))) > 0))
        osc[name] = sign_changes
        # classification
        if lam_min < -1e-9:
            label = "ARTIFACT (saddle escape)"
        elif abs(lam_min) <= 1e-9:
            label = "ARTIFACT (degenerate/neutral drift)"
        elif lam_max >= 2 / eta - 1e-9:
            label = "ARTIFACT (edge of stability)"
        else:
            label = "ROBUST (stable null)"
        trajectories[name] = dist
        summary[name] = {
            "eigenvalues": [float(x) for x in evals],
            "multipliers_1_minus_eta_lambda": [float(x) for x in multipliers],
            "max_|multiplier|": float(np.max(np.abs(multipliers))),
            "final_distance/eps": float(dist[-1] / eps),
            "final_|dB|/eps": float(dB[-1] / eps),
            "monotone_growth": bool(dist[-1] > 10 * dist[0]) and label.startswith("ARTIFACT"),
            "classification": label,
            "stability_edge_2_over_eta": 2 / eta,
        }
        # analytic escape multiplier check for the worst mode:
        worst = np.max(np.abs(multipliers))
        predicted_final = eps * worst ** steps if worst > 1 else eps * worst ** steps
        summary[name]["predicted_worst_mode_final_dist"] = float(predicted_final)
        summary[name]["top_mode_sign_changes"] = osc[name]

    # verify robust contracts, others grow; degenerate persists (neither vanishes nor explodes);
    # EOS grows AND oscillates (many sign changes of the top mode).
    checks = {
        "robust_contracts": trajectories["robust_min"][-1] < 0.01 * trajectories["robust_min"][0],
        "saddle_escapes_monotone": (trajectories["saddle"][-1] > 100 * trajectories["saddle"][0]
                                    and osc["saddle"] <= 1),
        "degenerate_persists": 0.05 < (trajectories["degenerate"][-1] /
                                       trajectories["degenerate"][0]) < 20,
        "eos_grows_and_oscillates": (trajectories["edge_of_stab"][-1] >
                                     100 * trajectories["edge_of_stab"][0] and osc["edge_of_stab"] > 10),
    }
    summary["_checks"] = {k: bool(v) for k, v in checks.items()}
    summary["_all_pass"] = bool(all(checks.values()))

    with open(os.path.join(RESULTS, "dynamics.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=lambda o: bool(o) if isinstance(o, __import__("numpy").bool_) else float(o))

    # figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, dist in trajectories.items():
            ax.semilogy(dist / dist[0], label=f"{name}", lw=2)
        ax.axhline(1.0, color="k", ls=":", lw=1)
        ax.set_xlabel("GD step $t$")
        ax.set_ylabel(r"$\|\theta_t-\theta^*\| / \|\theta_0-\theta^*\|$ (log)")
        ax.set_title(r"Escape dynamics of a null (generic $\varepsilon$ perturbation), $\eta=0.1$, $2/\eta=20$")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, "dynamics_escape.png"), dpi=130)
        print("figure -> figures/dynamics_escape.png")
    except Exception as e:
        print("plotting skipped:", e)

    print("=" * 72)
    print("DYNAMICS (E3) — classification of four canonical nulls (eta=0.1, 2/eta=20)")
    print("=" * 72)
    for name in cases:
        s = summary[name]
        print(f"\n[{name}] {s['classification']}")
        print(f"    eigenvalues     : {np.round(s['eigenvalues'],3)}")
        print(f"    max|multiplier| : {s['max_|multiplier|']:.4f}")
        print(f"    final dist/eps  : {s['final_distance/eps']:.4e}")
    print("\nchecks:", summary["_checks"], "ALL PASS:", summary["_all_pass"])
    return summary["_all_pass"]


if __name__ == "__main__":
    main()
