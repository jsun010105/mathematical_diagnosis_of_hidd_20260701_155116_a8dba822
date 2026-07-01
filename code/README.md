# Computational Tools

Isolated environment (uv venv + `pyproject.toml`), Python 3.12. Activate with
`source .venv/bin/activate`.

## Installed packages
| Package | Purpose |
|---------|---------|
| numpy, scipy | numerical linear algebra, Hessian eigenvalues, optimization |
| sympy | symbolic verification of gradient/Hessian identities |
| matplotlib | loss-landscape / trajectory visualization |
| arxiv, requests, httpx | literature search & PDF download |
| pypdf | PDF chunking for deep reading |

## Scripts

### `math_toolkit.py`
Verifiable primitives operationalizing the diagnostic quantities from the literature
review. Run `python code/math_toolkit.py` for self-checks. Functions:
- `gradient_conflict(g_i, g_j)` — cosine similarity; conflicting iff `< 0` (Yu et al. 2020).
- `pcgrad(grads)` — PCGrad conflict-removal projection (Yu et al. 2020).
- `pareto_stationary_alpha(grads)` — min-norm convex combination on the simplex;
  min-norm `= 0` ⟺ Pareto-stationary (Sener & Koltun 2018 / MGDA).
- `sharpness(H)` — `λ_max(H)`; edge-of-stability threshold `2/η` (Damian et al. 2022;
  penalized by SAM, Foret et al. 2020).
- `contradictory_field_min_norm(g_a, g_b)` — `‖g_a + g_b‖`; near-zero signals a
  "stalled null" from contradictory objectives (the research's core distinction).

### `arxiv_search.py`
Multi-query arXiv search used to build the literature corpus. Output cached in
`code/arxiv_results.json`.

### `download_papers.py`
Downloads the curated 18-paper corpus to `papers/` with descriptive filenames.

## Notes for the proof-construction phase
These primitives let you numerically sanity-check analytic claims about
gradient conflict, Pareto stationarity, and Hessian sharpness before/while proving
them. `sympy` is available for symbolic Hessian derivations of toy contradictory-objective
losses (e.g. `L(w) = a·f(w) − b·f(w)` families).
