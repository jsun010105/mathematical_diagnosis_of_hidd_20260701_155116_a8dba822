#!/usr/bin/env python3
"""Search arXiv across multiple queries, dedup, and print compact results."""
import arxiv, json, sys, time

QUERIES = {
    "loss_landscape_geometry": "loss landscape geometry sharpness flatness neural network Hessian",
    "mode_connectivity": "mode connectivity loss landscape minima neural network",
    "gradient_conflict_multitask": "conflicting gradients multi-task learning gradient surgery PCGrad",
    "multi_objective_optimization": "multi-objective optimization Pareto gradient descent deep learning",
    "sharpness_aware_minimization": "sharpness-aware minimization SAM generalization theory",
    "edge_of_stability": "edge of stability gradient descent training dynamics convergence",
    "emergent_misalignment": "emergent misalignment large language model fine-tuning",
    "safety_finetuning_robustness": "safety fine-tuning robustness alignment large language model jailbreak",
    "convergence_nonconvex": "convergence analysis nonconvex stochastic gradient descent saddle point",
    "gradient_dynamics_llm": "gradient dynamics training large language model optimization theory",
    "null_results_ml": "null results negative results reproducibility machine learning significance",
    "contradictory_objectives": "contradictory objectives conflicting loss functions adversarial training",
    "shallow_alignment": "shallow safety alignment large language model refusal",
}

def search(q, maxr=8):
    client = arxiv.Client(page_size=20, delay_seconds=3, num_retries=3)
    s = arxiv.Search(query=q, max_results=maxr, sort_by=arxiv.SortCriterion.Relevance)
    out = []
    for r in client.results(s):
        out.append({
            "id": r.get_short_id(),
            "title": r.title.strip().replace("\n", " "),
            "authors": [a.name for a in r.authors][:4],
            "year": r.published.year,
            "cats": r.categories,
            "pdf": r.pdf_url,
            "summary": r.summary.strip().replace("\n", " ")[:600],
        })
    return out

def main():
    results = {}
    for key, q in QUERIES.items():
        sys.stderr.write(f"Searching: {key}\n"); sys.stderr.flush()
        try:
            results[key] = search(q)
        except Exception as e:
            sys.stderr.write(f"  ERROR {key}: {e}\n")
            results[key] = []
        time.sleep(1)
    with open("code/arxiv_results.json", "w") as f:
        json.dump(results, f, indent=2)
    for key, papers in results.items():
        print(f"\n===== {key} =====")
        for p in papers:
            print(f"[{p['id']}] ({p['year']}) {p['title']}")
            print(f"    cats={','.join(p['cats'][:3])} | {p['authors']}")
            print(f"    {p['summary'][:280]}")

if __name__ == "__main__":
    main()
