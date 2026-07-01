#!/usr/bin/env python3
"""Download curated papers to papers/ with descriptive names."""
import requests, time, os, sys

PAPERS = {
    # loss landscape geometry (foundational)
    "1712.09913": "Li2017_visualizing_loss_landscape",
    "1802.10026": "Garipov2018_mode_connectivity_fast_ensembling",
    "1912.05671": "Frankle2019_linear_mode_connectivity_lottery",
    "1609.04836": "Keskar2016_largebatch_sharp_minima_generalization",
    "1412.6544":  "Goodfellow2014_qualitative_nn_optimization",
    # sharpness / flat minima / edge of stability
    "2010.01412": "Foret2020_sharpness_aware_minimization",
    "2209.15594": "Damian2022_self_stabilization_edge_of_stability",
    # gradient conflict / multi-objective
    "2001.06782": "Yu2020_gradient_surgery_PCGrad",
    "2110.14048": "Liu2021_conflict_averse_gradient_CAGrad",
    "1810.04650": "Sener2018_mtl_as_multiobjective_MGDA",
    # contradictory objectives / adversarial landscape
    "2103.01400": "Kanai2021_smoothness_adversarial_training",
    # emergent misalignment / safety fine-tuning robustness
    "2502.17424": "Betley2025_emergent_misalignment",
    "2406.05946": "Qi2024_safety_more_than_few_tokens_deep",
    "2310.03693": "Qi2023_finetuning_compromises_safety",
    "2506.04679": "Milliere2026_normative_conflicts_shallow_alignment",
    "2512.12066": "Larsen2025_instability_of_safety_seeds_temperature",
    # basin structure / weight averaging
    "2203.05482": "Wortsman2022_model_soups",
    # math foundation survey
    "2105.04026": "Berner2021_modern_mathematics_of_deep_learning",
}

os.makedirs("papers", exist_ok=True)
ok, fail = [], []
for aid, name in PAPERS.items():
    path = f"papers/{aid}_{name}.pdf"
    if os.path.exists(path) and os.path.getsize(path) > 20000:
        print(f"SKIP (exists) {path}"); ok.append(aid); continue
    url = f"https://arxiv.org/pdf/{aid}.pdf"
    try:
        r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0 research"})
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
        sz = os.path.getsize(path)
        if sz < 20000:
            print(f"WARN small file {path} ({sz} bytes)"); fail.append(aid)
        else:
            print(f"OK {path} ({sz//1024} KB)"); ok.append(aid)
    except Exception as e:
        print(f"FAIL {aid}: {e}"); fail.append(aid)
    time.sleep(2)

print(f"\nDownloaded {len(ok)}/{len(PAPERS)}; failed: {fail}")
