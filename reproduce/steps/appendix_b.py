"""Appendix B (Table appx-fusion-metrics): NCC accuracy, silhouette and ARI per modality and fusion on the year-masked
text, with ``scripts/eval_v2/appendix_v2.py`` and ``scripts/analysis/appendix_bc.py`` (seed 0).

The late fusions (uniform, image-weighted, nested CV) standardise each modality's cosine-similarity matrix over the
target's pool before they combine them (``FUSION_NORM``); the two fixed-weight late rows report the NCC accuracy only,
since silhouette and ARI need one embedding space."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Dict

import numpy as np

from reproduce.package import GRAPH, Package

SEED = 0
FUSION_NORM = "zscore"


def run(pkg: Package, out_dir: Path, modes: set) -> Dict:
    from scripts.analysis import appendix_bc as abc
    from scripts.analysis import lift_table as lt
    from scripts.eval_v2 import appendix_v2 as av

    random.seed(SEED)
    np.random.seed(SEED)
    table_ids, cols = lt.load_table(pkg.path("evaluation/analysis_inputs_v2/seed_movie_embeddings.parquet"))
    labels = abc.load_labels(pkg.path(GRAPH), pkg.path("evaluation/movies/labels/language_labels.csv"), table_ids)
    metrics = dict(abc.compute(table_ids, av.masked_columns(cols), labels, SEED, FUSION_NORM)["metrics"])
    values: Dict = {}
    for row in (r for r in av.ROWS if r != av.RELEASED_CAPTION):
        for target in av.TARGETS:
            m = metrics[row][target]
            k = f"appx-fusion-metrics/{row}/{target}/"
            values[k + "n"] = m.get("n")
            values[k + "ncc_acc"] = 100 * m["ncc_acc"]
            if "ncc_acc_std" in m:
                values[k + "ncc_acc_std"] = 100 * m["ncc_acc_std"]
            if "silhouette_cosine" in m:
                values[k + "silhouette"] = m["silhouette_cosine"]
            if "ari_kmeans" in m:
                values[k + "ari"] = m["ari_kmeans"]
            values[f"appx-fusion-metrics/uniform/{target}/ncc_acc"] = 100 * m["ncc_baseline"]
    return values
