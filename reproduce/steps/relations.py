"""Section 7: relation retrieval per modality (W11 Part B), with ``scripts/w11/relation_retrieval.py`` (seed 0).

For each of the 16 relations of the seed movies, every pool movie with a relevant movie is a query, and the other
351 pool movies are ranked by similarity in each modality (text, image, video, audio of
``evaluation/analysis_inputs_v2/seed_movie_embeddings.parquet``), by the uniform fusion of the standardised
similarity matrices and by the learned fusion (simplex weights, step 0.25, 10 x 5-fold CV). Recomputed from the graph,
the embedding table and the pool of the package: MAP and nDCG@10 per modality, every fused subset, the paired
differences, the chance MAP, the relation counts and the sensitivity of the soundtrack relations. The bootstrap
intervals are compared only in the full run.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple

from reproduce.package import GRAPH, Package

SEED = 0
INTS = ("n_queries", "n_objects", "n_shared_objects", "n_relevant_pairs", "removed_pairs", "n_queries_all",
        "n_queries_without")
CHECKS = ("no_self_ranking", "relevance_symmetric", "single_raw_equals_standardised",
          "one_modality_learned_equals_single", "country_objects_are_wikidata")


def _kind(col: str) -> Tuple[str, str]:
    """``(kind, requires)`` of a numeric column of the result CSVs."""
    if col in INTS:
        return "int", "quick"
    return "fixed", "bootstrap" if col.endswith(("_lo", "_hi")) or col in ("lo", "hi") else "quick"


def specs(single: Iterable[Mapping], fused: Iterable[Mapping], deltas: Iterable[Mapping],
          sens: Iterable[Mapping]) -> List[Tuple[str, object, str, str, str]]:
    """``(key, value, kind, requires, file)`` for the rows of ``relations_single.csv``, ``relations_fused.csv``,
    ``relations_deltas.csv`` and ``sensitivity_recordings.csv`` (as dicts; values as strings or numbers)."""
    out = []
    skip = {"relation", "in_paper_table", "note", "pairs", "second", "share_le_0", "subset", "n_modalities",
            "weighting", "comparison", "label"}
    for r in single:
        k = f"relations/{r['relation']}/"
        for col, v in r.items():
            if col in skip:
                continue
            kind = ("exact", "quick") if col == "best" else _kind(col)
            out.append((k + col, v, *kind, "relations_single.csv"))
    for r in fused:
        k = f"relations/{r['relation']}/{r['subset']}/"
        for col, v in r.items():
            if col not in skip and col != "n_queries":
                out.append((k + col, v, *_kind(col), "relations_fused.csv"))
    for r in deltas:
        k = f"relations-deltas/{r['relation']}/{r['weighting']}/{r['comparison']}/"
        for col in ("delta", "lo", "hi"):
            out.append((k + col, r[col], *_kind(col), "relations_deltas.csv"))
    for r in sens:
        k = f"relations-sensitivity/{r['relation']}/"
        for col, v in r.items():
            if col != "relation":
                out.append((k + col, v, *_kind(col), "sensitivity_recordings.csv"))
    return out


def check_values(checks: Mapping) -> Dict[str, bool]:
    out = {}
    for name in CHECKS:
        v = checks[name]
        if name == "no_self_ranking":
            ok = bool(v["ok"])
        elif name == "relevance_symmetric":
            ok = all(s for rel, s in v.items() if rel != "isSimilarTo")
        elif isinstance(v, Mapping):
            ok = all(all(x.values()) for x in v.values())
        else:
            ok = bool(v)
        out[f"relations/checks/{name}"] = ok
    return out


def run(pkg: Package, out_dir: Path, modes: set) -> Dict:
    from scripts.w11 import relation_retrieval as rr

    pool = rr.read_pool(pkg.path("evaluation/movies/pool.csv"))
    res = rr.compute(pkg.path(GRAPH), pkg.path("evaluation/analysis_inputs_v2/seed_movie_embeddings.parquet"), pool,
                     SEED)
    rows = [[dict(zip(head, r)) for r in res[key]] for head, key in (
        (rr.SINGLE_HEAD, "single_rows"), (rr.FUSED_HEAD, "fused_rows"), (rr.DELTAS_HEAD, "delta_rows"),
        (rr.SENS_HEAD, "sens_rows"))]
    values: Dict = {"relations/pool": len(pool)}
    values.update({key: v for key, v, *_ in specs(*rows)})
    values.update(check_values(res["checks"]))
    return values
