#!/usr/bin/env python3
"""W11 Part B: relation retrieval per modality (docs/handovers/HANDOVER_W11_standardised_fusion_and_relations.md).

For every relation of the seed movies (16: the movie's entity and categorical predicates, and those of its
soundtrack recordings and their compositions), how well does the similarity in each content modality recover the
pool movies that share an object of that relation, and does combining the modalities help?

- Pool: the 352 movies of the W3 movie pool (``results/w3/pool.csv``, ``target = pool``; identical to the package's
  ``evaluation/movies/pool.csv``).
- Modalities: ``text_avg_yearmasked`` (T), ``image`` (I), ``video`` (V), ``audio`` (A) of
  ``results/v12_merge/analysis_inputs_v2/seed_movie_embeddings.parquet``. No KG: RotatE is trained on the edges that
  define the relevance.
- Relevance: movie b is relevant to query a (a != b, both in the pool) if they share at least one object of the
  relation; ``isSimilarTo``: if the graph states ``<a> schema:isSimilarTo <b>`` (directed).
- Scores: cosine similarity, each modality's matrix standardised over the pool (``ep.standardise_similarity``);
  single modalities, uniform fusion (mean of the standardised matrices) of the 15 subsets, and learned fusion
  (simplex weights, step 0.25, chosen by 10 x 5-fold CV over the query movies on training-query MAP).
- Metrics: average precision per query (MAP over the queries with a relevant movie); nDCG@10 with gain = the number
  of shared objects; chance = MAP of 200 random score matrices; paired bootstrap over the query movies.

    python3 -m scripts.w11.relation_retrieval
"""
from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import logging
import platform
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.analysis import lift_table as lt  # noqa: E402

ep = lt.ep
log = logging.getLogger("relation_retrieval")

SCHEMA = "http://schema.org/"
WIKIDATA = "http://www.wikidata.org/entity/"
MODS = (("T", "text_avg_yearmasked"), ("I", "image"), ("V", "video"), ("A", "audio"))
LETTERS = tuple(m for m, _ in MODS)
NAMES = {"T": "text", "I": "image", "V": "video", "A": "audio"}
SUBSETS = tuple("+".join(c) for r in range(1, len(LETTERS) + 1) for c in itertools.combinations(LETTERS, r))
FULL = "+".join(LETTERS)
MIN_QUERIES = 100
WEIGHT_STEP = 0.25
CV_FOLDS, CV_REPEATS = 5, 10
N_BOOT = 1000
N_CHANCE = 200
NDCG_K = 10

# (relation, kind): kind fixes the object filter and how objects are derived (B2 of the handover).
RELATIONS: Tuple[Tuple[str, str], ...] = (
    ("isSimilarTo", "similar"),
    ("director", "iri"),
    ("creator", "iri"),
    ("productionCompany", "iri"),
    ("actor", "iri"),
    ("genre", "literal"),
    ("inLanguage", "literal"),
    ("contentRating", "literal"),
    ("keywords", "keywords"),
    ("countryOfOrigin", "iri"),
    ("datePublished", "decade"),
    ("audio/byArtist", "iri"),
    ("audio/producer", "iri"),
    ("audio/recordingOf/composer", "iri"),
    ("audio/recordingOf/lyricist", "iri"),
    ("audio/recordingOf/author", "iri"),
)
SOUNDTRACK = tuple(r for r, _ in RELATIONS if r.startswith("audio/"))
RECORDING_URL = "audio/url"
SELECTION_RULE = (
    "All predicates of a seed movie, or of its soundtrack recordings (`schema:audio`) and their compositions "
    "(`schema:audio / schema:recordingOf`), whose objects are entities or categorical values. Excluded: identifiers "
    "and media links (`url`, `image`, `trailer`, `thumbnail`, `subjectOf`, the recording `url`), names and free text "
    "(`name`, `alternateName`, `abstract`, `review`), and numeric or near-unique literals (`duration`, "
    "`productionBudget`, `aggregateRating`, `dateCreated`). `review` points to one blank node per review (never "
    "shared) and `audio` / `recordingOf` are the paths to the soundtrack predicates. No other predicate of the pool "
    "movies, their recordings or their compositions meets the rule.")

# Claude's pilot (_pilot_modality_tasks/p9.py, p11.py; MAP in %): queries, T, I, V, A, all four (learned).
REFERENCE = {
    "isSimilarTo": (336, 24.3, 29.1, 11.2, 9.3, 31.9),
    "director": (209, 26.5, 26.1, 9.3, 10.5, 30.2),
    "creator": (197, 32.4, 32.5, 11.5, 10.9, 36.4),
    "actor": (333, 17.4, 21.0, 9.0, 8.6, 22.2),
    "productionCompany": (300, 17.6, 20.7, 13.4, 10.0, 20.8),
    "genre": (352, 82.9, 79.9, 76.9, 73.2, 83.3),
    "inLanguage": (351, 88.0, 88.5, 85.8, 86.7, 89.2),
    "countryOfOrigin": (346, 58.1, 61.9, 50.2, 54.1, 63.4),
    "contentRating": (345, 44.1, 46.2, 39.5, 36.4, 46.9),
    "keywords": (327, 18.5, 12.8, 8.3, 5.8, 19.1),
    "datePublished": (352, 28.4, 44.2, 29.8, 28.9, 44.2),
    "audio/byArtist": (250, 11.7, 12.6, 5.8, 14.4, 16.3),
    "audio/recordingOf/composer": (126, 15.8, 14.1, 9.5, 10.8, 17.2),
    "audio/recordingOf/author": (259, 9.7, 10.5, 6.9, 14.2, 14.7),
}

_TITLE_RE = re.compile(r"^https://www\.imdb\.com/title/(tt\d+)/$")


def movie_iri(tt: str) -> str:
    return f"https://www.imdb.com/title/{tt}/"


# ---------------------------------------------------------------------------
# Relations from the graph
# ---------------------------------------------------------------------------

def load_store(kg: Path):
    import pyoxigraph as ox

    store = ox.Store()
    opener = gzip.open if kg.suffix == ".gz" else open
    with opener(kg, "rb") as fh:
        store.bulk_load(fh, ox.RdfFormat.TURTLE)
    return store


def query_objects(store, pool: Sequence[str], path: str, term: str) -> Dict[str, List[str]]:
    """``tt -> [object value]`` for the pool movies along the schema.org property path ``path`` (``a/b``), objects
    restricted to IRIs (``term = "iri"``) or literals (``"literal"``)."""
    values = " ".join(f"<{movie_iri(t)}>" for t in pool)
    p = "/".join(f"<{SCHEMA}{x}>" for x in path.split("/"))
    filt = {"iri": "isIRI", "literal": "isLiteral"}[term]
    q = f"SELECT ?m ?o WHERE {{ VALUES ?m {{ {values} }} ?m {p} ?o . FILTER({filt}(?o)) }}"
    out: Dict[str, List[str]] = defaultdict(list)
    for r in store.query(q):
        out[_TITLE_RE.match(r["m"].value).group(1)].append(r["o"].value)
    return dict(out)


def keyword_set(values: Sequence[str]) -> Set[str]:
    """The comma-separated ``schema:keywords`` literals, split, trimmed and lower-cased (empty items dropped)."""
    return {k.strip().lower() for v in values for k in v.split(",")} - {""}


def decade_objects(dates: Dict[str, List[str]], pool: Sequence[str]) -> Dict[str, Set[str]]:
    """The decade label of the lift table: ``ep.load_movie_labels``' rule (first sorted ``datePublished`` value, its
    year, ``<year // 10 * 10>s``) through ``ep.decade_labels``."""
    labels = {}
    for tt, vals in dates.items():
        first = sorted(vals)[0]
        if first[:4].isdigit():
            labels[tt] = {"decade": f"{(int(first[:4]) // 10) * 10}s"}
    keep, y = ep.decade_labels(list(pool), labels)
    return {tt: {d} for tt, d in zip(np.asarray(pool)[keep], y)}


def relation_objects(store, pool: Sequence[str]) -> Tuple[Dict[str, Dict[str, Set[str]]], Dict[str, Set[str]]]:
    """Objects per relation and pool movie, and the recording URLs per pool movie (sensitivity)."""
    pool_set = set(pool)
    out: Dict[str, Dict[str, Set[str]]] = {}
    for rel, kind in RELATIONS:
        if kind == "similar":
            raw = query_objects(store, pool, rel, "iri")
            objs = {}
            for tt, vals in raw.items():
                linked = {m.group(1) for v in vals if (m := _TITLE_RE.match(v))}
                objs[tt] = {b for b in linked if b in pool_set and b != tt}
        elif kind == "keywords":
            objs = {tt: keyword_set(v) for tt, v in query_objects(store, pool, rel, "literal").items()}
        elif kind == "decade":
            objs = decade_objects(query_objects(store, pool, rel, "literal"), pool)
        else:
            objs = {tt: set(v) for tt, v in query_objects(store, pool, rel, kind).items()}
        out[rel] = {tt: o for tt, o in objs.items() if o}
    urls = {tt: set(v) for tt, v in query_objects(store, pool, RECORDING_URL, "iri").items()}
    return out, urls


def shared_counts(objs: Dict[str, Set[str]], pool: Sequence[str]) -> np.ndarray:
    """``C[a, b]`` = number of objects that pool movies a and b share (diagonal 0)."""
    pos = {tt: i for i, tt in enumerate(pool)}
    inv: Dict[str, List[int]] = defaultdict(list)
    for tt, os_ in objs.items():
        for o in os_:
            inv[o].append(pos[tt])
    n = len(pool)
    C = np.zeros((n, n), dtype=np.int32)
    for members in inv.values():
        if len(members) > 1:
            ix = np.array(sorted(members))
            C[np.ix_(ix, ix)] += 1
    np.fill_diagonal(C, 0)
    return C


def similar_matrix(objs: Dict[str, Set[str]], pool: Sequence[str]) -> np.ndarray:
    """``G[a, b] = 1`` if ``<a> schema:isSimilarTo <b>`` (directed; both in the pool, a != b)."""
    pos = {tt: i for i, tt in enumerate(pool)}
    G = np.zeros((len(pool), len(pool)), dtype=np.int32)
    for a, bs in objs.items():
        for b in bs:
            G[pos[a], pos[b]] = 1
    np.fill_diagonal(G, 0)
    return G


def relevance(rel: str, objs: Dict[str, Set[str]], pool: Sequence[str]) -> np.ndarray:
    return similar_matrix(objs, pool) if dict(RELATIONS)[rel] == "similar" else shared_counts(objs, pool)


# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------

def rank_order(score: np.ndarray, exclude: Optional[np.ndarray] = None) -> np.ndarray:
    """Per query (row), all columns by descending score; the query itself (and ``exclude``d columns) last. Ties keep
    the pool order (stable sort)."""
    S = np.array(score, dtype=np.float64, copy=True)
    np.fill_diagonal(S, -np.inf)
    if exclude is not None:
        S[exclude] = -np.inf
    return np.argsort(-S, axis=1, kind="stable")


def per_query(order: np.ndarray, G: np.ndarray, exclude: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Average precision and nDCG@10 (gain = ``G``) per query; NaN for queries without a relevant movie. The query
    itself has gain 0 and is ranked last, so it never counts; ``exclude``d pairs are neither relevant nor ranked
    above any candidate."""
    n = G.shape[0]
    Gm = G if exclude is None else np.where(exclude, 0, G)
    g = np.take_along_axis(Gm, order, axis=1).astype(np.float64)
    rel = g > 0
    nrel = rel.sum(axis=1)
    prec = np.cumsum(rel, axis=1) / np.arange(1, n + 1)
    ap = np.where(nrel > 0, (prec * rel).sum(axis=1) / np.maximum(nrel, 1), np.nan)
    k = min(NDCG_K, n)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (g[:, :k] * disc).sum(axis=1)
    idcg = (-np.sort(-Gm.astype(np.float64), axis=1)[:, :k] * disc).sum(axis=1)
    ndcg = np.where(idcg > 0, dcg / np.where(idcg > 0, idcg, 1.0), np.nan)
    return ap, ndcg


def similarity_matrices(table: Path, pool: Sequence[str]) -> Dict[str, np.ndarray]:
    """Raw cosine similarity per modality over the pool (float64, rows re-normalised to unit length)."""
    _, cols = lt.load_table(table)
    out = {}
    for m, col in MODS:
        X = lt.stack(cols[col], pool).astype(np.float64)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        out[m] = X @ X.T
    return out


def subset_letters(s: str) -> List[str]:
    return s.split("+")


def weight_grid() -> np.ndarray:
    return ep._simplex_weight_grid(len(LETTERS), step=WEIGHT_STEP).astype(np.float64)


def subset_grid_index(grid: np.ndarray) -> Dict[str, List[int]]:
    """Grid points with zero weight outside the subset, in grid order: the subset's own simplex grid
    (``_simplex_weight_grid(k)``, same points, same order)."""
    out = {}
    for s in SUBSETS:
        out_idx = [j for j, m in enumerate(LETTERS) if m not in subset_letters(s)]
        out[s] = [k for k, w in enumerate(grid) if all(w[j] == 0 for j in out_idx)]
    return out


def learned_cv(ap_grid: np.ndarray, nd_grid: np.ndarray, grid: np.ndarray, sub_idx: Dict[str, List[int]]) -> Dict:
    """Held-out AP and nDCG@10 per query (mean over the repeats) of the weights chosen on the training queries'
    MAP (ties: first grid point), per subset. ``ap_grid``: (grid points, queries)."""
    from sklearn.model_selection import KFold

    nq = ap_grid.shape[1]
    held = {s: np.zeros(nq) for s in SUBSETS}
    held_nd = {s: np.zeros(nq) for s in SUBSETS}
    chosen: Dict[str, List[Dict]] = {s: [] for s in SUBSETS}
    for r in range(CV_REPEATS):
        for f, (tr, te) in enumerate(KFold(CV_FOLDS, shuffle=True, random_state=r).split(np.zeros(nq))):
            for s in SUBSETS:
                idx = sub_idx[s]
                b = idx[int(np.argmax(ap_grid[idx][:, tr].mean(axis=1)))]
                held[s][te] += ap_grid[b, te] / CV_REPEATS
                held_nd[s][te] += nd_grid[b, te] / CV_REPEATS
                chosen[s].append({"repeat": r, "fold": f, "weights": {m: float(w) for m, w in zip(LETTERS, grid[b])}})
    return {"ap": held, "ndcg": held_nd, "weights": chosen}


def boot_ci(v: np.ndarray, B: np.ndarray) -> Tuple[float, float]:
    lo, hi = np.percentile(v[B].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def pct(x: float) -> float:
    return round(100 * float(x), 4)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def settings_scores(Z: Dict[str, np.ndarray], grid: np.ndarray) -> Tuple[Dict[str, np.ndarray], List[np.ndarray]]:
    uniform = {s: np.mean([Z[m] for m in subset_letters(s)], axis=0) for s in SUBSETS}
    stacked = np.stack([Z[m] for m in LETTERS])
    fused = [np.tensordot(w, stacked, axes=1) for w in grid]
    return uniform, fused


def evaluate(G: Dict[str, np.ndarray], raw: Dict[str, np.ndarray], Z: Dict[str, np.ndarray], grid: np.ndarray,
             exclude: Optional[np.ndarray] = None, relations: Optional[Sequence[str]] = None) -> Dict:
    """Per relation and setting the per-query AP and nDCG@10 over all pool movies (NaN for non-queries)."""
    relations = list(relations or G)
    uniform, fused = settings_scores(Z, grid)
    orders = {("raw", m): rank_order(raw[m], exclude) for m in LETTERS}
    orders.update({("z", m): rank_order(Z[m], exclude) for m in LETTERS})
    orders.update({("uniform", s): rank_order(uniform[s], exclude) for s in SUBSETS})
    grid_orders = [rank_order(F, exclude) for F in fused]
    n = next(iter(G.values())).shape[0]
    self_last = all(bool(np.array_equal(o[:, -1], np.arange(n))) for o in (*orders.values(), *grid_orders)) \
        if exclude is None else None
    res = {}
    for rel in relations:
        r = {key: per_query(o, G[rel], exclude) for key, o in orders.items()}
        g = [per_query(o, G[rel], exclude) for o in grid_orders]
        r["grid_ap"] = np.stack([x[0] for x in g])
        r["grid_ndcg"] = np.stack([x[1] for x in g])
        res[rel] = r
    return {"relations": res, "self_ranked_last": self_last}


def chance_ap(G: Dict[str, np.ndarray], seed: int, exclude: Optional[np.ndarray] = None,
              relations: Optional[Sequence[str]] = None) -> Dict[str, np.ndarray]:
    relations = list(relations or G)
    n = next(iter(G.values())).shape[0]
    rng = np.random.default_rng(seed)
    acc = {rel: np.zeros(n) for rel in relations}
    for _ in range(N_CHANCE):
        order = rank_order(rng.random((n, n)), exclude)
        for rel in relations:
            acc[rel] += per_query(order, G[rel], exclude)[0] / N_CHANCE
    return acc


def relation_stats(rel: str, objs: Dict[str, Set[str]], G: np.ndarray) -> Dict:
    nrel = (G > 0).sum(axis=1)
    counts: Dict[str, int] = defaultdict(int)
    for os_ in objs.values():
        for o in os_:
            counts[o] += 1
    symmetric = bool(np.array_equal(G, G.T))
    pairs_ordered = int((G > 0).sum())
    return {
        "n_queries": int((nrel > 0).sum()), "n_movies_with_objects": len(objs), "n_objects": len(counts),
        "n_shared_objects": sum(1 for c in counts.values() if c > 1),
        "n_relevant_pairs": pairs_ordered if not symmetric else pairs_ordered // 2,
        "pairs": "ordered (directed)" if not symmetric else "unordered",
        "symmetric": symmetric,
        "mean_relevant_per_query": float(nrel[nrel > 0].mean()) if (nrel > 0).any() else 0.0,
    }


SINGLE_HEAD = ["relation", "n_queries", "in_paper_table", "note", "n_objects", "n_shared_objects",
               "n_relevant_pairs", "pairs", "mean_relevant", "chance_map",
               *(f"{v}_{NAMES[m]}{s}" for m in LETTERS for v in ("map", "ndcg10") for s in ("", "_lo", "_hi")),
               "best", "second", "best_minus_second", "best_minus_second_lo", "best_minus_second_hi", "share_le_0"]
FUSED_HEAD = ["relation", "n_queries", "in_paper_table", "subset", "n_modalities", "uniform_map", "uniform_map_lo",
              "uniform_map_hi", "learned_map", "learned_map_lo", "learned_map_hi", "uniform_ndcg10", "learned_ndcg10"]
DELTAS_HEAD = ["relation", "n_queries", "in_paper_table", "weighting", "comparison", "label", "delta", "lo", "hi",
               "share_le_0"]


def read_pool(path: Path) -> List[str]:
    with open(path, newline="") as fh:
        return [r["entity_id"] for r in csv.DictReader(fh) if r["target"] == "pool"]


def compute(kg: Path, table: Path, pool: Sequence[str], seed: int) -> Dict:
    """Everything of Part B that needs only the graph, the embedding table and the pool: the rows of the three
    CSVs, of ``per_query.csv.gz`` and of the sensitivity table, the weights, and the checks that use no other
    result file. ``python -m reproduce`` (step ``relations``) calls this on the package files."""
    t0 = time.time()
    n = len(pool)
    store = load_store(kg)
    objs, urls = relation_objects(store, pool)
    G = {rel: relevance(rel, objs[rel], pool) for rel, _ in RELATIONS}
    stats = {rel: relation_stats(rel, objs[rel], G[rel]) for rel, _ in RELATIONS}
    raw = similarity_matrices(table, pool)
    Z = {m: ep.standardise_similarity(S) for m, S in raw.items()}
    grid = weight_grid()
    sub_idx = subset_grid_index(grid)
    ev = evaluate(G, raw, Z, grid)
    chance = chance_ap(G, seed)
    log.info("scores and chance (%.0f s)", time.time() - t0)

    single_rows, fused_rows, delta_rows, pq_rows = [], [], [], []
    weights_out: Dict[str, Dict] = {}
    checks: Dict = {"single_raw_equals_standardised": {}, "relevance_symmetric": {},
                    "one_modality_learned_equals_single": {}, "relation_counts": stats}
    summary: Dict[str, Dict] = {}
    for rel, _ in RELATIONS:
        r = ev["relations"][rel]
        q = np.flatnonzero(~np.isnan(r[("z", "T")][0]))
        nq = len(q)
        st = stats[rel]
        in_table = nq >= MIN_QUERIES
        note = "" if in_table else f"n_queries < {MIN_QUERIES}"
        B = np.random.default_rng(seed).integers(0, nq, size=(N_BOOT, nq))
        checks["single_raw_equals_standardised"][rel] = {
            m: bool(np.array_equal(r[("raw", m)][0], r[("z", m)][0], equal_nan=True)
                    and np.array_equal(r[("raw", m)][1], r[("z", m)][1], equal_nan=True)) for m in LETTERS}
        checks["relevance_symmetric"][rel] = st["symmetric"]
        ap = {m: r[("z", m)][0][q] for m in LETTERS}
        nd = {m: r[("z", m)][1][q] for m in LETTERS}
        uni_ap = {s: r[("uniform", s)][0][q] for s in SUBSETS}
        uni_nd = {s: r[("uniform", s)][1][q] for s in SUBSETS}
        lc = learned_cv(r["grid_ap"][:, q], r["grid_ndcg"][:, q], grid, sub_idx)
        lrn_ap, lrn_nd = lc["ap"], lc["ndcg"]
        checks["one_modality_learned_equals_single"][rel] = {
            m: bool(np.allclose(lrn_ap[m], ap[m], rtol=0, atol=1e-12)) for m in LETTERS}
        ch = chance[rel][q]
        rank = sorted(LETTERS, key=lambda m: (-ap[m].mean(), LETTERS.index(m)))
        best, second = rank[0], rank[1]
        d = ap[best] - ap[second]
        row = [rel, nq, "yes" if in_table else "no", note, st["n_objects"], st["n_shared_objects"],
               st["n_relevant_pairs"], st["pairs"], round(st["mean_relevant_per_query"], 4), pct(ch.mean())]
        for m in LETTERS:
            row += [pct(ap[m].mean()), *map(pct, boot_ci(ap[m], B)), pct(nd[m].mean()), *map(pct, boot_ci(nd[m], B))]
        row += [NAMES[best], NAMES[second], pct(d.mean()), *map(pct, boot_ci(d, B)), round(float(np.mean(d[B].mean(1) <= 0)), 4)]
        single_rows.append(row)
        for s in SUBSETS:
            fused_rows.append([rel, nq, "yes" if in_table else "no", s, len(subset_letters(s)),
                               pct(uni_ap[s].mean()), *map(pct, boot_ci(uni_ap[s], B)),
                               pct(lrn_ap[s].mean()), *map(pct, boot_ci(lrn_ap[s], B)),
                               pct(uni_nd[s].mean()), pct(lrn_nd[s].mean())])
        for weighting, vals in (("learned", lrn_ap), ("uniform", uni_ap)):
            comps = [(FULL, best, f"all four - best single ({NAMES[best]})")]
            comps += [(FULL, "+".join(x for x in LETTERS if x != m), f"all four - leave out {NAMES[m]}") for m in LETTERS]
            comps += [("T+I", best, f"T+I - best single ({NAMES[best]})")]
            for a, b, label in comps:
                dv = vals[a] - vals[b]
                lo, hi = boot_ci(dv, B)
                delta_rows.append([rel, nq, "yes" if in_table else "no", weighting, f"{a} - {b}", label,
                                   pct(dv.mean()), pct(lo), pct(hi), round(float(np.mean(dv[B].mean(1) <= 0)), 4)])
        weights_out[rel] = {}
        for s in SUBSETS:
            if len(subset_letters(s)) < 2:
                continue
            ws = lc["weights"][s]
            weights_out[rel][s] = {"mean": {m: round(float(np.mean([w["weights"][m] for w in ws])), 4) for m in LETTERS},
                                   "folds": ws}
        for k, i in enumerate(q):
            pq_rows.append([rel, pool[i], int((G[rel][i] > 0).sum()),
                            *(round(float(ap[m][k]), 6) for m in LETTERS), *(round(float(nd[m][k]), 6) for m in LETTERS),
                            *(round(float(uni_ap[s][k]), 6) for s in SUBSETS),
                            *(round(float(lrn_ap[s][k]), 6) for s in SUBSETS), round(float(ch[k]), 6)])
        summary[rel] = {"n_queries": nq, "single": {m: pct(ap[m].mean()) for m in LETTERS},
                        "learned_full": pct(lrn_ap[FULL].mean()), "uniform_full": pct(uni_ap[FULL].mean()),
                        "best": best, "chance": pct(ch.mean())}
        log.info("%s: %d queries, best %s %.1f, all four learned %.1f", rel, nq, NAMES[best], 100 * ap[best].mean(),
                 100 * lrn_ap[FULL].mean())

    sens_rows = sensitivity(G, raw, Z, grid, sub_idx, urls, pool, summary, seed)

    checks["no_self_ranking"] = {"ok": bool(ev["self_ranked_last"]), "candidates_per_query": n - 1,
                                 "rule": "the query is ranked last in every order (score -inf) and has gain 0, so "
                                         f"each query is scored against the other {n - 1} movies"}
    countries = {o for os_ in objs["countryOfOrigin"].values() for o in os_}
    checks["country_objects_are_wikidata"] = all(c.startswith(WIKIDATA) for c in countries)
    asym = G["isSimilarTo"]
    checks["isSimilarTo_reciprocal_share"] = round(float(((asym > 0) & (asym.T > 0)).sum() / max((asym > 0).sum(), 1)), 4)
    checks["relevance_symmetric_ok"] = all(v for k, v in checks["relevance_symmetric"].items() if k != "isSimilarTo")
    checks["ok"] = bool(checks["no_self_ranking"]["ok"] and checks["relevance_symmetric_ok"]
                        and all(all(v.values()) for v in checks["single_raw_equals_standardised"].values())
                        and all(all(v.values()) for v in checks["one_modality_learned_equals_single"].values())
                        and checks["country_objects_are_wikidata"] and len(RELATIONS) == 16)
    return {"n": n, "objs": objs, "single_rows": single_rows, "fused_rows": fused_rows, "delta_rows": delta_rows,
            "pq_rows": pq_rows, "weights": weights_out, "sens_rows": sens_rows, "summary": summary, "checks": checks,
            "grid_points": int(len(grid)), "seconds": time.time() - t0}


def run(args) -> int:
    t0 = time.time()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    pool = read_pool(args.pool)
    n = len(pool)
    log.info("pool %d", n)
    res = compute(args.kg, args.table, pool, args.seed)
    summary, c = res["summary"], res["checks"]
    lt.write_csv(out / "relations_single.csv", SINGLE_HEAD, res["single_rows"])
    lt.write_csv(out / "relations_fused.csv", FUSED_HEAD, res["fused_rows"])
    lt.write_csv(out / "relations_deltas.csv", DELTAS_HEAD, res["delta_rows"])
    weights_out, pq_rows, sens_rows = res["weights"], res["pq_rows"], res["sens_rows"]
    (out / "weights.json").write_text(json.dumps({
        "grid": {"step": WEIGHT_STEP, "points": res["grid_points"], "order": "ep._simplex_weight_grid(4, 0.25); a "
                 "subset uses the points with zero weight outside it, in the same order"},
        "cv": {"folds": CV_FOLDS, "repeats": CV_REPEATS, "splitter": "KFold(5, shuffle=True, random_state=repeat) "
               "over the query movies", "criterion": "MAP on the training queries; ties to the first grid point"},
        "relations": weights_out}, indent=1) + "\n")
    pq_head = ["relation", "entity_id", "n_relevant", *(f"ap:{m}" for m in LETTERS), *(f"ndcg10:{m}" for m in LETTERS),
               *(f"ap:uniform:{s}" for s in SUBSETS), *(f"ap:learned:{s}" for s in SUBSETS), "ap:chance"]
    with gzip.open(out / "per_query.csv.gz", "wt", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(pq_head)
        w.writerows(pq_rows)
    lt.write_csv(out / "sensitivity_recordings.csv", SENS_HEAD, sens_rows)

    # Checks (the order of checks.json: pool, the per-relation checks, then the rest)
    w3_pool = read_pool(REPO / "results/w3/pool.csv")
    checks = {"pool": {"n": n, "expected": 352, "equals_results_w3_pool": pool == w3_pool,
                       "ok": n == 352 and pool == w3_pool}}
    checks.update({k: c[k] for k in ("single_raw_equals_standardised", "relevance_symmetric",
                                     "one_modality_learned_equals_single", "relation_counts", "no_self_ranking")})
    checks["decade_labels_equal_lift"] = decade_check(res["objs"]["datePublished"], args.w3_predictions)
    checks.update({k: c[k] for k in ("country_objects_are_wikidata", "isSimilarTo_reciprocal_share",
                                     "relevance_symmetric_ok")})
    ok = checks["pool"]["ok"] and c["ok"] and checks["decade_labels_equal_lift"]["ok"]
    checks["reference_comparison"] = reference_comparison(summary)
    checks["ok"] = bool(ok)
    (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    (out / "README.md").write_text(readme(out, checks, summary), encoding="utf-8")
    write_manifest(args, out, time.time() - t0)
    print(json.dumps({k: checks[k] for k in ("pool", "no_self_ranking", "relevance_symmetric_ok",
                                             "decade_labels_equal_lift", "country_objects_are_wikidata")}, indent=1))
    print("CHECKS:", "PASS" if ok else "FAIL", f"({time.time() - t0:.0f} s)")
    return 0 if ok else 1


SENS_HEAD = ["relation", "removed_pairs", "n_queries_all", "n_queries_without", "chance_map_without",
             *(f"map_{NAMES[m]}_{v}" for m in LETTERS for v in ("all", "without")),
             *(f"map_{NAMES[m]}_without_{b}" for m in LETTERS for b in ("lo", "hi")),
             "uniform_all_four_all", "uniform_all_four_without", "learned_all_four_all", "learned_all_four_without",
             "learned_all_four_without_lo", "learned_all_four_without_hi"]


def sensitivity(G, raw, Z, grid, sub_idx, urls, pool, summary, seed) -> List[List]:
    """The soundtrack relations without the pairs of movies that share a recording URL (the same recording gives
    the same clip embedding): such pairs are neither relevant nor ranked above any candidate."""
    U = shared_counts(urls, pool) > 0
    ev = evaluate(G, raw, Z, grid, exclude=U, relations=SOUNDTRACK)
    chance = chance_ap(G, seed, exclude=U, relations=SOUNDTRACK)
    rows = []
    for rel in SOUNDTRACK:
        r = ev["relations"][rel]
        q = np.flatnonzero(~np.isnan(r[("z", "T")][0]))
        nq = len(q)
        B = np.random.default_rng(seed).integers(0, nq, size=(N_BOOT, nq))
        ap = {m: r[("z", m)][0][q] for m in LETTERS}
        lc = learned_cv(r["grid_ap"][:, q], r["grid_ndcg"][:, q], grid, sub_idx)
        removed = int(((G[rel] > 0) & U).sum() // 2)
        s = summary[rel]
        row = [rel, removed, s["n_queries"], nq, pct(chance[rel][q].mean())]
        row += [x for m in LETTERS for x in (s["single"][m], pct(ap[m].mean()))]
        row += [x for m in LETTERS for x in map(pct, boot_ci(ap[m], B))]
        row += [s["uniform_full"], pct(r[("uniform", FULL)][0][q].mean()), s["learned_full"],
                pct(lc["ap"][FULL].mean()), *map(pct, boot_ci(lc["ap"][FULL], B))]
        rows.append(row)
    return rows


def decade_check(dec: Dict[str, Set[str]], predictions: Path) -> Dict:
    lift = {}
    with gzip.open(predictions, "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["target"] == "decade" and r["text_variant"] == "masked":
                lift[r["entity_id"]] = r["y_true"]
    mine = {tt: next(iter(d)) for tt, d in dec.items()}
    return {"ok": mine == lift, "n": len(mine), "n_lift": len(lift),
            "source": str(predictions.relative_to(REPO)) if predictions.is_relative_to(REPO) else str(predictions)}


def reference_comparison(summary: Dict[str, Dict]) -> Dict:
    out = {}
    for rel, ref in REFERENCE.items():
        s = summary[rel]
        mine = (s["n_queries"], *(round(s["single"][m], 1) for m in LETTERS), round(s["learned_full"], 1))
        diffs = {k: round(a - b, 1) for k, a, b in zip(("queries", "T", "I", "V", "A", "learned_all_four"), mine, ref)
                 if abs(a - b) > 0.1 + 1e-9}
        out[rel] = {"mine": mine, "reference": ref, "differences_above_0.1": diffs}
    return out


def fmt(x) -> str:
    return f"{float(x):.1f}"


def readme(out: Path, checks: Dict, summary: Dict) -> str:
    single = list(csv.DictReader(open(out / "relations_single.csv")))
    fused = {(r["relation"], r["subset"]): r for r in csv.DictReader(open(out / "relations_fused.csv"))}
    deltas = list(csv.DictReader(open(out / "relations_deltas.csv")))
    sens = list(csv.DictReader(open(out / "sensitivity_recordings.csv")))
    weights = json.loads((out / "weights.json").read_text())["relations"]
    L = ["# Relation retrieval per modality (W11 Part B)", "",
         "Produced by `scripts/w11/relation_retrieval.py` (handover "
         "`docs/handovers/HANDOVER_W11_standardised_fusion_and_relations.md`, Part B). Training-free: for each relation "
         "of the seed movies, every pool movie with at least one relevant movie is a query, and the other 351 pool "
         "movies are ranked by similarity in each modality.", "",
         "## Inputs and protocol", "",
         "- **Pool:** the 352 movies of `results/w3/pool.csv` (`target = pool`; identical to the package's "
         "`evaluation/movies/pool.csv`).",
         "- **Modalities:** text (`text_avg_yearmasked`, BGE, year-masked), image (CLIP), video (X-CLIP), audio (CLAP) "
         "of `results/v12_merge/analysis_inputs_v2/seed_movie_embeddings.parquet`. No KG modality: RotatE is trained "
         "on the edges that define the relevance.",
         "- **Graph:** `data/kg/v1.2/imdb_kg_v1.2.ttl.gz` (SHA-256 `63bba980…`), read with pyoxigraph.",
         "- **Relevance:** b is relevant to query a (a != b, both in the pool) if they share at least one object of the "
         "relation; `isSimilarTo`: if `<a> schema:isSimilarTo <b>` (directed). Objects: IRIs for `director`, "
         "`creator`, `productionCompany`, `actor` (not the role blank nodes), `countryOfOrigin` (Wikidata) and the "
         "soundtrack persons (`audio/byArtist`, `audio/producer`, `audio/recordingOf/{composer,lyricist,author}`); "
         "literal values for `genre`, `inLanguage`, `contentRating`; `keywords` split at commas, trimmed and "
         "lower-cased; `datePublished` as the decade label of the lift table.",
         f"- **Selection rule.** {SELECTION_RULE}",
         f"- **Paper table:** relations with at least {MIN_QUERIES} queries; the others stay in the CSVs, marked "
         f"`n_queries < {MIN_QUERIES}`.",
         "- **Similarity:** cosine on the L2-normalised vectors; each modality's 352 x 352 matrix standardised with "
         "`standardise_similarity` (mean and standard deviation, ddof = 0, over the off-diagonal entries).",
         "- **Fusion:** uniform = mean of the standardised matrices (all 15 non-empty subsets); learned = weights on "
         "the simplex with step 0.25 (`_simplex_weight_grid`; a subset uses the grid points with zero weight outside "
         "it), chosen by `KFold(5, shuffle=True, random_state=r)` over the query movies, r = 0..9, criterion = MAP of "
         "the training queries, ties to the first grid point; a query's learned value is the mean of its ten "
         "held-out values.",
         "- **Metrics:** average precision per query, MAP over the queries; nDCG@10 with gain = the number of shared "
         "objects (linear gain). Chance: MAP of 200 random score matrices (`default_rng(0)`). Intervals: paired "
         "bootstrap over the query movies, 1,000 resamples, `default_rng(0)` per relation, the same resamples for "
         "every setting of a relation. Values in %.", "",
         "## Single modalities (MAP, 95% interval)", "",
         "| Relation | Queries | Mean relevant | Chance | Text | Image | Video | Audio | Best − second |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in single:
        cells = [f"{fmt(r[f'map_{k}'])} [{fmt(r[f'map_{k}_lo'])}, {fmt(r[f'map_{k}_hi'])}]" for k in NAMES.values()]
        mark = "" if r["in_paper_table"] == "yes" else " (n_queries < 100)"
        L.append(f"| {r['relation']}{mark} | {r['n_queries']} | {float(r['mean_relevant']):.1f} | {fmt(r['chance_map'])} | "
                 + " | ".join(cells) + f" | {r['best']} − {r['second']}: {float(r['best_minus_second']):+.1f} "
                 f"[{fmt(r['best_minus_second_lo'])}, {fmt(r['best_minus_second_hi'])}] |")
    L += ["", "nDCG@10 per modality: `relations_single.csv`.", "",
          "## Fusion (MAP): all four and text + image", "",
          "| Relation | Best single | T+I uniform | T+I learned | All four uniform | All four learned |",
          "|---|---|---|---|---|---|"]
    for r in single:
        rel = r["relation"]
        best = max(NAMES.values(), key=lambda k: float(r[f"map_{k}"]))
        c = []
        for s in ("T+I", FULL):
            f = fused[(rel, s)]
            c += [f"{fmt(f['uniform_map'])} [{fmt(f['uniform_map_lo'])}, {fmt(f['uniform_map_hi'])}]",
                  f"{fmt(f['learned_map'])} [{fmt(f['learned_map_lo'])}, {fmt(f['learned_map_hi'])}]"]
        L.append(f"| {rel} | {best} {fmt(r[f'map_{best}'])} | " + " | ".join(c) + " |")
    L += ["", "All 15 subsets: `relations_fused.csv`.", "",
          "## Paired differences (MAP points, 95% interval)", ""]
    cols = ["All four − best single", *(f"All four − {'+'.join(x for x in LETTERS if x != m)}" for m in LETTERS),
            "T+I − best single"]
    for weighting in ("learned", "uniform"):
        L += [f"**{weighting.capitalize()} weights**", "",
              "| Relation | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        by_rel = defaultdict(list)
        for d in deltas:
            if d["weighting"] == weighting:
                by_rel[d["relation"]].append(d)
        for rel, ds in by_rel.items():
            L.append(f"| {rel} | " + " | ".join(f"{float(d['delta']):+.1f} [{fmt(d['lo'])}, {fmt(d['hi'])}]" for d in ds)
                     + " |")
        L.append("")
    L += ["The best single modality per relation is in the table of single modalities; the three-modality columns "
          "are the leave-one-out differences.", "",
          "## Learned weights of all four (mean over 50 folds: text, image, video, audio)", "",
          "| Relation | Text | Image | Video | Audio |", "|---|---|---|---|---|"]
    for rel, ws in weights.items():
        m = ws[FULL]["mean"]
        L.append(f"| {rel} | " + " | ".join(f"{m[x]:.2f}" for x in LETTERS) + " |")
    L += ["", "Per fold and repeat, and for every subset: `weights.json`.", "",
          "## Sensitivity: soundtrack relations without the pairs that share a recording URL", "",
          "| Relation | Removed pairs | Queries (all / without) | Text | Image | Video | Audio | All four learned |",
          "|---|---|---|---|---|---|---|---|"]
    for r in sens:
        L.append(f"| {r['relation']} | {r['removed_pairs']} | {r['n_queries_all']} / {r['n_queries_without']} | "
                 + " | ".join(f"{fmt(r[f'map_{k}_all'])} → {fmt(r[f'map_{k}_without'])}" for k in NAMES.values())
                 + f" | {fmt(r['learned_all_four_all'])} → {fmt(r['learned_all_four_without'])} |")
    L += ["", "## Relation counts", "", "| Relation | Movies with objects | Distinct objects | Shared objects | "
          "Relevant pairs | Queries |", "|---|---|---|---|---|---|"]
    for rel, st in checks["relation_counts"].items():
        L.append(f"| {rel} | {st['n_movies_with_objects']} | {st['n_objects']} | {st['n_shared_objects']} | "
                 f"{st['n_relevant_pairs']} ({st['pairs']}) | {st['n_queries']} |")
    L += ["", "## Comparison with the pilot (handover reference values; MAP %)", "",
          "| Relation | Queries | Text | Image | Video | Audio | All four learned | Differences > 0.1 |",
          "|---|---|---|---|---|---|---|---|"]
    for rel, c in checks["reference_comparison"].items():
        mine, ref = c["mine"], c["reference"]
        L.append(f"| {rel} | " + " | ".join(f"{a} ({b})" for a, b in zip(mine, ref)) + " | "
                 + (", ".join(f"{k} {v:+.1f}" for k, v in c["differences_above_0.1"].items()) or "none") + " |")
    L += ["", "Ours first, the pilot's in brackets.", "",
          "## Checks (`checks.json`)", "",
          f"- Single-modality AP and nDCG@10 identical with raw and with standardised similarities, every query: "
          f"{'yes' if all(all(v.values()) for v in checks['single_raw_equals_standardised'].values()) else 'NO'}.",
          f"- Relevance symmetric for every relation except `isSimilarTo`: "
          f"{'yes' if checks['relevance_symmetric_ok'] else 'NO'} (`isSimilarTo`: "
          f"{100 * checks['isSimilarTo_reciprocal_share']:.1f}% of its links are reciprocal).",
          f"- No query is ranked against itself; every query has {checks['no_self_ranking']['candidates_per_query']} "
          f"candidates: {'yes' if checks['no_self_ranking']['ok'] else 'NO'}.",
          f"- One-modality learned fusion equals the single modality: "
          f"{'yes' if all(all(v.values()) for v in checks['one_modality_learned_equals_single'].values()) else 'NO'}.",
          f"- Decade labels equal those of the lift table (`results/w3_v2/predictions_ncc.csv.gz`, decade): "
          f"{'yes' if checks['decade_labels_equal_lift']['ok'] else 'NO'}; country objects are Wikidata IRIs: "
          f"{'yes' if checks['country_objects_are_wikidata'] else 'NO'}; pool = `results/w3/pool.csv` (352): "
          f"{'yes' if checks['pool']['ok'] else 'NO'}.",
          f"- Overall: {'PASS' if checks['ok'] else 'FAIL'}.", "",
          "## Files", "",
          "- `relations_single.csv`, `relations_fused.csv`, `relations_deltas.csv`, `weights.json`, "
          "`per_query.csv.gz` (per query: AP and nDCG@10 per modality, AP of every uniform and learned subset, chance "
          "AP), `sensitivity_recordings.csv`, `checks.json`, `run_manifest.json`.", ""]
    return "\n".join(L)


def write_manifest(args, out: Path, runtime: float) -> None:
    import pyoxigraph
    import sklearn

    from scripts.v12.build_kg_v12 import git_commit, sha256
    from scripts.w7.manifest import rel

    inputs = [args.kg, args.table, args.pool, args.w3_predictions]
    code = [Path(__file__), REPO / "scripts/analysis/lift_table.py", REPO / "plots/embedding_projections.py"]
    m = {
        "task": "W11 part B: relation retrieval per modality",
        "git_commit": git_commit(),
        "note": "git_commit is the parent commit; the code listed under code is committed together with these "
                "results (one commit per part)",
        "code": {rel(p): sha256(p) for p in code},
        "command": "python3 -m scripts.w11.relation_retrieval " + " ".join(sys.argv[1:]),
        "inputs": [{"path": rel(p), "sha256": sha256(p)} for p in inputs],
        "outputs": sorted(p.name for p in out.iterdir() if p.name != "run_manifest.json"),
        "seeds": {"bootstrap": args.seed, "chance": args.seed, "cv_repeats": list(range(CV_REPEATS))},
        "bootstrap_resamples": N_BOOT, "chance_draws": N_CHANCE, "weight_step": WEIGHT_STEP,
        "cv": {"folds": CV_FOLDS, "repeats": CV_REPEATS}, "ndcg_k": NDCG_K, "min_queries_paper_table": MIN_QUERIES,
        "machine": "laptop", "gpu": "none",
        "started": datetime.fromtimestamp(time.time() - runtime, timezone.utc).isoformat(timespec="seconds"),
        "runtime_seconds": round(runtime, 1),
        "library_versions": {"python": platform.python_version(), "numpy": np.__version__,
                             "scikit-learn": sklearn.__version__, "pyoxigraph": pyoxigraph.__version__},
    }
    (out / "run_manifest.json").write_text(json.dumps(m, indent=2) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", type=Path, default=REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz")
    ap.add_argument("--table", type=Path, default=REPO / "results/v12_merge/analysis_inputs_v2/seed_movie_embeddings.parquet")
    ap.add_argument("--pool", type=Path, default=REPO / "results/w3/pool.csv")
    ap.add_argument("--w3-predictions", type=Path, default=REPO / "results/w3_v2/predictions_ncc.csv.gz",
                    help="decade labels of the lift table (check)")
    ap.add_argument("--out-dir", type=Path, default=REPO / "results/w11_relations")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
