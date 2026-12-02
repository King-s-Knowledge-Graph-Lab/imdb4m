#!/usr/bin/env python3
"""W7a-5: the similarity-retrieval figure, titles and cosine similarities only (decision #5: no IMDb images).

For one query movie (default *Kill Bill: Vol. 2*, tt0378194): the top-k nearest neighbours by cosine similarity
in each modality (image CLIP, video X-CLIP, audio CLAP, KG RotatE full, text average BGE) and in late fusion with
weights 2:1:1:1:1 (image first, ``plots/embedding_projections.py``), over the W3 multimodal pool
(``results/w3/pool.csv``), query excluded, ties broken by ``entity_id``.

``--fusion-norm zscore`` (default, W11): the fused score is the 2:1:1:1:1 weighted mean of the per-modality
similarity matrices standardised over the pool (``ep.fusion_similarities``, off-diagonal z-score), so the fused
cells show a standardised score, not a cosine; output ``results/w11_retrieval_figure/``. ``--fusion-norm none``:
the weighted mean of the cosines, as in ``results/w7/`` (``--out-dir`` required, so that ``results/w7/`` is not
overwritten).

Inputs: the seed analysis inputs (``results/v12_merge/analysis_inputs/seed_movie_embeddings.parquet``), the year
from ``schema:datePublished`` in the released graph, the title = the ``schema:name`` of the movie on its own IMDb
title page (``data/movies/<tt>/movie_html/<tt>.ttl``; the merged graph keeps every name a movie had, e.g. the
original and the English title, with no order). No image file is read.

    python -m scripts.w7.retrieval_figure
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import textwrap
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pyarrow.parquet as pq
import pyoxigraph as ox

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from cq_tests.cq_queries import load_store, movie_iri  # noqa: E402
from scripts.w7.manifest import write_entry  # noqa: E402

COLUMNS = {"image": "image", "video": "video", "audio": "audio", "kg": "kg_full", "text_avg": "text_avg"}
FUSION_WEIGHTS = {"image": 2.0, "video": 1.0, "audio": 1.0, "kg": 1.0, "text_avg": 1.0}
ROWS = ("image", "video", "audio", "kg", "text_avg", "fused")
SCHEMA_NAME = ox.NamedNode("http://schema.org/name")
CSV_NOTE = ("# titles as on IMDb (the schema:name on each movie's own IMDb title page); year from schema:datePublished; "
            "cosine similarity over the W3 pool, query excluded, ties broken by entity_id; fused = late fusion 2:1:1:1:1")
CSV_NOTE_ZSCORE = ("# titles as on IMDb (the schema:name on each movie's own IMDb title page); year from "
                   "schema:datePublished; over the W3 pool, query excluded, ties broken by entity_id; score = cosine "
                   "similarity for image, video, audio, kg and text_avg; for fused, the standardised score: the "
                   "2:1:1:1:1 weighted mean of the per-modality similarities, each standardised over the pool "
                   "(off-diagonal z-score), not a cosine similarity")
SCORE_COLUMN = {"none": "cosine", "zscore": "score"}
OUT_DIR = REPO / "results/w11_retrieval_figure"
DATE_QUERY = "SELECT (MIN(STR(?d)) AS ?date) WHERE { <%s> <http://schema.org/datePublished> ?d }"


def _projections():
    spec = importlib.util.spec_from_file_location("embedding_projections", REPO / "plots" / "embedding_projections.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_pool(path: Path) -> List[str]:
    with open(path, newline="") as fh:
        return sorted(r["entity_id"] for r in csv.DictReader(fh) if r["target"] == "pool")


def load_matrices(path: Path, pool: List[str]) -> Dict[str, np.ndarray]:
    t = pq.read_table(path, columns=["entity_id", *COLUMNS.values()])
    row = {e: i for i, e in enumerate(t.column("entity_id").to_pylist())}
    mats = {}
    for name, col in COLUMNS.items():
        values = t.column(col).to_pylist()
        X = np.asarray([values[row[e]] for e in pool], dtype=np.float64)
        assert np.allclose(np.linalg.norm(X, axis=1), 1.0, atol=1e-4), f"{col} rows are not L2-normalised"
        mats[name] = X
    return mats


def similarities(mats: Dict[str, np.ndarray], qi: int, fusion_norm: str = "none") -> Dict[str, np.ndarray]:
    """Cosine similarity of every pool movie to the query per modality, and the fused score: the weighted mean of
    the cosines (``none``) or of the similarity matrices standardised over the pool (``zscore``)."""
    sims = {m: X @ X[qi] for m, X in mats.items()}
    total = sum(FUSION_WEIGHTS.values())
    if fusion_norm == "none":
        sims["fused"] = sum(FUSION_WEIGHTS[m] / total * sims[m] for m in FUSION_WEIGHTS)
        return sims
    ep = _projections()
    Z = ep.fusion_similarities([(mats[m] @ mats[m].T).astype(np.float32) for m in FUSION_WEIGHTS], fusion_norm)
    sims["fused"] = ep._weighted_similarity(Z, list(FUSION_WEIGHTS.values()))[qi]
    return sims


def top_k(sims: np.ndarray, pool: List[str], qi: int, k: int) -> List[Tuple[str, float]]:
    keep = [j for j in range(len(pool)) if j != qi]
    order = sorted(keep, key=lambda j: (-sims[j], pool[j]))
    return [(pool[j], float(sims[j])) for j in order[:k]]


def title_page_name(tt: str) -> str:
    path = REPO / f"data/movies/{tt}/movie_html/{tt}.ttl"
    subjects = {movie_iri(tt), movie_iri(tt).rstrip("/")}
    names = sorted({q.object.value for q in ox.parse(path=str(path), format=ox.RdfFormat.TURTLE)
                    if q.predicate == SCHEMA_NAME and q.subject.value in subjects})
    if len(names) != 1:
        raise ValueError(f"{tt}: {len(names)} names on the title page: {names}")
    return names[0]


def plot(query: Tuple[str, str], neighbours: Dict[str, List[Tuple[str, float]]], titles: Dict[str, str],
         out_pdf: Path, k: int, fusion_norm: str = "none") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = _projections()
    ep.apply_paper_style()
    labels = {m: ep.MODEL_LABEL[m] for m in ROWS}
    standardised = fusion_norm != "none"
    if standardised:
        labels["fused"] = "Fused (late 2:1:1:1:1,\nstandardised)"
    cell_w, cell_h, label_w = 1.45, 0.56, 1.4
    foot = 0.3 if standardised else 0.0
    fig, ax = plt.subplots(figsize=(label_w + k * cell_w, 0.45 + len(ROWS) * cell_h + foot))
    ax.set_xlim(0, label_w + k * cell_w)
    ax.set_ylim(len(ROWS) * cell_h + foot, -0.45)
    ax.axis("off")
    ax.text(0, -0.25, f"Query: {titles[query[0]]}", fontsize=8, fontweight="bold", va="center")
    for c in range(k):
        ax.text(label_w + (c + 0.5) * cell_w, -0.05, f"#{c + 1}", fontsize=7, ha="center", va="center", color="#555555")
    for r, modality in enumerate(ROWS):
        y = r * cell_h
        ax.add_patch(plt.Rectangle((0, y + 0.03), label_w + k * cell_w, cell_h - 0.06,
                                   facecolor="#f2f2f2" if r % 2 == 0 else "white", edgecolor="none"))
        ax.text(0.05, y + cell_h / 2, labels[modality], fontsize=7, va="center")
        for c, (tt, score) in enumerate(neighbours[modality]):
            shown = f"z = {score:.3f}" if standardised and modality == "fused" else f"cos = {score:.3f}"
            ax.text(label_w + (c + 0.5) * cell_w, y + cell_h / 2, f"{titles[tt]}\n{shown}", fontsize=6,
                    ha="center", va="center", linespacing=1.3)
    if standardised:
        ax.text(0, len(ROWS) * cell_h + foot / 2,
                "Fused: z = weighted mean (2:1:1:1:1) of the per-modality similarities, each standardised over the "
                "pool; a standardised score, not a cosine similarity.", fontsize=6, va="center", color="#555555")
    fig.savefig(out_pdf)
    fig.savefig(out_pdf.with_suffix(".png"), dpi=200)
    plt.close(fig)


def wrap_title(name: str, year: str, width: int = 24) -> str:
    """``"Title (year)"``, wrapped at spaces to lines of at most ``width`` characters."""
    return textwrap.fill(f"{name} ({year})", width=width, break_long_words=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query", default="tt0378194")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--embeddings", type=Path,
                    default=REPO / "results/v12_merge/analysis_inputs/seed_movie_embeddings.parquet")
    ap.add_argument("--pool", type=Path, default=REPO / "results/w3/pool.csv")
    ap.add_argument("--kg", type=Path, default=REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz")
    ap.add_argument("--fusion-norm", choices=("none", "zscore"), default="zscore",
                    help="zscore (default): fuse the standardised similarity matrices; none: the cosines (results/w7)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help=f"default {OUT_DIR.relative_to(REPO)} for zscore; required for none")
    ap.add_argument("--no-manifest", action="store_true")
    args = ap.parse_args(argv)
    if args.out_dir is None:
        if args.fusion_norm == "none":
            ap.error("--fusion-norm none needs --out-dir (results/w7/ is not overwritten)")
        args.out_dir = OUT_DIR
    t0 = time.time()

    pool = load_pool(args.pool)
    if args.query not in pool:
        raise SystemExit(f"{args.query} is not in the W3 pool")
    qi = pool.index(args.query)
    mats = load_matrices(args.embeddings, pool)
    sims = similarities(mats, qi, args.fusion_norm)
    neighbours = {m: top_k(sims[m], pool, qi, args.k) for m in ROWS}

    shown = {args.query} | {tt for nb in neighbours.values() for tt, _ in nb}
    store = load_store(args.kg)
    years = {tt: next(iter(store.query(DATE_QUERY % movie_iri(tt))))["date"].value[:4] for tt in shown}
    names = {tt: title_page_name(tt) for tt in shown}
    titles = {tt: wrap_title(names[tt], years[tt]) for tt in shown}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"retrieval_{args.query}"
    csv_path, pdf_path = args.out_dir / f"{stem}.csv", args.out_dir / f"fig_{stem}.pdf"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        fh.write(f"{CSV_NOTE if args.fusion_norm == 'none' else CSV_NOTE_ZSCORE}\n")
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("query", "modality", "rank", "entity_id", "title", "year", SCORE_COLUMN[args.fusion_norm]))
        for m in ROWS:
            for rank, (tt, cos) in enumerate(neighbours[m], 1):
                w.writerow((args.query, m, rank, tt, names[tt], years[tt], round(cos, 6)))
    plot((args.query, names[args.query]), neighbours, titles, pdf_path, args.k, args.fusion_norm)
    if not args.no_manifest:
        import matplotlib

        extra = {"manifest_path": args.out_dir / "run_manifest.json", "fusion_norm": args.fusion_norm}
        if args.fusion_norm != "none":
            extra["task"] = "W11 part C: retrieval figure"
        write_entry("retrieval_figure", "python -m scripts.w7.retrieval_figure " + " ".join(argv or sys.argv[1:]),
                    [args.embeddings, args.pool, args.kg], [csv_path, pdf_path, pdf_path.with_suffix(".png")], t0,
                    time.time() - t0,
                    {"numpy": np.__version__, "pyoxigraph": ox.__version__, "matplotlib": matplotlib.__version__},
                    pool_size=len(pool), fusion_weights=FUSION_WEIGHTS, **extra)
    print(f"query {args.query} ({names[args.query]}), pool {len(pool)}")
    for m in ROWS:
        print(f"{m:9s}", " | ".join(f"{names[tt]} ({years[tt]}) {cos:.3f}" for tt, cos in neighbours[m]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
