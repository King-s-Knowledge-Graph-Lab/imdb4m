"""Step 6.5: export the per-entity vectors W3, W4 and W5 need on the laptop.

Movie table (one row per seed movie, i.e. every movie with a ``schema:abstract``
literal): ``image``, ``video``, ``audio``, one ``text_<source>`` column per movie
text source, ``text_avg``, ``kg_full`` and the four held-out RotatE variants.
v1.2 text sources: abstract, synopsis, reviewBody, caption; v1.1 (``--version
v1.1``, the Zenodo files and entity ids): abstract, description, reviewBody,
caption.

Person table (v1.2 only; one row per person with a ``schema:description``
literal, the person tier): ``image``, ``video``, ``text_bio``, ``kg_full``,
``kg_heldout_person_labels``.

Vectors are aggregated per entity exactly as in ``plots/embedding_projections.py``
(L2-normalise rows, mean per ``entity_id``, re-normalise; ``text_avg`` is the
equal-weight mean of the per-source vectors a movie has, re-normalised).
float32, null where an entity has no vector.

    # v1.2 (workstation)
    python -m scripts.v12.export_analysis_inputs --version v1.2 \
        --kg data/kg/v1.2/imdb_kg_v1.2.ttl.gz --embed-dir embeddings_output/v1.2 \
        --out-dir results/v12_merge/analysis_inputs
    # v1.1 (Zenodo files, flat layout)
    python -m scripts.v12.export_analysis_inputs --version v1.1 \
        --kg data/kg/imdb_kg_cleaned.ttl --embed-dir embeddings_output \
        --out-dir results/v12_merge/analysis_inputs
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rdflib import Literal, RDF, URIRef

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from embeddings.text_scanner import NAME_URI_RE, SCHEMA, TITLE_URI_RE, load_kg_graph  # noqa: E402

PERSON_TABLE_LIMIT_BYTES = 100 * 1024 * 1024
TEXT_SOURCES = {
    "v1.2": ("abstract", "synopsis", "reviewBody", "caption"),
    "v1.1": ("abstract", "description", "reviewBody", "caption"),
}
HELDOUT_MOVIE = ("genre", "rating", "decade", "language")


def _projections():
    spec = importlib.util.spec_from_file_location(
        "embedding_projections", REPO / "plots" / "embedding_projections.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ep = _projections()


def table_paths(embed_dir: Path, version: str) -> Dict[str, Path]:
    if version == "v1.1":
        media = {m: embed_dir / f"{m}_embeddings.parquet" for m in ("image", "video", "audio", "text")}
        kg_dir = embed_dir
    else:
        media = {m: embed_dir / m / f"{m}_embeddings.parquet" for m in ("image", "video", "audio", "text")}
        kg_dir = embed_dir / "kg"
    paths = dict(media)
    paths["kg_full"] = kg_dir / "kg_embeddings.parquet"
    for name in (*HELDOUT_MOVIE, "person_labels"):
        paths[f"kg_heldout_{name}"] = kg_dir / f"kg_heldout_{name}_embeddings.parquet"
    return paths


def seed_and_person_ids(kg_path: Path) -> Tuple[List[str], List[str]]:
    graph = load_kg_graph(kg_path)
    seeds = set()
    for subject, obj in graph.subject_objects(SCHEMA.abstract):
        m = TITLE_URI_RE.fullmatch(str(subject))
        if m and isinstance(obj, Literal) and (subject, RDF.type, SCHEMA.Movie) in graph:
            seeds.add(m.group(1))
    persons = set()
    for person in graph.subjects(RDF.type, SCHEMA.Person):
        m = NAME_URI_RE.fullmatch(str(person)) if isinstance(person, URIRef) else None
        if m and any(isinstance(o, Literal) and str(o).strip() for o in graph.objects(person, SCHEMA.description)):
            persons.add(m.group(1))
    return sorted(seeds), sorted(persons)


def per_entity(path: Path) -> Dict[str, np.ndarray]:
    ids, _, X = ep.load_parquet_embeddings(path)
    ids_agg, X_agg = ep.aggregate_per_entity(ids, X)
    return dict(zip(ids_agg.tolist(), X_agg.astype(np.float32)))


def text_per_source(path: Path, sources: Sequence[str]) -> Dict[str, Dict[str, np.ndarray]]:
    ids, fnames, X = ep.load_parquet_embeddings(path)
    out: Dict[str, Dict[str, np.ndarray]] = {}
    movie_sources = [s for s in sources if s != "bio"]
    if movie_sources:
        agg = ep.aggregate_text_by_predicate(ids, fnames, X, predicates=movie_sources)
        for source in movie_sources:
            key = f"text_{source}"
            ids_s, X_s = agg.get(key, (np.array([]), np.empty((0, X.shape[1]))))
            out[key] = dict(zip(ids_s.tolist(), X_s.astype(np.float32)))
        avg_ids, avg_X = ep.build_text_average({k: agg[k] for k in agg})
        out["text_avg"] = dict(zip(avg_ids.tolist(), avg_X.astype(np.float32)))
    if "bio" in sources:
        mask = np.array([ep.text_predicate_from_filename(f) == "bio" for f in fnames])
        ids_b, X_b = ep.aggregate_per_entity(ids[mask], X[mask]) if mask.any() else (np.array([]), X[:0])
        out["text_bio"] = dict(zip(ids_b.tolist(), X_b.astype(np.float32)))
    return out


def vector_column(ids: Sequence[str], vectors: Dict[str, np.ndarray]) -> pa.Array:
    dims = {v.shape[0] for v in vectors.values()}
    if len(dims) != 1:
        raise ValueError(f"inconsistent vector dimensions {dims}")
    dim = dims.pop()
    # list<float32> rather than fixed_size_list: Parquet does not read back
    # null entries of a fixed-size list column.
    present = [vectors.get(eid) for eid in ids]
    lengths = np.array([0 if v is None else dim for v in present], dtype=np.int32)
    offsets = pa.array(np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32))
    kept = [v for v in present if v is not None]
    values = pa.array(np.concatenate(kept).astype(np.float32) if kept else np.empty(0, np.float32))
    mask = pa.array([v is None for v in present])
    return pa.ListArray.from_arrays(offsets, values, mask=mask)


def build_table(ids: Sequence[str], columns: Dict[str, Dict[str, np.ndarray]]) -> pa.Table:
    data = {"entity_id": pa.array(list(ids), type=pa.string())}
    for name, vectors in columns.items():
        data[name] = vector_column(ids, vectors)
    return pa.table(data)


def check_text_avg(table: pa.Table, sources: Sequence[str]) -> dict:
    """``text_avg`` must equal the re-normalised mean of the non-null text columns."""
    cols = [f"text_{s}" for s in sources]
    worst, checked = 0.0, 0
    avg = table.column("text_avg").to_pylist()
    per = {c: table.column(c).to_pylist() for c in cols}
    for i, a in enumerate(avg):
        vecs = [np.asarray(per[c][i], dtype=np.float32) for c in cols if per[c][i] is not None]
        if a is None:
            if vecs:
                worst = float("inf")
            continue
        mean = np.mean(vecs, axis=0)
        mean /= np.linalg.norm(mean)
        worst = max(worst, float(np.max(np.abs(mean - np.asarray(a, dtype=np.float32)))))
        checked += 1
    return {"movies_checked": checked, "max_abs_difference": worst, "ok": worst < 1e-5}


def summary(table: pa.Table) -> dict:
    dims = {}
    for c in table.column_names[1:]:
        lengths = set(pc.list_value_length(table.column(c)).drop_null().to_pylist())
        dims[c] = lengths.pop() if len(lengths) == 1 else sorted(lengths)
    return {
        "rows": table.num_rows,
        "non_null": {c: table.num_rows - table.column(c).null_count for c in table.column_names[1:]},
        "dims": dims,
    }


def write(table: pa.Table, path: Path) -> int:
    pq.write_table(table, str(path), compression="zstd")
    return path.stat().st_size


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", choices=sorted(TEXT_SOURCES), required=True)
    ap.add_argument("--kg", type=Path, required=True, help="KG of that version (seed movies and person tier)")
    ap.add_argument("--embed-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("results/v12_merge/analysis_inputs"))
    ap.add_argument("--no-persons", action="store_true", help="v1.2: skip the person table")
    args = ap.parse_args(argv)

    paths = table_paths(args.embed_dir, args.version)
    seeds, persons = seed_and_person_ids(args.kg)
    sources = TEXT_SOURCES[args.version]
    with_persons = args.version == "v1.2" and not args.no_persons
    args.out_dir.mkdir(parents=True, exist_ok=True)

    loaded = {m: per_entity(paths[m]) for m in ("image", "video", "audio")}
    text = text_per_source(paths["text"], (*sources, "bio") if with_persons else sources)
    kg = {name: per_entity(paths[name]) for name in ("kg_full", *(f"kg_heldout_{h}" for h in HELDOUT_MOVIE))}

    movie_cols: Dict[str, Dict[str, np.ndarray]] = {
        **loaded,
        **{f"text_{s}": text[f"text_{s}"] for s in sources},
        "text_avg": text["text_avg"],
        **kg,
    }
    movie_table = build_table(seeds, movie_cols)
    suffix = "" if args.version == "v1.2" else "_v11"
    movie_path = args.out_dir / f"seed_movie_embeddings{suffix}.parquet"
    report = {
        "version": args.version,
        "kg": str(args.kg),
        "inputs": {k: str(v) for k, v in paths.items() if v.exists()},
        "text_sources": list(sources),
        "seed_movies": len(seeds),
        "movie_table": {
            "path": str(movie_path),
            **summary(movie_table),
            "text_avg_check": check_text_avg(movie_table, sources),
            "bytes": write(movie_table, movie_path),
        },
    }

    if with_persons:
        person_cols = {
            "image": loaded["image"],
            "video": loaded["video"],
            "text_bio": text["text_bio"],
            "kg_full": kg["kg_full"],
            "kg_heldout_person_labels": per_entity(paths["kg_heldout_person_labels"]),
        }
        person_table = build_table(persons, person_cols)
        person_path = args.out_dir / "person_embeddings.parquet"
        size = write(person_table, person_path)
        files = {str(person_path): size}
        if size >= PERSON_TABLE_LIMIT_BYTES:
            person_path.unlink()
            files = {}
            for col in person_table.column_names[1:]:
                part = args.out_dir / f"person_embeddings_{col}.parquet"
                files[str(part)] = write(person_table.select(["entity_id", col]), part)
        report["person_tier"] = len(persons)
        report["person_table"] = {"files": files, **summary(person_table)}

    report_path = args.out_dir / f"export_report{suffix}.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    ok = report["movie_table"]["text_avg_check"]["ok"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
