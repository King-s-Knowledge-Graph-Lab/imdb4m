#!/usr/bin/env python3
"""Step 4 of the v1.2 merge: re-run the QA validation on the merged KG.

The v1.1 validation ran every query on the per-movie TTL files (`data/movies/<tt>/movie_html/<tt>.ttl` for the
18 SPARQL queries, `data/sample/<tt>/movie_html/<tt>.ttl` for the QA extractor). On a whole KG the queries need
`?movie` bound to the movie, so this script injects `VALUES ?movie { ... }` into each query:

* v1.2 KG: the canonical IRI of the movie;
* v1.1 KG: both IRI forms of the movie (with and without the trailing slash), i.e. the union of the two copies.

Part 1 counts, per query, the seed movies with a non-empty result (`scripts/analysis/run_sparql_analysis.py`
definitions). Part 2 extracts the KG answers of `QA/qa_extractor.py` for the 20 QA movies and scores them with
`QA/evaluate_qa.py` against the unchanged `QA/QA_gold.json`. Outputs go to results/v12_merge/qa/.

    python -m scripts.v12.qa_v12
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import platform
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import rdflib
from rdflib import Graph

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from cq_tests.cq_queries import QUERY_NUMBER, bind_movie, parse_sparql_queries  # noqa: E402
from QA import evaluate_qa, qa_extractor  # noqa: E402
from scripts.utils.imdb_iri import canonical_imdb_iri  # noqa: E402
from scripts.utils.kg_io import load_kg  # noqa: E402
from scripts.v12.build_kg_v12 import git_commit, sha256  # noqa: E402


def movie_iris(tt: str, version: str) -> list[str]:
    canonical = canonical_imdb_iri(tt)
    return [canonical] if version == "v1.2" else [canonical, canonical.rstrip("/")]


def seed_movies() -> list[str]:
    return sorted(d.name for d in (REPO / "data/movies").iterdir() if d.is_dir() and re.fullmatch(r"tt\d+", d.name))


def sparql_coverage_files(queries: dict, movies: list[str]) -> dict:
    """The v1.1 definition: every query on every per-movie TTL file."""
    rows = {}
    for tt in movies:
        g = Graph()
        g.parse(REPO / f"data/movies/{tt}/movie_html/{tt}.ttl", format="turtle")
        rows[tt] = {name: len(list(g.query(q))) for name, q in queries.items()}
    return rows


def sparql_coverage_kg(g: Graph, queries: dict, movies: list[str], version: str) -> dict:
    rows = {}
    for tt in movies:
        iris = movie_iris(tt, version)
        rows[tt] = {name: len(list(g.query(bind_movie(q, iris)))) for name, q in queries.items()}
    return rows


def summarise_coverage(rows: dict, queries: dict) -> dict:
    per_query = {}
    for name in sorted(queries, key=lambda n: int(QUERY_NUMBER.search(n).group(1))):
        success = sum(1 for tt in rows if rows[tt][name] > 0)
        per_query[name] = {"success": success, "empty": len(rows) - success}
    total = sum(v["success"] for v in per_query.values())
    return {"per_query": per_query, "success": total, "total": len(rows) * len(queries),
            "coverage_pct": 100 * total / (len(rows) * len(queries))}


def qa_answers_kg(g: Graph, movies: list[str], version: str) -> dict:
    out = {}
    for tt in movies:
        iris = movie_iris(tt, version)
        out[tt] = {q: qa_extractor.run_sparql_query(g, bind_movie(query, iris))
                   for q, query in qa_extractor.SPARQL_QUERIES.items()}
    return out


def run_evaluation(pred_path: Path, gold_path: Path, csv_path: Path, log_path: Path) -> dict:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        evaluate_qa.evaluate(pred_path, gold_path, csv_path, threshold=0.8)
    log_path.write_text(buf.getvalue())
    with open(csv_path, newline="", encoding="utf-8") as fh:
        return {row["Question"]: row for row in csv.DictReader(fh)}


def answer_diff(old: list, new: list) -> dict:
    as_key = lambda v: json.dumps(v, ensure_ascii=False)  # noqa: E731
    o, n = {as_key(v) for v in old}, {as_key(v) for v in new}
    return {"removed": sorted(json.loads(k) for k in o - n), "added": sorted(json.loads(k) for k in n - o)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg-v11", type=Path, default=REPO / "KG/imdb_kg_cleaned.ttl")
    ap.add_argument("--kg-v12", type=Path, default=REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl")
    ap.add_argument("--out-dir", type=Path, default=REPO / "results/v12_merge/qa")
    args = ap.parse_args(argv)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")

    queries = parse_sparql_queries(str(REPO / "QA/sparql_queries.txt"))
    movies = seed_movies()
    gold_path = REPO / "QA/QA_gold.json"
    qa_movies = sorted(json.loads(gold_path.read_text()))
    timings = {}

    t = time.time()
    rows = {"v1.1_files": sparql_coverage_files(queries, movies)}
    qa = {"v1.1_files": json.loads((REPO / "QA/qa_kg.json").read_text())}
    qa["v1.1_files_rerun"] = {tt: qa_extractor.extract_from_ttl(tt) for tt in qa_movies}
    timings["v1.1_files"] = round(time.time() - t, 1)
    for version, path in (("v1.1_kg", args.kg_v11), ("v1.2_kg", args.kg_v12)):
        t = time.time()
        g = load_kg(path)
        tag = "v1.2" if version == "v1.2_kg" else "v1.1"
        rows[version] = sparql_coverage_kg(g, queries, movies, tag)
        qa[version] = qa_answers_kg(g, qa_movies, tag)
        del g
        timings[version] = round(time.time() - t, 1)

    coverage = {k: summarise_coverage(v, queries) for k, v in rows.items()}
    (out / "sparql_coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    with open(out / "sparql_rows_per_movie.tsv", "w") as fh:
        fh.write("movie\tquery\t" + "\t".join(rows) + "\n")
        for tt in movies:
            for name in queries:
                fh.write(f"{tt}\t{name.split(':')[0]}\t" + "\t".join(str(rows[k][tt][name]) for k in rows) + "\n")

    evaluation = {}
    for key in ("v1.1_files", "v1.1_kg", "v1.2_kg"):
        pred_path = out / f"qa_kg_{key}.json"
        if key != "v1.1_files":
            pred_path.write_text(json.dumps(qa[key], indent=2, ensure_ascii=False) + "\n")
        else:
            pred_path = REPO / "QA/qa_kg.json"
        evaluation[key] = run_evaluation(pred_path, gold_path, out / f"evaluation_results_{key}.csv",
                                         out / f"evaluate_qa_{key}.log")

    rerun_equal = qa["v1.1_files_rerun"] == qa["v1.1_files"]
    diffs = {}
    for tt in qa_movies:
        for q in qa_extractor.QUESTIONS:
            d = answer_diff(qa["v1.1_files"][tt][q], qa["v1.2_kg"][tt][q])
            if d["removed"] or d["added"]:
                diffs.setdefault(q, {})[tt] = d
    (out / "qa_answer_differences_v1.1_vs_v1.2.json").write_text(json.dumps(diffs, indent=2, ensure_ascii=False) + "\n")

    summary = {
        "sparql_coverage": {k: {"success": v["success"], "total": v["total"], "coverage_pct": v["coverage_pct"]}
                            for k, v in coverage.items()},
        "qa_overall": {k: evaluation[k]["OVERALL"] for k in evaluation},
        "qa_extractor_rerun_on_files_equals_QA_qa_kg_json": rerun_equal,
        "questions_with_answer_differences": {q: len(v) for q, v in diffs.items()},
    }
    (out / "qa_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    manifest = {
        "task": "v12-merge step 4: QA validation",
        "git_commit": git_commit(),
        "command": "python -m scripts.v12.qa_v12 " + " ".join(argv if argv is not None else sys.argv[1:]),
        "inputs": [{"path": str(p.relative_to(REPO)), "sha256": sha256(p)} for p in
                   (args.kg_v11, args.kg_v12, REPO / "QA/sparql_queries.txt", gold_path, REPO / "QA/qa_kg.json")],
        "outputs": sorted(str(p.relative_to(REPO)) for p in out.iterdir() if p.name != "run_manifest.json"),
        "seeds": {"global": None, "note": "deterministic; no randomness"},
        "machine": "laptop",
        "gpu": "none",
        "started": started,
        "runtime_seconds": round(time.time() - t0, 1),
        "runtime_seconds_by_part": timings,
        "library_versions": {"python": platform.python_version(), "rdflib": rdflib.__version__},
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
