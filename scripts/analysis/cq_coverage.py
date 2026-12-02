#!/usr/bin/env python3
"""CQ coverage per tier: for every CQ of ``QA/sparql_queries.txt``, how many seed movies and how many context movies
it answers (``results/cq_coverage/coverage.csv``).

* **Seed tier:** the 376 seed movies (``data/movies/tt*``), which are the typed movies with ``schema:abstract``.
* **Context tier:** the typed movies (``?m a schema:Movie``) without ``schema:abstract``.

A movie is covered by a CQ when the CQ, bound to that movie, returns at least one row. Each CQ is run once with
``?movie`` unbound and projected to ``SELECT DISTINCT ?movie``; the set of movies equals the set of movies whose
bound query is non-empty, which is checked on the seed tier against ``cq_tests/expected_counts.csv``.

Also checked (``checks.json``): Q3 (the title-page cast, decision #36) answers no context movie; the context movies
that Q22 (characters, through performance roles) and Q7 miss are the same set and have neither
``schema:datePublished`` nor ``schema:actor``; the seed movies without a Q22 answer are those without a
``schema:PerformanceRole``; and how many seed movies without a Q21 answer have no ``schema:audio``. Exits 1 if a
check fails.

    python3 -m scripts.analysis.cq_coverage
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pyoxigraph as ox

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from cq_tests.cq_queries import load_store, movie_iri, parse_sparql_queries, query_id  # noqa: E402
from scripts.v12.build_kg_v12 import git_commit, sha256  # noqa: E402
from scripts.v12.qa_v12 import seed_movies  # noqa: E402
from scripts.w7.manifest import rel  # noqa: E402

PREFIXES = "PREFIX schema: <http://schema.org/>\n"
TYPED = PREFIXES + "SELECT DISTINCT ?m WHERE { ?m a schema:Movie }"
WITH_ABSTRACT = PREFIXES + "SELECT DISTINCT ?m WHERE { ?m a schema:Movie ; schema:abstract ?a }"
HAS = PREFIXES + "SELECT DISTINCT ?m WHERE { ?m a schema:Movie ; schema:%s ?o }"
WITH_ROLE = PREFIXES + "SELECT DISTINCT ?m WHERE { ?m a schema:Movie ; schema:actor ?r . ?r a schema:PerformanceRole }"


def movies_answered(store, query: str) -> set:
    """The movies for which ``query`` (written with ``?movie`` unbound) returns at least one row."""
    distinct = re.sub(r"SELECT[^\n]*\n", "SELECT DISTINCT ?movie\n", query, count=1)
    return {row["movie"].value for row in store.query(distinct)}


def column(store, query: str) -> set:
    return {row["m"].value for row in store.query(query)}


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:.1f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", type=Path, default=REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz")
    ap.add_argument("--queries", type=Path, default=REPO / "QA/sparql_queries.txt")
    ap.add_argument("--expected-counts", type=Path, default=REPO / "cq_tests/expected_counts.csv")
    ap.add_argument("--out-dir", type=Path, default=REPO / "results/cq_coverage")
    args = ap.parse_args(argv)
    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")

    queries = {query_id(name): q for name, q in parse_sparql_queries(args.queries).items()}
    store = load_store(args.kg)
    seeds = {movie_iri(tt) for tt in seed_movies()}
    typed = column(store, TYPED)
    context = typed - column(store, WITH_ABSTRACT)

    with open(args.expected_counts, newline="") as fh:
        suite = {}
        for r in csv.DictReader(fh):
            suite.setdefault(r["cq"], set())
            if int(r["n_results"]) > 0:
                suite[r["cq"]].add(movie_iri(r["movie"]))

    rows, answered, suite_mismatch = [], {}, {}
    for cq, q in queries.items():
        answered[cq] = movies_answered(store, q)
        seed_succ = len(answered[cq] & seeds)
        context_succ = len(answered[cq] & context)
        if suite.get(cq) != answered[cq] & seeds:
            suite_mismatch[cq] = len(suite.get(cq, set()) ^ (answered[cq] & seeds))
        rows.append({"cq": cq, "seed_succ": seed_succ, "seed_empty": len(seeds) - seed_succ,
                     "seed_pct": pct(seed_succ, len(seeds)), "context_succ": context_succ,
                     "context_pct": pct(context_succ, len(context))})

    has_date, has_actor, has_audio = (column(store, HAS % p) for p in ("datePublished", "actor", "audio"))
    with_role = column(store, WITH_ROLE)
    missed_q22, missed_q7 = context - answered["Q22"], context - answered["Q7"]
    q22_seed_empty = seeds - answered["Q22"]
    q21_empty = seeds - answered["Q21"] if "Q21" in answered else set()
    q1_q18 = [r for r in rows if int(r["cq"][1:]) <= 18]
    checks = {
        "graph_sha256": sha256(args.kg),
        "typed_movies": len(typed), "seed_movies": len(seeds), "context_movies": len(context),
        "seeds_are_typed_with_abstract": seeds == typed - context,
        "seed_sets_equal_cq_suite": not suite_mismatch, "seed_set_differences_by_cq": suite_mismatch,
        "q1_q18_seed_nonempty": sum(r["seed_succ"] for r in q1_q18),
        "q1_q18_seed_empty": sum(r["seed_empty"] for r in q1_q18),
        "context_q3": len(answered["Q3"] & context),
        "context_missed_q22": len(missed_q22), "context_missed_q7": len(missed_q7),
        "context_missed_q22_equals_q7": missed_q22 == missed_q7,
        "context_missed_have_no_date_and_no_actor": not (missed_q22 | missed_q7) & (has_date | has_actor),
        "context_missed_examples": sorted(missed_q22)[:5],
        "q22_seed_empty": len(q22_seed_empty),
        "q22_seed_empty_equals_seeds_without_role": q22_seed_empty == seeds - with_role,
        "q22_seed_empty_movies": sorted(q22_seed_empty),
        "q21_seed_empty": len(q21_empty),
        "q21_seed_empty_without_audio": len(q21_empty - has_audio),
        "q21_seed_empty_with_audio_examples": sorted(q21_empty & has_audio)[:5],
    }
    ok = (checks["seeds_are_typed_with_abstract"] and checks["seed_sets_equal_cq_suite"]
          and checks["context_q3"] == 0 and checks["context_missed_q22_equals_q7"]
          and checks["context_missed_have_no_date_and_no_actor"]
          and checks["q22_seed_empty_equals_seeds_without_role"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "coverage.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    checks_path = args.out_dir / "checks.json"
    checks_path.write_text(json.dumps(checks, indent=2) + "\n")
    manifest = {
        "task": "cq-coverage",
        "git_commit": git_commit(),
        "command": "python3 -m scripts.analysis.cq_coverage " + " ".join(argv or sys.argv[1:]),
        "inputs": [{"path": rel(p), "sha256": sha256(p)} for p in (args.kg, args.queries, args.expected_counts)],
        "outputs": [rel(out), rel(checks_path)],
        "seeds": {"global": None, "note": "deterministic; no randomness"},
        "machine": "laptop",
        "gpu": "none",
        "started": started,
        "runtime_seconds": round(time.time() - t0, 1),
        "library_versions": {"python": platform.python_version(), "pyoxigraph": ox.__version__},
    }
    (args.out_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for r in rows:
        print(",".join(str(v) for v in r.values()))
    print(json.dumps(checks, indent=1))
    print("CHECKS:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
