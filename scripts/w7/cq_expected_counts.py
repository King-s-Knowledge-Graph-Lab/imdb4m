#!/usr/bin/env python3
"""W7a-1: the expected result counts of the CQ suite (``cq_tests/expected_counts.csv``).

Runs every CQ of ``QA/sparql_queries.txt`` on every seed movie of the released graph, bound with
``cq_tests.cq_queries.bind_movie`` as in Step 4 (``scripts/v12/qa_v12.py``), with two engines: pyoxigraph (the
suite's engine) and rdflib (Step 4's engine). Writes the counts, the empty CQ-movie pairs with the movie title
(``results/w7/cq_empty_pairs.csv``) and ``results/w7/cq_checks.json``, and exits 1 unless

* the two engines give the same count for every pair;
* the number of non-empty pairs is ``--expected-nonempty`` of ``len(CQs) x len(movies)`` (Step 4: 6,722 of 6,768
  for Q1-Q18; with the small-jobs CQs Q19-Q21 and Q22 (decision #36): 8,185 of 8,272);
* the counts equal Step 4's ``v1.2_kg`` column of ``results/v12_merge/qa/sparql_rows_per_movie.tsv``, except for
  the CQs in ``--changed`` (Q19-Q22, which Step 4 did not have); their differences from Step 4 are reported, not
  failed.

    python -m scripts.w7.cq_expected_counts
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import pyoxigraph as ox
import rdflib

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from cq_tests.cq_queries import bind_movie, load_store, movie_iri, parse_sparql_queries, query_id  # noqa: E402
from scripts.utils.imdb_iri import canonical_imdb_iri  # noqa: E402
from scripts.utils.kg_io import load_kg  # noqa: E402
from scripts.v12.qa_v12 import seed_movies  # noqa: E402
from scripts.w7.manifest import write_entry  # noqa: E402

TITLE_QUERY = "SELECT (MIN(STR(?name)) AS ?title) WHERE { <%s> <http://schema.org/name> ?name }"


def count_all(run, queries: dict, movies: list) -> dict:
    """``{(cq, tt): n_rows}``; ``run(query) -> iterable of rows``."""
    return {(cq, tt): sum(1 for _ in run(bind_movie(q, [movie_iri(tt)]))) for cq, q in queries.items() for tt in movies}


def step4_counts(path: Path) -> dict:
    with open(path, newline="") as fh:
        return {(r["query"], r["movie"]): int(r["v1.2_kg"]) for r in csv.DictReader(fh, delimiter="\t")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", type=Path, default=REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz")
    ap.add_argument("--queries", type=Path, default=REPO / "QA/sparql_queries.txt")
    ap.add_argument("--step4", type=Path, default=REPO / "results/v12_merge/qa/sparql_rows_per_movie.tsv")
    ap.add_argument("--expected-nonempty", type=int, default=8185)
    ap.add_argument("--changed", default="Q19,Q20,Q21,Q22",
                    help="comma-separated CQs not compared with Step 4 (changed or added after it)")
    ap.add_argument("--out", type=Path, default=REPO / "cq_tests/expected_counts.csv")
    ap.add_argument("--results-dir", type=Path, default=REPO / "results/w7")
    args = ap.parse_args(argv)
    t0 = time.time()

    queries = {query_id(name): q for name, q in parse_sparql_queries(args.queries).items()}
    movies = seed_movies()
    iri_mismatch = [tt for tt in movies if movie_iri(tt) != canonical_imdb_iri(tt)]
    timings = {}

    t = time.time()
    store = load_store(args.kg)
    timings["pyoxigraph_load"] = time.time() - t
    t = time.time()
    ox_counts = count_all(store.query, queries, movies)
    timings["pyoxigraph_queries"] = time.time() - t
    titles = {tt: next(iter(store.query(TITLE_QUERY % movie_iri(tt))))["title"].value for tt in movies}
    del store

    t = time.time()
    g = load_kg(args.kg)
    timings["rdflib_load"] = time.time() - t
    t = time.time()
    rdf_counts = count_all(g.query, queries, movies)
    timings["rdflib_queries"] = time.time() - t
    del g

    engine_diff = [(cq, tt, ox_counts[cq, tt], rdf_counts[cq, tt]) for cq, tt in ox_counts
                   if ox_counts[cq, tt] != rdf_counts[cq, tt]]
    step4 = step4_counts(args.step4)
    changed = set(args.changed.split(",")) if args.changed else set()
    all_step4_diff = [(cq, tt, ox_counts[cq, tt], step4.get((cq, tt))) for cq, tt in ox_counts
                      if ox_counts[cq, tt] != step4.get((cq, tt))]
    step4_diff = [d for d in all_step4_diff if d[0] not in changed]
    changed_diff = [d for d in all_step4_diff if d[0] in changed and d[3] is not None]
    nonempty = sum(1 for n in ox_counts.values() if n > 0)
    empty = [(cq, tt, titles[tt]) for cq, tt in ox_counts if ox_counts[cq, tt] == 0]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("cq", "movie", "n_results"))
        w.writerows((cq, tt, n) for (cq, tt), n in ox_counts.items())
    args.results_dir.mkdir(parents=True, exist_ok=True)
    empty_path = args.results_dir / "cq_empty_pairs.csv"
    with open(empty_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("cq", "question", "movie", "title"))
        names = {query_id(n): n.split(":", 1)[1].strip() for n in parse_sparql_queries(args.queries)}
        w.writerows((cq, names[cq], tt, title) for cq, tt, title in empty)

    checks = {
        "pairs": len(ox_counts), "queries": len(queries), "movies": len(movies),
        "nonempty": nonempty, "expected_nonempty": args.expected_nonempty,
        "nonempty_ok": nonempty == args.expected_nonempty,
        "empty_by_cq": {cq: sum(1 for c, _, _ in empty if c == cq) for cq in queries if any(c == cq for c, _, _ in empty)},
        "engines_identical": not engine_diff, "engine_differences": engine_diff,
        "step4_identical": not step4_diff, "step4_differences": step4_diff,
        "changed_cqs": sorted(changed, key=lambda c: int(c[1:])),
        "changed_cqs_not_in_step4": sorted({cq for cq in changed if not any(k[0] == cq for k in step4)},
                                           key=lambda c: int(c[1:])),
        "changed_cqs_step4_pairs_differing": {cq: sum(1 for d in changed_diff if d[0] == cq)
                                              for cq in sorted(changed) if any(d[0] == cq for d in changed_diff)},
        "changed_cqs_total_rows_now_vs_step4": {cq: [sum(n for (c, _), n in ox_counts.items() if c == cq),
                                        sum(n for (c, _), n in step4.items() if c == cq)]
                                   for cq in sorted(changed) if any(k[0] == cq for k in step4)},
        "movie_iri_equals_canonical_imdb_iri": not iri_mismatch,
        "timings_seconds": {k: round(v, 1) for k, v in timings.items()},
    }
    checks_path = args.results_dir / "cq_checks.json"
    checks_path.write_text(json.dumps(checks, indent=2) + "\n")
    ok = checks["nonempty_ok"] and not engine_diff and not step4_diff and not iri_mismatch
    write_entry("cq_expected_counts", "python -m scripts.w7.cq_expected_counts " + " ".join(argv or sys.argv[1:]),
                [args.kg, args.queries, args.step4], [args.out, empty_path, checks_path], t0, time.time() - t0,
                {"pyoxigraph": ox.__version__, "rdflib": rdflib.__version__},
                runtime_seconds_by_part=checks["timings_seconds"])
    print(json.dumps({k: v for k, v in checks.items() if not k.endswith("differences")}, indent=1))
    print("CHECKS:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
