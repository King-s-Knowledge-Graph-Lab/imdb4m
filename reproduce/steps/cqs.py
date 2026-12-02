"""The 22 CQs on the 376 seed movies (the expected counts of ``cq/expected_counts.csv``) and their coverage per tier
(Table tab:sparql-coverage), with the definitions of ``cq_tests/`` and ``scripts/analysis/cq_coverage.py``.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict

from reproduce.package import GRAPH, Package

PREFIXES = "PREFIX schema: <http://schema.org/>\n"


def run(pkg: Package, out_dir: Path, modes: set) -> Dict:
    from cq_tests.cq_queries import bind_movie, load_store, movie_iri, parse_sparql_queries, query_id
    from scripts.analysis.cq_coverage import HAS, TYPED, WITH_ABSTRACT, WITH_ROLE, column, movies_answered

    store = load_store(pkg.path(GRAPH))
    queries = {query_id(name): q for name, q in parse_sparql_queries(pkg.path("cq/sparql_queries.txt")).items()}
    expected = defaultdict(dict)
    with open(pkg.path("cq/expected_counts.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            expected[r["cq"]][r["movie"]] = int(r["n_results"])

    typed = column(store, TYPED)
    seeds = column(store, WITH_ABSTRACT)
    context = typed - seeds
    values: Dict = {"text:sec6/seed_movies": len(seeds), "text:sec6/context_movies": len(context)}
    succ_q1_q18 = empty_q1_q18 = 0
    full_q1_q18 = 0
    answered = {}
    for cq, q in queries.items():
        movies = expected.get(cq, {})
        counts = {tt: sum(1 for _ in store.query(bind_movie(q, [movie_iri(tt)]))) for tt in movies}
        values[f"cq:expected_counts/{cq}"] = sum(1 for tt, n in counts.items() if n == movies[tt])
        values[f"cq:movies/{cq}"] = len(movies)
        answered[cq] = movies_answered(store, q)
        succ = len(answered[cq] & seeds)
        if {movie_iri(tt) for tt, n in counts.items() if n > 0} != answered[cq] & seeds:
            values[f"cq:bound_equals_unbound/{cq}"] = False
        else:
            values[f"cq:bound_equals_unbound/{cq}"] = True
        k = f"tab:sparql-coverage/{cq}/"
        values[k + "succ"] = succ
        values[k + "empty"] = len(seeds) - succ
        values[k + "seed_pct"] = 100 * succ / len(seeds)
        if cq in ("Q7", "Q22"):
            values[k + "context_pct"] = 100 * len(answered[cq] & context) / len(context)
        if int(cq[1:]) <= 18:
            succ_q1_q18 += succ
            empty_q1_q18 += len(seeds) - succ
            full_q1_q18 += succ == len(seeds)
    k = "tab:sparql-coverage/overall/"
    values[k + "succ"] = succ_q1_q18
    values[k + "empty"] = empty_q1_q18
    values[k + "seed_pct"] = 100 * succ_q1_q18 / (succ_q1_q18 + empty_q1_q18)
    values[k + "context_pct"] = values["tab:sparql-coverage/Q7/context_pct"]
    has_audio = column(store, HAS % "audio")
    q21_empty = seeds - answered["Q21"]
    values.update({
        "text:sec6/cqs_q1_q18_answered_for_every_seed": full_q1_q18,
        "text:sec6/context_without_q7_or_q22": len(context - (answered["Q7"] & answered["Q22"])),
        "text:sec6/q21_empty_without_soundtrack": len(q21_empty - has_audio),
        "text:sec6/q21_empty_without_credit": len(q21_empty & has_audio),
        "text:sec6/q22_empty_equals_seeds_without_role": seeds - answered["Q22"] == seeds - column(store, WITH_ROLE),
    })
    return values
