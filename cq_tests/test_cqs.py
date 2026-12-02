"""Competency-question suite: every CQ on every seed movie returns the expected number of rows.

    pip install pyoxigraph pytest
    IMDB4M_KG=/path/to/imdb_kg_v1.2.ttl.gz pytest cq_tests -q

One case per row of ``expected_counts.csv`` (``cq, movie, n_results``; generated from the released graph by
``scripts/w7/cq_expected_counts.py``). The queries are read from the CQ file (``cq_queries.queries_path``), so
new CQs are added by appending them to that file and regenerating the expected counts.
"""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from cq_queries import bind_movie, movie_iri, parse_sparql_queries, query_id, queries_path

EXPECTED = Path(__file__).resolve().parent / "expected_counts.csv"
QUERIES = {query_id(name): q for name, q in parse_sparql_queries(queries_path()).items()}

with open(EXPECTED, newline="") as fh:
    CASES = [(r["cq"], r["movie"], int(r["n_results"])) for r in csv.DictReader(fh)]


def test_expected_counts_cover_every_query():
    assert sorted({cq for cq, _, _ in CASES}) == sorted(QUERIES)
    movies = {cq: {m for c, m, _ in CASES if c == cq} for cq in QUERIES}
    assert len({frozenset(v) for v in movies.values()}) == 1, "every CQ must have the same movies"


@pytest.mark.parametrize("cq,movie,expected", CASES, ids=[f"{c}-{m}" for c, m, _ in CASES])
def test_cq(store, cq, movie, expected):
    n = sum(1 for _ in store.query(bind_movie(QUERIES[cq], [movie_iri(movie)])))
    assert n == expected
