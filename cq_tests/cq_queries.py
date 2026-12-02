"""Competency questions (CQs) of IMDB4M: parse the query file and bind a query to one movie.

Standard library only, so that the CQ suite runs with ``pip install pyoxigraph pytest``. The queries
(``QA/sparql_queries.txt``) are written for one movie with ``?movie`` unbound; ``bind_movie`` injects
``VALUES ?movie { <iri> }`` after ``WHERE {``.

Paths come from environment variables, with the repository layout as default:

* ``IMDB4M_KG``: the graph (``imdb_kg_v1.2.ttl.gz`` or the decompressed ``.ttl``);
  default ``data/kg/v1.2/imdb_kg_v1.2.ttl.gz``;
* ``IMDB4M_CQ_QUERIES``: the CQ file; default ``sparql_queries.txt`` next to this file if present
  (the Zenodo package), else ``QA/sparql_queries.txt``.
"""
from __future__ import annotations

import gzip
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
QUERY_NUMBER = re.compile(r"Q(\d+)")


def kg_path() -> Path:
    return Path(os.environ.get("IMDB4M_KG", REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz"))


def queries_path() -> Path:
    if "IMDB4M_CQ_QUERIES" in os.environ:
        return Path(os.environ["IMDB4M_CQ_QUERIES"])
    local = HERE / "sparql_queries.txt"
    return local if local.exists() else REPO / "QA/sparql_queries.txt"


def load_store(path: Path):
    """The graph at ``path`` (Turtle, ``.gz`` decompressed on the fly) in an in-memory ``pyoxigraph.Store``."""
    import pyoxigraph as ox

    store = ox.Store()
    if Path(path).suffix == ".gz":
        with gzip.open(path, "rb") as fh:
            store.bulk_load(fh, format=ox.RdfFormat.TURTLE)
    else:
        store.bulk_load(path=str(path), format=ox.RdfFormat.TURTLE)
    return store


def parse_sparql_queries(filepath: str | Path) -> dict[str, str]:
    """``{"Q1: Who directed the movie?": "<PREFIX lines>\\nSELECT ..."}``, in file order.

    The PREFIX block at the top of the file is prepended to every query; each query follows a comment line
    ``# Q<n>: <question>``.
    """
    content = Path(filepath).read_text()
    prefix_match = re.search(r"(PREFIX\s+\w+:\s*<[^>]+>\s*)+", content)
    prefixes = prefix_match.group(0) if prefix_match else ""
    query_pattern = r"#\s*(Q\d+:\s*[^\n]+)\s*\n(SELECT[\s\S]*?}\s*)(?=\n\s*#|\Z)"
    return {m.group(1).strip(): prefixes + "\n" + m.group(2).strip() for m in re.finditer(query_pattern, content)}


def query_id(name: str) -> str:
    """``"Q1: Who directed the movie?"`` -> ``"Q1"``."""
    return "Q" + QUERY_NUMBER.search(name).group(1)


def bind_movie(query: str, iris: list[str]) -> str:
    values = "VALUES ?movie { " + " ".join(f"<{iri}>" for iri in iris) + " }"
    head, sep, tail = query.partition("WHERE {")
    if not sep:
        raise ValueError("query without 'WHERE {'")
    return f"{head}WHERE {{\n    {values}{tail}"


def movie_iri(tt: str) -> str:
    """The canonical IRI of a movie in the v1.2 graph (``scripts/utils/imdb_iri.py``)."""
    return f"https://www.imdb.com/title/{tt}/"
