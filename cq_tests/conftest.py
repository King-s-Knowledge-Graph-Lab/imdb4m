"""Session fixture of the CQ suite: the released graph in an in-memory ``pyoxigraph.Store``.

The graph path is ``IMDB4M_KG`` (``cq_queries.kg_path``). The tests are skipped, not failed, if the graph or
``pyoxigraph`` is absent.
"""
from __future__ import annotations

import time

import pytest

from cq_queries import kg_path, load_store


@pytest.fixture(scope="session")
def store():
    pytest.importorskip("pyoxigraph", reason="pip install pyoxigraph to run the CQ suite")
    path = kg_path()
    if not path.exists():
        pytest.skip(f"IMDB4M graph not found at {path}; set IMDB4M_KG to the downloaded imdb_kg_v1.2.ttl.gz")
    t = time.time()
    s = load_store(path)
    print(f"\nloaded {len(s):,} triples from {path} in {time.time() - t:.1f} s")
    return s
