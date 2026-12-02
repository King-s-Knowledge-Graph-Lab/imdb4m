"""Load the KG from Turtle or gzip-compressed Turtle (``.ttl.gz``)."""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Optional

from rdflib import Graph


def load_kg(path: str | Path, graph: Optional[Graph] = None) -> Graph:
    """Parse ``path`` into ``graph`` (a new Graph by default); ``.gz`` files are decompressed on the fly."""
    path = Path(path)
    g = graph if graph is not None else Graph()
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as fh:
            g.parse(source=fh, format="turtle")
    else:
        g.parse(str(path), format="turtle")
    return g
