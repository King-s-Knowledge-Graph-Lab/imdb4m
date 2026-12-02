#!/usr/bin/env python3
"""W10 Part C: pseudonymised review authors.

    python -m scripts.w10.pseudonymise [--kg data/kg/v1.2/imdb_kg_v1.2.ttl.gz]

Each username of a review author (``schema:name`` of a ``schema:Person`` blank node that is the ``schema:author`` of a
``schema:Review``) becomes ``IMDb user N``. The authors are ordered by the IRI of the reviewed movie, then by the
position of the review in the graph's serialisation (the deterministic Turtle of ``scripts/v12/turtle_writer.py``,
read from the file), and N counts the distinct usernames in that order: a username that wrote several reviews keeps
one label, which keeps the mapping one to one on literal nodes. Nothing else on the node changes (Part D applies the
mapping).

Writes ``<private>/pseudonyms.json`` (username -> label, with the order) and ``results/w10/pseudonyms_summary.json``
(counts and the SHA-256 of the private file). Marker: ``pseudonymise``.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rdflib import Graph, Literal, URIRef

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.w10 import common as c  # noqa: E402

LABEL = "IMDb user {n}"
PSEUDONYMS_FILE = "pseudonyms.json"
SUBJECT_LINE = re.compile(r"^<(https?://www\.imdb\.com/title/tt\d+/?)>$")
AUTHOR_OPEN = re.compile(r"^\s+schema:author \[$")
PERSON_TYPE = re.compile(r"^\s+a <http://schema\.org/Person> ;$")
NAME_LINE = re.compile(r"^\s+schema:name (.+?)\s*$")


def parse_literal(n3: str) -> Literal:
    g = Graph()
    g.parse(data=f"@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n<urn:s> <urn:p> {n3} .", format="turtle")
    return next(iter(g.objects()))


def serialisation_order(kg: Path) -> List[Tuple[str, Literal]]:
    """``[(movie IRI, username literal)]`` in the order of the Turtle file: each ``schema:author [ a schema:Person ;
    schema:name ... ]`` block inside the block of a movie subject."""
    out = []
    movie = None
    state = 0
    opener = gzip.open if str(kg).endswith(".gz") else open
    with opener(kg, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            m = SUBJECT_LINE.match(line)
            if m:
                movie, state = m.group(1), 0
                continue
            if line and not line[0].isspace():
                movie, state = None, 0
                continue
            if movie is None:
                continue
            if state == 0 and AUTHOR_OPEN.match(line):
                state = 1
            elif state == 1:
                state = 2 if PERSON_TYPE.match(line) else 0
            elif state == 2:
                m = NAME_LINE.match(line)
                if m:
                    out.append((movie, parse_literal(m.group(1))))
                state = 0
    return out


def graph_authors(g) -> List[Tuple[str, Literal]]:
    """``[(movie IRI, username)]`` from the graph: the reviewed movie of each review with a Person author."""
    types = c.types_of(g)
    out = []
    for author, reviews in c.review_authors(g, types).items():
        for review in reviews:
            movies = {str(m) for m in g.objects(review, c.S_ITEM_REVIEWED) if isinstance(m, URIRef)}
            movies |= {str(m) for m in g.subjects(c.S_REVIEW, review) if isinstance(m, URIRef)}
            if len(movies) != 1:
                raise SystemExit(f"a review has {len(movies)} reviewed movies")
            for name in g.objects(author, c.S_NAME):
                out.append((next(iter(movies)), name))
    return out


def assign(order: List[Tuple[str, Literal]]) -> Dict[Literal, str]:
    """Labels in the order: movie IRI, then position in the serialisation (``order`` is in file order)."""
    pos = {i: (movie, i) for i, (movie, _) in enumerate(order)}
    labels: Dict[Literal, str] = {}
    for i in sorted(pos, key=lambda i: pos[i]):
        name = order[i][1]
        if name not in labels:
            labels[name] = LABEL.format(n=len(labels) + 1)
    return labels


def run(kg: Path, root: Path, out_dir: Path) -> Dict:
    g = c.load_graph(kg)
    order = serialisation_order(kg)
    from collections import Counter

    in_graph = Counter(graph_authors(g))
    in_file = Counter(order)
    if in_graph != in_file:
        raise SystemExit(f"the serialisation scan found {sum(in_file.values())} authors, the graph "
                         f"{sum(in_graph.values())}; they differ")
    labels = assign(order)
    existing = {str(o) for o in g.objects() if isinstance(o, Literal)}
    clashes = sorted(v for v in labels.values() if v in existing)
    if clashes:
        raise SystemExit(f"{len(clashes)} labels already occur as literals of the graph")
    entries = [{"username": str(k), "label": v, "language": k.language, "datatype": str(k.datatype or "")}
               for k, v in labels.items()]
    reviews_per_name = Counter(name for _, name in order)
    priv = {"kg_sha256": c.sha256_file(kg), "rule": "movie IRI, then position in the serialisation; one label per "
            "distinct username", "entries": entries}
    path = root / PSEUDONYMS_FILE
    c.atomic_write_json(path, priv)
    summary = {"kg_sha256": priv["kg_sha256"], "author_nodes": len(order), "usernames": len(labels),
               "labels": f"{LABEL.format(n=1)} .. {LABEL.format(n=len(labels))}",
               "usernames_with_several_reviews": sum(1 for v in reviews_per_name.values() if v > 1),
               "max_reviews_per_username": max(reviews_per_name.values()),
               "pseudonyms_sha256": c.sha256_file(path), "pseudonyms_path": "<private>/" + PSEUDONYMS_FILE}
    c.atomic_write_json(out_dir / "pseudonyms_summary.json", summary)
    c.write_marker("pseudonymise", {"pseudonyms_sha256": summary["pseudonyms_sha256"], "usernames": len(labels)}, root)
    return summary


def load_pseudonyms(root: Path) -> Dict[Literal, Literal]:
    m = c.require_marker("pseudonymise", root)
    path = root / PSEUDONYMS_FILE
    if c.sha256_file(path) != m["pseudonyms_sha256"]:
        raise SystemExit(f"{path} differs from the one the pseudonymise marker records")
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for e in data["entries"]:
        dt = URIRef(e["datatype"]) if e["datatype"] else None
        out[Literal(e["username"], lang=e["language"], datatype=dt)] = Literal(e["label"], lang=e["language"],
                                                                                datatype=dt)
    return out


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", type=Path, default=c.KG)
    ap.add_argument("--out-dir", type=Path, default=c.RESULTS)
    args = ap.parse_args(argv)
    summary = run(args.kg.resolve(), c.private_dir(), args.out_dir)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
