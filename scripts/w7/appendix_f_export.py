#!/usr/bin/env python3
"""Appendix F: the complete description of one movie in the final graph, as pretty Turtle.

The description of *Titanic* (tt0120338, default) = every triple whose subject is the movie or a blank node
reachable from it through blank nodes, plus the direct description (every triple with that subject) of each
``schema:ImageObject``, ``schema:VideoObject`` and ``schema:WebPage`` IRI that is an object of those triples.
Written with only the ``schema:`` and ``xsd:`` prefixes, together with the number of triples per predicate.
The Turtle is parsed back and must be isomorphic to the extracted triples.

    python -m scripts.w7.appendix_f_export
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pyoxigraph as ox
import rdflib
from rdflib.compare import isomorphic

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from cq_tests.cq_queries import load_store, movie_iri  # noqa: E402
from scripts.w7.manifest import write_entry  # noqa: E402

SCHEMA = "http://schema.org/"
XSD = "http://www.w3.org/2001/XMLSchema#"
RDF_TYPE = ox.NamedNode("http://www.w3.org/1999/02/22-rdf-syntax-ns#type")
MEDIA_CLASSES = tuple(ox.NamedNode(SCHEMA + c) for c in ("ImageObject", "VideoObject", "WebPage"))


def describe(store: ox.Store, movie: ox.NamedNode) -> Tuple[List[ox.Triple], Dict[str, int]]:
    """The triples of the description and the number of nodes of each part."""
    triples: List[ox.Triple] = []
    seen: Set = {movie}
    frontier = [movie]
    while frontier:
        node = frontier.pop()
        for q in store.quads_for_pattern(node, None, None):
            triples.append(ox.Triple(q.subject, q.predicate, q.object))
            if isinstance(q.object, ox.BlankNode) and q.object not in seen:
                seen.add(q.object)
                frontier.append(q.object)
    media = sorted({t.object for t in triples if isinstance(t.object, ox.NamedNode)
                    and any(True for _ in store.quads_for_pattern(t.object, RDF_TYPE, None)
                            if _.object in MEDIA_CLASSES)}, key=lambda n: n.value)
    by_class = Counter()
    for node in media:
        types = {q.object for q in store.quads_for_pattern(node, RDF_TYPE, None)} & set(MEDIA_CLASSES)
        by_class.update(t.value[len(SCHEMA):] for t in types)
        triples.extend(ox.Triple(q.subject, q.predicate, q.object) for q in store.quads_for_pattern(node, None, None))
    parts = {"movie_nodes": 1, "blank_nodes": len(seen) - 1, "media_nodes": len(media),
             **{f"media_{k}": v for k, v in sorted(by_class.items())}}
    return list(dict.fromkeys(triples)), parts


class ExactLiteral(rdflib.Literal):
    """A literal written with its lexical form as in the graph: bare (``42``) only if that is the lexical form."""

    def _literal_n3(self, use_plain=False, qname_callback=None):
        plain = super()._literal_n3(use_plain, qname_callback)
        if use_plain and self.datatype is not None and plain != str(self):
            return super()._literal_n3(False, qname_callback)
        return plain


def to_rdflib(term):
    if isinstance(term, ox.NamedNode):
        return rdflib.URIRef(term.value)
    if isinstance(term, ox.BlankNode):
        return rdflib.BNode(term.value)
    if term.language:
        return ExactLiteral(term.value, lang=term.language)
    if term.datatype.value == XSD + "string":
        return ExactLiteral(term.value)
    return ExactLiteral(term.value, datatype=rdflib.URIRef(term.datatype.value), normalize=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--movie", default="tt0120338")
    ap.add_argument("--kg", type=Path, default=REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz")
    ap.add_argument("--out-dir", type=Path, default=REPO / "results/w7")
    ap.add_argument("--no-manifest", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()

    store = load_store(args.kg)
    triples, parts = describe(store, ox.NamedNode(movie_iri(args.movie)))
    g = rdflib.Graph(bind_namespaces="none")
    g.bind("schema", rdflib.Namespace(SCHEMA))
    g.bind("xsd", rdflib.Namespace(XSD))
    for t in triples:
        g.add((to_rdflib(t.subject), to_rdflib(t.predicate), to_rdflib(t.object)))
    if len(g) != len(triples):
        raise SystemExit(f"{len(triples)} triples extracted, {len(g)} in the rdflib graph")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ttl = args.out_dir / f"appendix_f_{'titanic' if args.movie == 'tt0120338' else args.movie}.ttl"
    ttl.write_text(g.serialize(format="turtle"), encoding="utf-8")
    rdflib.NORMALIZE_LITERALS = False
    back = rdflib.Graph().parse(ttl, format="turtle")
    if not isomorphic(g, back):
        raise SystemExit("the written Turtle is not isomorphic to the extracted triples")
    prefixes = [line for line in ttl.read_text().splitlines() if line.startswith("@prefix")]
    if sorted(prefixes) != sorted([f"@prefix schema: <{SCHEMA}> .", f"@prefix xsd: <{XSD}> ."]):
        raise SystemExit(f"unexpected prefixes: {prefixes}")

    counts = Counter(str(p) for _, p, _ in g)
    csv_path = ttl.with_name(ttl.stem + "_predicates.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        fh.write(f"# {args.movie}: {len(g)} triples; nodes {parts}\n")
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("predicate", "triples"))
        for p, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            w.writerow((p.replace(SCHEMA, "schema:").replace("http://www.w3.org/1999/02/22-rdf-syntax-ns#type",
                                                                "rdf:type"), n))
        w.writerow(("total", len(g)))
    if not args.no_manifest:
        write_entry("appendix_f_export", "python -m scripts.w7.appendix_f_export " + " ".join(argv or sys.argv[1:]),
                    [args.kg], [ttl, csv_path], t0, time.time() - t0,
                    {"pyoxigraph": ox.__version__, "rdflib": rdflib.__version__},
                    movie=args.movie, triples=len(g), predicates=len(counts), nodes=parts)
    print(f"{args.movie}: {len(g)} triples, {len(counts)} predicates, nodes {parts}")
    for p, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"{n:6d}  {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
