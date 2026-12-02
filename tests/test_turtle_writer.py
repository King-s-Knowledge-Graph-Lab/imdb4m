"""The deterministic Turtle writer round-trips graphs with nested and shared blank nodes."""

from pathlib import Path

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.compare import isomorphic
from rdflib.namespace import RDF, XSD

from scripts.utils.kg_io import load_kg
from scripts.v12.turtle_writer import write_turtle_gz
from _support import requires_files

REPO = Path(__file__).resolve().parents[1]
PREFIXES = {"schema": "http://schema.org/", "xsd": str(XSD)}


def _roundtrip(g: Graph, path: Path) -> Graph:
    write_turtle_gz(set(g), path, PREFIXES)
    return load_kg(path)


@requires_files("data/sample")
def test_sample_movie_roundtrip(tmp_path):
    g = Graph()
    g.parse(REPO / "data/sample/tt0096895/movie_html/tt0096895.ttl", format="turtle")
    assert len(g) > 100
    back = _roundtrip(g, tmp_path / "m.ttl.gz")
    assert isomorphic(g, back)


def test_shared_and_orphan_bnodes_and_multiline(tmp_path):
    g = Graph()
    s = URIRef("https://www.imdb.com/title/tt0000001/")
    shared, orphan = BNode(), BNode()
    g.add((s, URIRef("http://schema.org/review"), shared))
    g.add((URIRef("https://www.imdb.com/title/tt0000002/"), URIRef("http://schema.org/review"), shared))
    g.add((shared, RDF.type, URIRef("http://schema.org/Review")))
    g.add((shared, URIRef("http://schema.org/reviewBody"), Literal('line 1\nline "2"\\ end"')))
    g.add((orphan, URIRef("http://schema.org/name"), Literal("x", lang="en")))
    g.add((s, URIRef("http://schema.org/datePublished"), Literal("1989", datatype=XSD.gYear)))
    back = _roundtrip(g, tmp_path / "x.ttl")
    assert isomorphic(g, back)


@requires_files("data/sample")
def test_output_is_deterministic(tmp_path):
    g = Graph()
    g.parse(REPO / "data/sample/tt0095489/movie_html/tt0095489.ttl", format="turtle")
    write_turtle_gz(set(g), tmp_path / "a.ttl.gz", PREFIXES)
    g2 = Graph()
    g2.parse(REPO / "data/sample/tt0095489/movie_html/tt0095489.ttl", format="turtle")
    write_turtle_gz(set(g2), tmp_path / "b.ttl.gz", PREFIXES)
    assert (tmp_path / "a.ttl.gz").read_bytes() == (tmp_path / "b.ttl.gz").read_bytes()
