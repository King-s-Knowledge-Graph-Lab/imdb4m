"""scripts/v12/merge_person_audio.py on a toy graph (merge handover, Section 8b, item 4)."""
from rdflib import RDF, BNode, Literal, URIRef

from scripts.utils.kg_io import load_kg
from scripts.v12 import merge_person_audio as m
from scripts.v12.turtle_writer import write_turtle_gz

S = "http://schema.org/"
P1, V1, V2 = (URIRef(f"https://www.imdb.com/{x}/") for x in ("name/nm0000001", "video/vi1", "video/vi2"))


def toy_kg(path):
    b = BNode()
    triples = {
        (P1, RDF.type, URIRef(S + "Person")), (P1, URIRef(S + "video"), V1), (P1, URIRef(S + "video"), V2),
        (V1, RDF.type, URIRef(S + "VideoObject")), (V2, RDF.type, URIRef(S + "VideoObject")),
        (V1, URIRef(S + "duration"), Literal("PT1M")),
        (P1, URIRef(S + "award"), b), (b, URIRef(S + "name"), Literal("An award")),
    }
    write_turtle_gz(triples, path, m.PREFIXES, header=m.BUILD_HEADER + "\n")
    return triples


def audio_file(path, videos, broken=False):
    lines = ["@prefix schema: <http://schema.org/> .", ""]
    for v in videos:
        vi = str(v).rstrip("/").rsplit("/", 1)[1]
        lines.append(f"<{v}> schema:audio _:audio_{vi} .")
        lines.append(f"_:audio_{vi} a schema:AudioObject ;")
        lines.append(f"    schema:isBasedOn <{V1 if broken else v}> .")
    path.write_text("\n".join(lines) + "\n")


def test_merge_adds_exactly_the_audio_nodes(tmp_path):
    kg = tmp_path / "kg.ttl.gz"
    base = toy_kg(kg)
    audio = tmp_path / "audio.ttl"
    audio_file(audio, [V1, V2])
    out = tmp_path / "out.ttl.gz"
    r = m.merge(kg, audio, out, tmp_path / "r.json")
    assert r["ok"] and r["input_rewrite_byte_identical"]
    assert r["checks"]["triples_written"] == len(base) + 6 and r["checks"]["audio_nodes_written"] == 2
    g = set(load_kg(out))
    assert len(g) == len(base) + 6
    assert sum(1 for s, p, o in g if p == m.AUDIO) == 2
    assert not list(tmp_path.glob("*.tmp*"))


def test_merge_refuses_a_broken_audio_file(tmp_path):
    kg = tmp_path / "kg.ttl.gz"
    toy_kg(kg)
    before = kg.read_bytes()
    audio = tmp_path / "audio.ttl"
    audio_file(audio, [V1, V2], broken=True)
    r = m.merge(kg, audio, kg, tmp_path / "r.json")
    assert not r["ok"] and r["audio_file_pattern_problems"]
    assert kg.read_bytes() == before
