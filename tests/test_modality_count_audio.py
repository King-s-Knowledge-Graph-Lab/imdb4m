"""Audio counting in scripts/analysis/modality_count_from_cleaned_kg.py: soundtracks for movies, person-video audio for persons."""
import pandas as pd
from rdflib import RDF, BNode, Graph, Literal, URIRef

from scripts.analysis import modality_count_from_cleaned_kg as mc

S = mc.SCHEMA
MOVIE = URIRef("https://www.imdb.com/title/tt0000001/")
PERSON = URIRef("https://www.imdb.com/name/nm0000001/")
OTHER = URIRef("https://www.imdb.com/name/nm0000002/")
TRAILER = URIRef("https://www.imdb.com/video/vi1/")
PVIDEO = URIRef("https://www.imdb.com/video/vi2/")


def _audio_node(g, video):
    a = BNode()
    g.add((video, S.audio, a))
    g.add((a, RDF.type, S.AudioObject))
    g.add((a, S.isBasedOn, video))
    return a


def _graph():
    g = Graph()
    g.add((MOVIE, RDF.type, S.Movie))
    g.add((MOVIE, S.name, Literal("M")))
    for kind in (S.MusicRecording, S.MusicComposition):
        r = BNode()
        g.add((MOVIE, S.audio, r))
        g.add((r, RDF.type, kind))
        g.add((r, S.name, Literal("song")))
    untyped = BNode()
    g.add((MOVIE, S.audio, untyped))
    g.add((untyped, S.name, Literal("untyped")))
    # The movie's trailer is also a person video and carries a person-audio node.
    g.add((MOVIE, S.trailer, TRAILER))
    g.add((TRAILER, RDF.type, S.VideoObject))
    _audio_node(g, TRAILER)
    for p in (PERSON, OTHER):
        g.add((p, RDF.type, S.Person))
    g.add((PERSON, S.video, TRAILER))
    g.add((PERSON, S.video, PVIDEO))
    g.add((PVIDEO, RDF.type, S.VideoObject))
    _audio_node(g, PVIDEO)
    # A video of OTHER's without an AudioObject, and a movie soundtrack must not count for persons.
    silent = URIRef("https://www.imdb.com/video/vi3/")
    g.add((OTHER, S.video, silent))
    g.add((silent, RDF.type, S.VideoObject))
    return g


def test_movie_audio_counts_only_soundtracks():
    spo, ops, types = mc.build_indexes(_graph())
    _, _, videos, audio = mc.count_modalities([MOVIE], spo, ops, types, include_audio=True, include_inverse_actor=False)
    assert videos == 1
    assert audio == 2


def test_person_audio_from_own_videos():
    spo, ops, types = mc.build_indexes(_graph())
    assert mc.person_audio_count([PERSON, URIRef(str(PERSON).rstrip("/"))], spo, types) == 2
    assert mc.person_audio_count([OTHER], spo, types) == 0
    assert mc.person_audio_count([MOVIE], spo, types) == 0


def test_person_audio_summary():
    df = pd.DataFrame([
        {"id": "nm1", "text": 1, "images": 1, "videos": 2, "audio": 2},
        {"id": "nm2", "text": 1, "images": 0, "videos": 1, "audio": 1},
        {"id": "nm3", "text": 1, "images": 1, "videos": 0, "audio": 0},
        {"id": "nm4", "text": 1, "images": 1, "videos": 1, "audio": 0},
    ])
    s = mc.person_audio_summary(df)
    assert s["n"] == 4 and s["with_audio"] == 2
    assert s["coverage_pct"] == 50.0
    assert s["avg_count"] == 0.75
    assert s["all_four_pct"] == 25.0
