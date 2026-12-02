"""scripts/v12/soundtrack_links.py: the matching rules of merge handover Section 8c, item 1 (revised 8 Nov)."""
import pytest
from rdflib import RDF, BNode, Literal, URIRef

from scripts.v12 import soundtrack_links as sl

S = "http://schema.org/"
TT = "tt0000001"
MOVIE = URIRef(f"https://www.imdb.com/title/{TT}/")


def yt(vid):
    return sl.YOUTUBE_WATCH + vid


def vid(n):
    return f"{n:0>11}"


class Toy:
    def __init__(self):
        self.triples = set()
        self.persons = {}

    def person(self, name):
        if name not in self.persons:
            iri = URIRef(f"https://www.imdb.com/name/nm{len(self.persons):07d}/")
            self.persons[name] = iri
            self.triples |= {(iri, RDF.type, URIRef(S + "Person")), (iri, URIRef(S + "name"), Literal(name))}
        return self.persons[name]

    def recording(self, name, performers=(), composers=(), composer_pred="author"):
        r = BNode()
        self.triples |= {(MOVIE, sl.AUDIO, r), (r, RDF.type, sl.MUSIC_RECORDING), (r, sl.NAME, Literal(name))}
        for p in performers:
            self.triples.add((r, sl.BY_ARTIST, self.person(p)))
        if composers:
            c = BNode()
            self.triples |= {(r, sl.RECORDING_OF, c), (c, RDF.type, URIRef(S + "MusicComposition")),
                             (c, sl.NAME, Literal(name))}
            for p in composers:
                self.triples.add((c, URIRef(S + composer_pred), self.person(p)))
        return r


def entry(title, video, performer=None, composer=None, confidence=0.9):
    return {"soundtrack": {"title": title, "performer": performer, "composer": composer},
            "best_match": {"url": f"https://www.youtube.com/watch?v={video}", "video_id": video},
            "match_score": {"confidence": confidence}}


def run(toy, entries, embedded=()):
    added, report = sl.match_links(toy.triples, {TT: entries}, set(embedded))
    return {s: str(o) for s, p, o in added}, report


def test_canonical_url_drops_parameters_and_checks_the_id():
    assert sl.canonical_youtube_url({"url": "https://www.youtube.com/watch?v=gMi0ZwMOq68&t=3", "video_id": "gMi0ZwMOq68"}) \
        == "https://www.youtube.com/watch?v=gMi0ZwMOq68"
    with pytest.raises(ValueError):
        sl.canonical_youtube_url({"url": "https://www.youtube.com/watch?v=AAAAAAAAAAA", "video_id": "gMi0ZwMOq68"})


def test_name_match_after_rule_2_cleaning():
    t = Toy()
    r = t.recording("Rock & Roll")
    links, rep = run(t, [entry("  Rock &amp; Roll ", vid(1))])
    assert links == {r: yt(vid(1))} and rep["entries_by_rule"]["name_single_recording"] == 1


def test_rule1_performer_strings_are_split():
    assert sl.split_persons("A, B & C and D feat. E FT. F") == ["A", "B", "C", "D", "E", "F"]
    assert sl.persons_match("Celia Cruz, Johnny Pacheco", {"Johnny Pacheco", "Celia Cruz"})
    assert not sl.persons_match("Celia Cruz, Johnny Pacheco", {"Celia Cruz"})
    assert sl.persons_match("Percy Faith and His Orchestra", {"Percy Faith and His Orchestra"})
    assert sl.persons_match(None, set())


def test_rule2_one_to_one_by_performer_and_composer():
    t = Toy()
    a = t.recording("Song", ["Ann"], ["Writer"])
    b = t.recording("Song", ["Bob", "Cid"], ["Writer"], composer_pred="composer")
    links, rep = run(t, [entry("Song", vid(1), "Ann", "Writer"), entry("Song", vid(2), "Cid & Bob", "Writer")])
    assert links == {a: yt(vid(1)), b: yt(vid(2))}
    assert rep["entries_by_rule"]["one_to_one_rule2"] == 2


def test_rule2_elimination_gives_the_last_entry_the_last_recording():
    t = Toy()
    a, b, c = t.recording("Song", ["Ann"]), t.recording("Song", ["Bob"]), t.recording("Song", ["Cid"])
    links, rep = run(t, [entry("Song", vid(1), "Ann"), entry("Song", vid(2), "Bob"), entry("Song", vid(3))])
    assert links == {a: yt(vid(1)), b: yt(vid(2)), c: yt(vid(3))}


def test_rule2_no_unique_assignment_leaves_entries_unassigned():
    t = Toy()
    t.recording("Song", ["Ann"])
    t.recording("Song", ["Bob"])
    links, rep = run(t, [entry("Song", vid(1))])
    assert links == {} and rep["entries_by_rule"]["unassigned_rule2"] == 1
    assert "2 maximum" in rep["unassigned_by_movie"][TT][0]["reason"]


def test_rule2_composer_excludes_a_recording():
    t = Toy()
    t.recording("Song", ["Ann"], ["Other"])
    b = t.recording("Song", ["Ann"], ["Writer"])
    links, _ = run(t, [entry("Song", vid(1), "Ann", "Writer")])
    assert links == {b: yt(vid(1))}


def test_rule3_interchangeable_recordings_get_their_entries_in_a_fixed_order():
    t = Toy()
    r1, r2 = t.recording("Song", ["Ann"]), t.recording("Song", ["Ann"])
    links, rep = run(t, [entry("Song", vid(2), "Ann"), entry("Song", vid(1), "Ann")])
    assert set(links) == {r1, r2} and sorted(links.values()) == [yt(vid(1)), yt(vid(2))]
    assert rep["interchangeable_groups"] == 1 and rep["entries_by_rule"]["interchangeable_rule3"] == 2


@pytest.mark.parametrize("embedded,conf,kept", [
    ({(TT, yt(vid(2)))}, (0.9, 0.5), vid(2)),   # the embedded URL wins
    (set(), (0.5, 0.9), vid(2)),                # neither embedded: higher confidence
    (set(), (0.9, 0.9), vid(1)),                # tie: smaller video ID
    ({(TT, yt(vid(1))), (TT, yt(vid(2)))}, (0.9, 0.9), vid(1)),
])
def test_rule4_one_recording_several_urls(embedded, conf, kept):
    t = Toy()
    r = t.recording("Song")
    links, rep = run(t, [entry("Song", vid(1), confidence=conf[0]), entry("Song", vid(2), confidence=conf[1])], embedded)
    assert links == {r: yt(kept)}
    left = rep["left_out_urls_by_movie"][TT]
    assert [x["url"] for x in left] == [yt(vid(1) if kept == vid(2) else vid(2))]
    assert rep["entries_by_rule"]["left_out_rule4"] == 1


def test_rule5_duplicate_entries_add_one_triple():
    t = Toy()
    r = t.recording("Song")
    links, rep = run(t, [entry("Song", vid(1)), entry("Song", vid(1))])
    assert links == {r: yt(vid(1))} and rep["triples_added"] == 1
    assert rep["entries_by_rule"]["of_which_duplicates_with_the_same_url_rule5"] == 1


def test_rule6_unmatched_entries_are_listed():
    t = Toy()
    t.recording("Song")
    links, rep = run(t, [entry("Other song", vid(1)), {"soundtrack": {"title": "No link"}, "best_match": None}])
    assert links == {} and rep["entries_by_rule"]["unmatched_rule6"] == 1
    assert rep["unmatched_by_movie"][TT][0]["reason"] == "no recording of the movie has this name"
    assert rep["entries_with_best_match_url"] == 1


def test_a_recording_with_a_url_already_is_an_error():
    t = Toy()
    r = t.recording("Song")
    t.triples.add((r, sl.URL, URIRef(yt(vid(9)))))
    with pytest.raises(ValueError):
        run(t, [entry("Song", vid(1))])
