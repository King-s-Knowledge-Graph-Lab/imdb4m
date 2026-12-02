"""One conforming and one non-conforming fixture per shape."""
from __future__ import annotations

import pytest
from rdflib import Graph, URIRef
from rdflib.namespace import RDF, RDFS, SH

from scripts.shacl.validate import EXPECTED, NS

SHAPES = NS[:-1].rsplit("/", 1)[0]  # unused guard
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SHAPES_PATH = REPO / "shapes/imdb4m_shapes.ttl"

PREFIX = """\
@prefix schema: <http://schema.org/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
"""


def doc(*blocks: str) -> str:
    return PREFIX + "\n".join(blocks)


def emit(subject: str, rdf_type: str, pairs: list[tuple[str, str]]) -> str:
    lines = [f"{subject} a {rdf_type}"]
    lines += [f"    {pred} {val}" for pred, val in pairs]
    if len(lines) == 1:
        return lines[0] + " ."
    return lines[0] + " ;\n" + " ;\n".join(lines[1:]) + " ."


def apply(pairs: list[tuple[str, str]], mutation) -> list[tuple[str, str]]:
    if mutation is None:
        return list(pairs)
    kind = mutation[0]
    if kind == "omit":
        return [pair for pair in pairs if pair[0] != mutation[1]]
    if kind == "add":
        return list(pairs) + [(mutation[1], mutation[2])]
    if kind == "set":
        return [pair for pair in pairs if pair[0] != mutation[1]] + [(mutation[1], mutation[2])]
    if kind == "keep":
        pred, keep = mutation[1], mutation[2]
        seen = 0
        out = []
        for pair in pairs:
            if pair[0] == pred:
                if seen < keep:
                    out.append(pair)
                    seen += 1
            else:
                out.append(pair)
        return out
    raise AssertionError(mutation)


MOVIE_SUPPORT = """
<https://example.org/p> a schema:Person .
<https://example.org/co> a schema:Organization .
<https://example.org/img> a schema:ImageObject .
<https://example.org/v> a schema:VideoObject .
<https://example.org/v2> a schema:VideoObject .
<https://example.org/page> a schema:WebPage .
<https://example.org/m2> a schema:Movie ;
    schema:name "Other" ;
    schema:url <https://example.org/m2> ;
    schema:datePublished "1998"^^xsd:gYear .
_:role a schema:PerformanceRole .
_:rec a schema:MusicRecording .
_:rev a schema:Review .
_:agg a schema:AggregateRating .
_:money a schema:MonetaryAmount .
"""

MOVIE = [
    ("schema:name", '"M"'),
    ("schema:url", "<https://example.org/m>"),
    ("schema:datePublished", '"1999"^^xsd:gYear'),
    ("schema:actor", "<https://example.org/p>"),
    ("schema:actor", "_:role"),
    ("schema:director", "<https://example.org/p>"),
    ("schema:creator", "<https://example.org/p>"),
    ("schema:productionCompany", "<https://example.org/co>"),
    ("schema:image", "<https://example.org/img>"),
    ("schema:trailer", "<https://example.org/v>"),
    ("schema:audio", "_:rec"),
    ("schema:subjectOf", "<https://example.org/page>"),
    ("schema:review", "_:rev"),
    ("schema:aggregateRating", "_:agg"),
    ("schema:productionBudget", "_:money"),
    ("schema:countryOfOrigin", "<http://www.wikidata.org/entity/Q30>"),
    ("schema:duration", '"PT2H"^^xsd:duration'),
    ("schema:isSimilarTo", "<https://example.org/m2>"),
    ("schema:thumbnail", "<https://m.media-amazon.com/images/x.jpg>"),
]


def movie(mutation=None) -> str:
    return doc(emit("<https://example.org/m>", "schema:Movie", apply(MOVIE, mutation)), MOVIE_SUPPORT)


def seed_pairs() -> list[tuple[str, str]]:
    pairs = [
        ("schema:abstract", '"abs"'),
        ("schema:keywords", '"kw"'),
        ("schema:duration", '"PT2H"^^xsd:duration'),
        ("schema:url", "<https://example.org/m>"),
        ("schema:subjectOf", "<https://example.org/page>"),
        ("schema:countryOfOrigin", "<https://example.org/country>"),
        ("schema:thumbnail", "<https://example.org/thumb>"),
        ("schema:datePublished", '"1999"^^xsd:gYear'),
        ("schema:director", "<https://example.org/p>"),
        ("schema:creator", "<https://example.org/p>"),
        ("schema:productionCompany", "<https://example.org/co>"),
        ("schema:inLanguage", '"en"'),
        ("schema:review", "_:rev"),
        ("schema:aggregateRating", "<https://www.imdb.com/title/tt0000001/ratings/>"),
        ("schema:trailer", "<https://example.org/v>"),
        ("schema:contentRating", '"PG"'),
        ("schema:audio", "_:rec"),
        ("schema:productionBudget", "_:bud"),
        ("schema:actor", "_:role"),
        ("owl:sameAs", "<http://www.wikidata.org/entity/Q1>"),
    ]
    pairs += [("schema:genre", f'"g{i}"') for i in range(2)]
    pairs += [("schema:image", f"<https://example.org/i{i}>") for i in range(5)]
    pairs += [("schema:isSimilarTo", f"<https://example.org/s{i}>") for i in range(8)]
    return pairs


def seed(mutation=None) -> str:
    return doc(emit("<https://example.org/m>", "schema:Movie", apply(seed_pairs(), mutation)),
               "_:role a schema:PerformanceRole .")


PERSON_SUPPORT = """
_:pl a schema:Place .
_:h a schema:QuantitativeValue .
<https://example.org/v> a schema:VideoObject .
<https://example.org/img> a schema:ImageObject .
_:aw a schema:Award .
_:pv a schema:PropertyValue .
<https://example.org/m> a schema:Movie .
"""

PERSON = [
    ("schema:name", '"P"'),
    ("schema:birthDate", '"1969-02-11"^^xsd:date'),
    ("schema:birthPlace", "_:pl"),
    ("schema:height", "_:h"),
    ("schema:video", "<https://example.org/v>"),
    ("schema:image", "<https://example.org/img>"),
    ("schema:award", "_:aw"),
    ("schema:additionalProperty", "_:pv"),
    ("schema:performerIn", "<https://example.org/m>"),
    ("schema:url", "<https://example.org/p>"),
    ("schema:sameAs", "<https://example.org/social>"),
]


def person(mutation=None) -> str:
    return doc(emit("<https://example.org/p>", "schema:Person", apply(PERSON, mutation)), PERSON_SUPPORT)


TIER = [
    ("schema:url", "<https://example.org/p>"),
    ("schema:description", '"d"'),
    ("schema:jobTitle", '"Actor"'),
    ("schema:image", "<https://example.org/img>"),
    ("schema:video", "<https://example.org/v>"),
    ("schema:birthDate", '"1969-02-11"^^xsd:date'),
]


def tier(mutation=None) -> str:
    return doc(emit("<https://example.org/p>", "schema:Person", apply(TIER, mutation)))


IMAGE = [
    ("schema:url", "<https://m.media-amazon.com/images/x.jpg>"),
    ("schema:width", "100"),
    ("schema:height", "200"),
    ("schema:caption", '"cap"'),
    ("schema:mainEntity", "<https://example.org/p>"),
]


def image(mutation=None) -> str:
    return doc(
        emit("<https://m.media-amazon.com/images/x.jpg>", "schema:ImageObject", apply(IMAGE, mutation)),
        "<https://example.org/p> a schema:Person .",
    )


VIDEO = [
    ("schema:name", '"Trailer"'),
    ("schema:description", '"A trailer"'),
    ("schema:embedUrl", "<https://example.org/v>"),
    ("schema:thumbnailUrl", "<https://m.media-amazon.com/images/t.jpg>"),
    ("schema:duration", '"PT2M"^^xsd:duration'),
    ("schema:uploadDate", '"2020-01-02T03:04:05Z"^^xsd:dateTime'),
    ("schema:audio", "_:a"),
]


def video(mutation=None) -> str:
    return doc(emit("<https://example.org/v>", "schema:VideoObject", apply(VIDEO, mutation)),
               "_:a a schema:AudioObject . _:a2 a schema:AudioObject .")


ROLE = [
    ("schema:actor", "<https://example.org/p>"),
    ("schema:characterName", '"Neo"'),
]


def role(mutation=None) -> str:
    return doc(emit("_:r", "schema:PerformanceRole", apply(ROLE, mutation)),
               "<https://example.org/p> a schema:Person .")


RECORDING = [
    ("schema:name", '"Song"'),
    ("schema:url", "<https://www.youtube.com/watch?v=dQw4w9WgXcQ>"),
    ("schema:byArtist", "<https://example.org/p>"),
    ("schema:producer", "<https://example.org/p>"),
    ("schema:recordingOf", "_:c"),
]


def recording(mutation=None) -> str:
    return doc(emit("_:r", "schema:MusicRecording", apply(RECORDING, mutation)),
               "<https://example.org/p> a schema:Person . _:c a schema:MusicComposition . _:c2 a schema:MusicComposition .")


COMPOSITION = [
    ("schema:name", '"Song"'),
    ("schema:author", "<https://example.org/p>"),
    ("schema:composer", "<https://example.org/p>"),
    ("schema:lyricist", "<https://example.org/p>"),
]


def composition(mutation=None) -> str:
    return doc(emit("_:c", "schema:MusicComposition", apply(COMPOSITION, mutation)),
               "<https://example.org/p> a schema:Person . <https://example.org/m> a schema:Movie .")


REVIEW = [
    ("schema:name", '"Title"'),
    ("schema:reviewBody", '"Body"'),
    ("schema:inLanguage", '"en"'),
    ("schema:itemReviewed", "<https://example.org/m>"),
    ("schema:author", "<https://example.org/p>"),
    ("schema:reviewRating", "_:rate"),
    ("schema:dateCreated", '"2020-01-02"^^xsd:date'),
]


def review(mutation=None, link_back=True) -> str:
    movie = '<https://example.org/m> a schema:Movie' + (" ; schema:review _:rev ." if link_back else " .")
    return doc(emit("_:rev", "schema:Review", apply(REVIEW, mutation)), movie,
               "<https://example.org/p> a schema:Person . _:app a schema:SoftwareApplication . _:rate a schema:Rating .")


IMDB_RATING = [
    ("schema:ratingValue", "8.6"),
    ("schema:bestRating", "10"),
    ("schema:worstRating", "1"),
    ("schema:itemReviewed", "<https://www.imdb.com/title/tt0000001/>"),
    ("schema:ratingCount", "1000"),
]
META_RATING = [
    ("schema:ratingValue", "80.0"),
    ("schema:bestRating", "100"),
    ("schema:worstRating", "0"),
    ("schema:name", '"Metascore"'),
    ("schema:url", "<https://www.imdb.com/title/tt0000001/criticreviews/>"),
]


def aggregate(imdb=None, meta=None, include_meta=True) -> str:
    blocks = [emit("<https://www.imdb.com/title/tt0000001/ratings/>", "schema:AggregateRating",
                   apply(IMDB_RATING, imdb))]
    if include_meta:
        blocks.append(emit("_:meta", "schema:AggregateRating", apply(META_RATING, meta)))
    return doc(*blocks)


RATING = [
    ("schema:ratingValue", "8"),
    ("schema:bestRating", "10"),
    ("schema:worstRating", "1"),
]


def rating(mutation=None) -> str:
    return doc(emit("_:r", "schema:Rating", apply(RATING, mutation)))


MONEY = [
    ("schema:currency", '"USD"'),
    ("schema:value", "12"),
    ("schema:description", '"estimate"'),
]


def money(mutation=None) -> str:
    return doc(emit("_:m", "schema:MonetaryAmount", apply(MONEY, mutation)))


def property_value(mutation=None) -> str:
    pairs = [("schema:name", '"Salary"'), ("schema:value", "_:m")]
    return doc(emit("_:pv", "schema:PropertyValue", apply(pairs, mutation)),
               "_:m a schema:MonetaryAmount .")


QV = [
    ("schema:value", '"1.64"^^xsd:decimal'),
    ("schema:unitCode", '"MTR"'),
    ("schema:description", '"5 ft"'),
]


def quantity(mutation=None) -> str:
    return doc(emit("_:q", "schema:QuantitativeValue", apply(QV, mutation)))


def place(mutation=None) -> str:
    return doc(emit("_:p", "schema:Place", apply([("schema:description", '"Los Angeles"')], mutation)))


def award(*mutations) -> str:
    pairs = [("schema:name", '"Oscar"')]
    for mutation in mutations:
        pairs = apply(pairs, mutation)
    return doc(emit("_:a", "schema:Award", pairs))


def organization(mutation=None) -> str:
    pairs = [("schema:name", '"Fox"'), ("schema:url", "<https://example.org/co>")]
    return doc(emit("<https://example.org/co>", "schema:Organization", apply(pairs, mutation)))


# shape, severity, ok, bad, expect_source
# expect_source False: the failure is reported on a child or a blank branch, so conformance is the assertion.
CASES = []


def add(shape, severity, ok, bad, source=True):
    CASES.append((shape, severity, ok, bad, source))


add("MovieShape", "Violation", movie(), movie(("omit", "schema:name")), False)
add("Movie-name", "Violation", movie(), movie(("omit", "schema:name")))
add("Movie-url", "Violation", movie(), movie(("omit", "schema:url")))
add("Movie-datePublished", "Violation", movie(), movie(("set", "schema:datePublished", '"1999"^^xsd:integer')))
add("Movie-actor", "Violation", movie(), movie(("add", "schema:actor", "<https://example.org/co>")))
add("Movie-director", "Violation", movie(), movie(("add", "schema:director", "<https://example.org/co>")))
add("Movie-creator", "Violation", movie(), movie(("add", "schema:creator", "<https://example.org/co>")))
add("Movie-productionCompany", "Violation", movie(), movie(("add", "schema:productionCompany", "<https://example.org/p>")))
add("Movie-image", "Violation", movie(), movie(("add", "schema:image", "<https://example.org/p>")))
add("Movie-trailer", "Violation", movie(), movie(("add", "schema:trailer", "<https://example.org/v2>")))
add("Movie-audio", "Violation", movie(), movie(("add", "schema:audio", "<https://example.org/p>")))
add("Movie-subjectOf", "Violation", movie(), movie(("set", "schema:subjectOf", "<https://example.org/p>")))
add("Movie-review", "Violation", movie(), movie(("add", "schema:review", "<https://example.org/p>")))
add("Movie-aggregateRating", "Violation", movie(), movie(("add", "schema:aggregateRating", "<https://example.org/p>")))
add("Movie-productionBudget", "Violation", movie(), movie(("set", "schema:productionBudget", "<https://example.org/p>")))
add("Movie-countryOfOrigin", "Violation", movie(), movie(("set", "schema:countryOfOrigin", '"US"')))
add("Movie-duration", "Violation", movie(), movie(("set", "schema:duration", '"PT2H"')))
add("Movie-isSimilarTo", "Violation", movie(), movie(("add", "schema:isSimilarTo", '"friend"')))
add("Movie-thumbnail", "Violation", movie(), movie(("set", "schema:thumbnail", "<https://example.org/img>")))
add("Movie-datePublished-min1", "Warning", movie(), movie(("omit", "schema:datePublished")))
add("Movie-datePublished-max1", "Warning", movie(), movie(("add", "schema:datePublished", '"2001"^^xsd:gYear')))
add("Movie-name-max1", "Warning", movie(), movie(("add", "schema:name", '"Other"')))
add("Movie-isSimilarTo-typed", "Warning", movie(), movie(("add", "schema:isSimilarTo", "<https://example.org/untyped>")))

add("SeedMovieShape", "Violation", seed(), seed(("omit", "schema:director")), False)
add("SeedMovie-datePublished", "Violation", seed(), seed(("add", "schema:datePublished", '"2001"^^xsd:gYear')))
add("SeedMovie-abstract", "Violation", seed(), seed(("add", "schema:abstract", '"more"')))
add("SeedMovie-keywords", "Violation", seed(), seed(("omit", "schema:keywords")))
add("SeedMovie-duration", "Violation", seed(), seed(("omit", "schema:duration")))
add("SeedMovie-url", "Violation", seed(), seed(("omit", "schema:url")))
add("SeedMovie-subjectOf", "Violation", seed(), seed(("omit", "schema:subjectOf")))
add("SeedMovie-countryOfOrigin", "Violation", seed(), seed(("omit", "schema:countryOfOrigin")))
add("SeedMovie-thumbnail", "Violation", seed(), seed(("omit", "schema:thumbnail")))
add("SeedMovie-genre", "Violation", seed(), seed(("keep", "schema:genre", 1)))
add("SeedMovie-image", "Violation", seed(), seed(("keep", "schema:image", 4)))
add("SeedMovie-isSimilarTo", "Violation", seed(), seed(("keep", "schema:isSimilarTo", 7)))
add("SeedMovie-director", "Violation", seed(), seed(("omit", "schema:director")))
add("SeedMovie-creator", "Violation", seed(), seed(("omit", "schema:creator")))
add("SeedMovie-productionCompany", "Violation", seed(), seed(("omit", "schema:productionCompany")))
add("SeedMovie-inLanguage", "Violation", seed(), seed(("omit", "schema:inLanguage")))
add("SeedMovie-review", "Violation", seed(), seed(("omit", "schema:review")))
add("SeedMovie-aggregateRating", "Violation", seed(), seed(("omit", "schema:aggregateRating")))
add("SeedMovie-sameAs", "Violation", seed(), seed(("omit", "owl:sameAs")))
add("SeedMovie-trailer", "Warning", seed(), seed(("omit", "schema:trailer")))
add("SeedMovie-contentRating", "Warning", seed(), seed(("omit", "schema:contentRating")))
add("SeedMovie-audio", "Warning", seed(), seed(("omit", "schema:audio")))
add("SeedMovie-productionBudget", "Warning", seed(), seed(("omit", "schema:productionBudget")))
add("SeedMovie-imdbRating", "Violation",
    doc('<https://example.org/m> schema:abstract "a" ; schema:aggregateRating <https://www.imdb.com/title/tt1/ratings/> .'),
    doc('<https://example.org/m> schema:abstract "a" ; schema:aggregateRating _:b .'))
add("SeedMovie-actorRole", "Warning",
    doc('<https://example.org/m> schema:abstract "a" ; schema:actor _:r . _:r a schema:PerformanceRole .'),
    doc('<https://example.org/m> schema:abstract "a" ; schema:actor <https://example.org/p> . <https://example.org/p> a schema:Person .'))

add("PersonShape", "Violation", person(), person(("omit", "schema:name")), False)
add("Person-name", "Violation", person(), person(("omit", "schema:name")))
add("Person-birthDate", "Violation", person(), person(("set", "schema:birthDate", '"1969"^^xsd:gYear')))
add("Person-birthPlace", "Violation", person(), person(("set", "schema:birthPlace", "<https://example.org/m>")))
add("Person-height", "Violation", person(), person(("set", "schema:height", "_:pl")))
add("Person-video", "Violation", person(), person(("set", "schema:video", "<https://example.org/m>")))
add("Person-image", "Violation", person(), person(("add", "schema:image", "<https://example.org/m>")))
add("Person-award", "Violation", person(), person(("add", "schema:award", "<https://example.org/m>")))
add("Person-additionalProperty", "Violation", person(), person(("add", "schema:additionalProperty", "_:pl")))
add("Person-performerIn", "Violation", person(), person(("add", "schema:performerIn", "<https://example.org/v>")))
add("Person-url", "Violation", person(), person(("add", "schema:url", "<https://example.org/other>")))
add("Person-sameAs", "Violation", person(), person(("add", "schema:sameAs", '"not-an-iri"')))

add("ReviewAuthorShape", "Violation",
    doc('_:a a schema:Person ; schema:name "A" .'),
    doc('_:a a schema:Person ; schema:name "A" ; schema:url <https://example.org/a> .'))
add("ReviewAuthor-name", "Violation",
    doc('_:a a schema:Person ; schema:name "A" .'),
    doc('_:a a schema:Person .'))

add("PersonTierShape", "Violation", tier(), tier(("omit", "schema:description")), False)
add("PersonTier-description", "Violation", tier(), tier(("omit", "schema:description")))
add("PersonTier-jobTitle", "Warning", tier(), tier(("omit", "schema:jobTitle")))
add("PersonTier-image", "Warning", tier(), tier(("omit", "schema:image")))
add("PersonTier-video", "Warning", tier(), tier(("omit", "schema:video")))
add("PersonTier-birthDate", "Warning", tier(), tier(("omit", "schema:birthDate")))
add("PersonTier-exclusive", "Violation",
    doc('<https://example.org/p> a schema:Person ; schema:url <https://example.org/p> ; schema:jobTitle "Actor" .'),
    doc('<https://example.org/p> a schema:Person ; schema:jobTitle "Actor" .'))

add("WikidataLinkShape", "Violation",
    doc('<https://example.org/p> a schema:Person ; owl:sameAs <http://www.wikidata.org/entity/Q1> .'),
    doc('<https://example.org/x> a schema:Place ; owl:sameAs <http://www.wikidata.org/entity/Q1> . <https://example.org/y> a schema:Place ; owl:sameAs <http://www.wikidata.org/entity/Q1> .'))
add("WikidataLink-sameAs", "Violation",
    doc('<https://example.org/p> a schema:Person ; owl:sameAs <http://www.wikidata.org/entity/Q1> .'),
    doc('<https://example.org/p> a schema:Person ; owl:sameAs <http://example.org/Q1> .'))

add("PerformanceRoleShape", "Violation", role(), role(("omit", "schema:actor")), False)
add("PerformanceRole-actor", "Violation", role(), role(("set", "schema:actor", "<https://example.org/x>")))
add("PerformanceRole-characterName", "Violation", role(), role(("omit", "schema:characterName")))
add("PerformanceRole-characterName-nonempty", "Warning", role(), role(("set", "schema:characterName", '""')))

add("ImageObjectShape", "Violation", image(), image(("omit", "schema:url")), False)
add("ImageObject-url", "Violation", image(), image(("set", "schema:url", "<https://example.org/x>")))
add("ImageObject-width", "Violation", image(), image(("set", "schema:width", '"100"')))
add("ImageObject-height", "Violation", image(), image(("omit", "schema:height")))
add("ImageObject-caption", "Violation", image(), image(("omit", "schema:caption")))
add("ImageObject-mainEntity", "Violation", image(), image(("set", "schema:mainEntity", "<https://example.org/m>")))
add("ImageObject-caption-nonempty", "Warning", image(), image(("set", "schema:caption", '""')))

add("VideoObjectShape", "Violation", video(), video(("omit", "schema:name")), False)
add("VideoObject-name", "Violation", video(), video(("omit", "schema:name")))
add("VideoObject-description", "Violation", video(), video(("omit", "schema:description")))
add("VideoObject-embedUrl", "Violation", video(), video(("omit", "schema:embedUrl")))
add("VideoObject-thumbnailUrl", "Violation", video(), video(("set", "schema:thumbnailUrl", "<https://example.org/t>")))
add("VideoObject-duration", "Violation", video(), video(("set", "schema:duration", '"PT2M"')))
add("VideoObject-uploadDate", "Violation", video(), video(("set", "schema:uploadDate", '"2020-01-02"^^xsd:date')))
add("VideoObject-audio", "Violation", video(), video(("add", "schema:audio", "_:a2")))
add("VideoObject-description-nonempty", "Warning", video(), video(("set", "schema:description", '""')))

add("AudioObjectShape", "Violation",
    doc('_:a a schema:AudioObject ; schema:isBasedOn <https://example.org/v> . <https://example.org/v> a schema:VideoObject ; schema:audio _:a .'),
    doc('_:a a schema:AudioObject ; schema:isBasedOn <https://example.org/v> . <https://example.org/v> a schema:VideoObject .'))
add("AudioObject-isBasedOn", "Violation",
    doc('_:a a schema:AudioObject ; schema:isBasedOn <https://example.org/v> . <https://example.org/v> a schema:VideoObject ; schema:audio _:a .'),
    doc('_:a a schema:AudioObject ; schema:isBasedOn <https://example.org/p> . <https://example.org/p> a schema:Person .'))

add("MusicRecordingShape", "Violation", recording(), recording(("omit", "schema:name")), False)
add("MusicRecording-name", "Violation", recording(), recording(("omit", "schema:name")))
add("MusicRecording-url", "Violation", recording(), recording(("set", "schema:url", "<https://example.org/watch>")))
add("MusicRecording-byArtist", "Violation", recording(), recording(("add", "schema:byArtist", "<https://example.org/x>")))
add("MusicRecording-producer", "Violation", recording(), recording(("add", "schema:producer", "<https://example.org/x>")))
add("MusicRecording-recordingOf", "Violation", recording(), recording(("add", "schema:recordingOf", "_:c2")))
add("MusicRecording-url-min1", "Warning", recording(), recording(("omit", "schema:url")))

add("MusicCompositionShape", "Violation", composition(), composition(("omit", "schema:name")), False)
add("MusicComposition-name", "Violation", composition(), composition(("omit", "schema:name")))
add("MusicComposition-author", "Violation", composition(), composition(("add", "schema:author", "<https://example.org/m>")))
add("MusicComposition-composer", "Violation", composition(), composition(("add", "schema:composer", "<https://example.org/m>")))
add("MusicComposition-lyricist", "Violation", composition(), composition(("add", "schema:lyricist", "<https://example.org/m>")))

add("WebPageShape", "Violation",
    doc('<https://www.imdb.com/title/tt0000001/plotsummary/> a schema:WebPage . <https://www.imdb.com/title/tt0000001/> schema:subjectOf <https://www.imdb.com/title/tt0000001/plotsummary/> ; schema:abstract "plot" .'),
    doc('<https://www.imdb.com/title/tt0000001/wrong/> a schema:WebPage . <https://www.imdb.com/title/tt0000001/> schema:subjectOf <https://www.imdb.com/title/tt0000001/wrong/> ; schema:abstract "plot" .'))

add("ReviewShape", "Violation", review(), review(link_back=False))
add("Review-name", "Violation", review(), review(("omit", "schema:name")))
add("Review-reviewBody", "Violation", review(), review(("omit", "schema:reviewBody")))
add("Review-inLanguage", "Violation", review(), review(("omit", "schema:inLanguage")))
add("Review-itemReviewed", "Violation", review(), review(("set", "schema:itemReviewed", "<https://example.org/p>")))
add("Review-author", "Violation", review(), review(("set", "schema:author", "<https://example.org/m>")))
add("Review-reviewRating", "Violation", review(), review(("set", "schema:reviewRating", "<https://example.org/p>")))
add("Review-dateCreated", "Violation", review(), review(("set", "schema:dateCreated", '"2020"^^xsd:gYear')))

add("AggregateRatingShape", "Violation", aggregate(), aggregate(("set", "schema:bestRating", "9"), include_meta=False))
add("AggregateRating-ratingValue", "Violation", aggregate(), aggregate(("set", "schema:ratingValue", "8")))
add("AggregateRating-bestRating", "Violation", aggregate(), aggregate(("set", "schema:bestRating", "10.0")))
add("AggregateRating-worstRating", "Violation", aggregate(), aggregate(("omit", "schema:worstRating"), include_meta=False))
add("AggregateRating-imdb", "Violation", aggregate(include_meta=False), aggregate(("set", "schema:bestRating", "9"), include_meta=False), False)
add("AggregateRating-metacritic", "Violation",
    doc(emit("_:meta", "schema:AggregateRating", META_RATING)),
    doc(emit("_:meta", "schema:AggregateRating", apply(META_RATING, ("set", "schema:bestRating", "10")))),
    False)

add("RatingShape", "Violation", rating(), rating(("omit", "schema:ratingValue")), False)
add("Rating-ratingValue", "Violation", rating(), rating(("set", "schema:ratingValue", '"8"')))
add("Rating-bestRating", "Violation", rating(), rating(("set", "schema:bestRating", "10.0")))
add("Rating-worstRating", "Violation", rating(), rating(("omit", "schema:worstRating")))

add("SoftwareApplicationShape", "Violation",
    doc('_:s a schema:SoftwareApplication ; schema:name "Bot" .'),
    doc('_:s a schema:SoftwareApplication ; schema:name "Bot" ; schema:url <https://example.org/s> .'))
add("SoftwareApplication-name", "Violation",
    doc('_:s a schema:SoftwareApplication ; schema:name "Bot" .'),
    doc('_:s a schema:SoftwareApplication .'))

add("MonetaryAmountShape", "Violation", money(), money(("omit", "schema:currency")), False)
add("MonetaryAmount-currency", "Violation", money(), money(("set", "schema:currency", '"EUR"')))
add("MonetaryAmount-value", "Violation", money(), money(("set", "schema:value", '"12"')))
add("MonetaryAmount-description", "Violation", money(), money(("add", "schema:description", '"other"')))

add("PropertyValueShape", "Violation", property_value(), property_value(("omit", "schema:name")), False)
add("PropertyValue-name", "Violation", property_value(), property_value(("omit", "schema:name")))
add("PropertyValue-value", "Violation", property_value(), property_value(("set", "schema:value", '"12"')))

add("QuantitativeValueShape", "Violation", quantity(), quantity(("omit", "schema:value")), False)
add("QuantitativeValue-value", "Violation", quantity(), quantity(("set", "schema:value", "1")))
add("QuantitativeValue-unitCode", "Violation", quantity(), quantity(("set", "schema:unitCode", '"CMT"')))
add("QuantitativeValue-description", "Violation", quantity(), quantity(("omit", "schema:description")))

add("PlaceShape", "Violation", place(), place(("omit", "schema:description")), False)
add("Place-description", "Violation", place(), place(("omit", "schema:description")))

add("AwardShape", "Violation", award(), doc('_:a a schema:Award .'))
add("Award-name", "Violation", award(("add", "schema:description", '"won"')),
    award(("add", "schema:name", '"BAFTA"'), ("add", "schema:description", '"won"')))
add("Award-description", "Violation",
    doc('_:a a schema:Award ; schema:description "won" .'),
    doc('_:a a schema:Award ; schema:name "Oscar" ; schema:description "won" , "also" .'))

add("OrganizationShape", "Violation", organization(), organization(("omit", "schema:name")), False)
add("Organization-name", "Violation", organization(), organization(("omit", "schema:name")))
add("Organization-url", "Violation", organization(), organization(("omit", "schema:url")))

add("IdentifierShape", "Violation",
    doc("""
<https://www.imdb.com/title/tt0000001/> schema:name "A" ;
    schema:url <https://www.imdb.com/title/tt0000001/ratings/> ,
        <https://www.imdb.com/title/tt0000001/plotsummary/> ,
        <https://www.imdb.com/title/tt0000001/criticreviews/> ,
        <https://www.imdb.com/name/nm0000001/> ,
        <https://www.imdb.com/name/nm0000001/mediaviewer/rm9/> ,
        <https://www.imdb.com/title/tt0000001/mediaviewer/rm8/> ,
        <https://www.imdb.com/company/co0000001/> ,
        <https://www.imdb.com/video/vi0000001/> ;
    schema:countryOfOrigin <http://www.wikidata.org/entity/Q713750> .
"""),
    doc('<https://example.org/x> schema:url <https://www.imdb.com/search/title/?country_of_origin=US&ref_=tt_dt_cnt> .'))
add("IdentifierShape", "Violation",
    doc('<https://www.imdb.com/title/tt0000001/> schema:countryOfOrigin <http://www.wikidata.org/entity/Q30> .'),
    doc('<https://www.imdb.com/title/tt0000001/> schema:countryOfOrigin '
        '<https://www.imdb.com/search/title/?country_of_origin=US&ref_=tt_dt_cnt> .'))
add("IdentifierShape", "Violation",
    doc('<https://www.imdb.com/title/tt0000001/> schema:countryOfOrigin <http://www.wikidata.org/entity/Q30> .'),
    doc('<https://www.imdb.com/title/tt0000001/> schema:countryOfOrigin <https://example.org/country> .'))

add("TypingShape", "Violation",
    doc('<https://example.org/a> a schema:Person ; schema:name "A" .'),
    doc('<https://example.org/a> schema:name "A" . <https://example.org/b> a schema:Person, schema:Movie .'))

add("SelfLinkShape", "Violation",
    doc("""
<https://example.org/m> a schema:Movie ; schema:url <https://example.org/m> .
<https://example.org/o> a schema:Organization ; schema:url <https://example.org/o> .
<https://example.org/p> a schema:Person ; schema:url <https://example.org/p> .
<https://m.media-amazon.com/images/a.jpg> a schema:ImageObject ; schema:url <https://m.media-amazon.com/images/a.jpg> .
<https://example.org/v> a schema:VideoObject ; schema:embedUrl <https://example.org/v> .
"""),
    doc('<https://example.org/m> a schema:Movie ; schema:url <https://example.org/other> .'))


RETARGET = {
    "AggregateRating-imdb": URIRef("http://schema.org/AggregateRating"),
    "AggregateRating-metacritic": URIRef("http://schema.org/AggregateRating"),
}


def _shapes_graph(shape: str) -> Graph:
    graph = Graph()
    graph.parse(SHAPES_PATH, format="turtle")
    if shape in RETARGET:
        graph.add((URIRef(NS + shape), SH.targetClass, RETARGET[shape]))
    return graph


def _use_shapes(graph: Graph, shape: str, parent: str) -> list[URIRef]:
    node = URIRef(NS + (shape if shape in RETARGET else parent))
    selected: list[URIRef] = []
    seen: set = set()
    frontier = [node]
    while frontier:
        current = frontier.pop()
        if current in seen:
            continue
        seen.add(current)
        if isinstance(current, URIRef):
            selected.append(current)
        for prop in graph.objects(current, SH.property):
            frontier.append(prop)
        for or_list in graph.objects(current, SH["or"]):
            frontier.extend(graph.items(or_list))
    return selected


def _run(data: str, shape: str, parent: str, shapes: Graph):
    from pyshacl import validate

    shacl = _shapes_graph(shape)
    conforms, report, text = validate(
        data,
        shacl_graph=shacl,
        inference="none",
        advanced=True,
        abort_on_first=False,
        allow_warnings=True,
        use_shapes=_use_shapes(shapes, shape, parent),
    )
    return conforms, report, text


def _parent_of(shapes: Graph) -> dict[str, str]:
    parents = {}
    for node in shapes.subjects(RDF.type, SH.NodeShape):
        parents[str(node)[len(NS):]] = str(node)[len(NS):]
        for prop in shapes.objects(node, SH.property):
            if isinstance(prop, URIRef) and str(prop).startswith(NS):
                parents[str(prop)[len(NS):]] = str(node)[len(NS):]
    return parents


def test_shapes_parse_and_are_labelled():
    graph = Graph()
    graph.parse(SHAPES_PATH, format="turtle")
    text = SHAPES_PATH.read_text(encoding="utf-8")
    assert "imdb4m.org" not in text
    found = False
    for shape in list(graph.subjects(RDF.type, SH.NodeShape)) + list(graph.subjects(RDF.type, SH.PropertyShape)):
        found = True
        assert graph.value(shape, RDFS.label) is not None
        assert graph.value(shape, RDFS.comment) is not None
        assert graph.value(shape, SH.severity) in {SH.Violation, SH.Warning}
    assert found


def test_every_shape_has_a_fixture_and_warnings_are_listed():
    graph = Graph()
    graph.parse(SHAPES_PATH, format="turtle")
    names = {str(s)[len(NS):] for s in graph.subjects(RDF.type, SH.NodeShape)}
    names |= {str(s)[len(NS):] for s in graph.subjects(RDF.type, SH.PropertyShape)}
    covered = {case[0] for case in CASES}
    assert names == covered
    warnings = set()
    for shape in list(graph.subjects(RDF.type, SH.NodeShape)) + list(graph.subjects(RDF.type, SH.PropertyShape)):
        if graph.value(shape, SH.severity) == SH.Warning:
            warnings.add(str(shape)[len(NS):])
    assert warnings == set(EXPECTED)


@pytest.mark.parametrize("case", CASES, ids=[case[0] for case in CASES])
def test_shape_fixture(case):
    graph = Graph()
    graph.parse(SHAPES_PATH, format="turtle")
    parents = _parent_of(graph)
    shape, severity, ok, bad, source = case
    parent = parents[shape]
    sev = SH.Violation if severity == "Violation" else SH.Warning
    ok_conforms, ok_report, ok_text = _run(ok, shape, parent, graph)
    assert ok_conforms and not list(ok_report.subjects(RDF.type, SH.ValidationResult)), f"{shape} ok\n{ok_text}\n{ok}"
    bad_conforms, bad_report, bad_text = _run(bad, shape, parent, graph)
    hits = [bad_report.value(r, SH.resultSeverity) for r in bad_report.subjects(RDF.type, SH.ValidationResult)
            if bad_report.value(r, SH.sourceShape) == URIRef(NS + shape)]
    if severity == "Violation":
        assert not bad_conforms, f"{shape} bad should violate\n{bad_text}\n{bad}"
    else:
        assert bad_conforms, f"{shape} warning should still conform\n{bad_text}\n{bad}"
        assert not any(bad_report.value(r, SH.resultSeverity) == SH.Violation
                       for r in bad_report.subjects(RDF.type, SH.ValidationResult)), bad_text
    if source:
        assert hits and all(hit == sev for hit in hits), f"{shape} source\n{bad_text}\n{bad}"
    else:
        assert any(bad_report.value(r, SH.resultSeverity) == sev
                   for r in bad_report.subjects(RDF.type, SH.ValidationResult)), bad_text
