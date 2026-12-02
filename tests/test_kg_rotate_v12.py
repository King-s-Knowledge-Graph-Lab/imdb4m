import json

import pytest

from embeddings import kg_config
from embeddings import kg_rotate as kr
from scripts.v12 import check_rotate_outputs, compare_kg_triples
from _support import requires_files

S = "http://schema.org/"


@pytest.mark.parametrize(
    "uri, expected",
    [
        ("https://www.imdb.com/title/tt0096895/", "tt0096895"),
        ("https://www.imdb.com/name/nm0000107/", "nm0000107"),
        ("https://www.imdb.com/video/vi1234567/", "vi1234567"),
        ("https://www.imdb.com/title/tt0096895/mediaviewer/rm42/", "rm42"),
        ("https://www.imdb.com/name/nm0000107/mediaviewer/rm43/", "rm43"),
    ],
)
def test_entity_ids_of_imdb_entities(uri, expected):
    assert kr._derive_uri_entity_id(uri) == expected


@pytest.mark.parametrize(
    "uri",
    [
        "https://www.imdb.com/title/tt0096895/plotsummary/",
        "https://www.imdb.com/title/tt0096895/criticreviews/",
        "https://www.imdb.com/title/tt0096895/ratings/",
        "https://www.imdb.com/name/nm0000107/bio/",
    ],
)
def test_sub_pages_do_not_take_the_entity_id(uri):
    assert kr._derive_uri_entity_id(uri) == "kg_" + kr._stable_hash(uri)


def test_movie_and_its_plot_summary_page_do_not_collide():
    movie = "https://www.imdb.com/title/tt0096895/"
    page = movie + "plotsummary/"
    records = [kr.KGEmbeddingRecord(entity_id=kr._derive_uri_entity_id(u), kg_uri=u, embedding=[1.0]) for u in (movie, page)]
    ids = {r.kg_uri: r.entity_id for r in kr._deduplicate_entity_ids(records)}
    assert ids[movie] == "tt0096895"
    assert ids[page].startswith("kg_")


def test_person_labels_variant():
    assert "person-labels" in kg_config.ALL_TRAINING_VARIANTS
    assert kg_config.VARIANT_TO_MODALITY["person-labels"] == "kg_heldout_person_labels"
    assert kg_config.VARIANT_TO_HELDOUT["person-labels"] == {S + "birthDate", S + "birthPlace"}
    assert kg_config.ALL_LABEL_PREDICATES.isdisjoint(kg_config.PERSON_LABEL_PREDICATES)
    kept, removed = kr.filter_triples(
        [("p", S + "birthDate", "d"), ("p", S + "birthPlace", "x"), ("p", S + "name", "n")],
        kg_config.VARIANT_TO_HELDOUT["person-labels"],
    )
    assert kept == [("p", S + "name", "n")] and removed == 2


TINY_KG = """
@prefix schema: <http://schema.org/> .
<https://www.imdb.com/title/tt0000001/> a schema:Movie ; schema:name "A" ; schema:genre "Drama" ;
    schema:actor <https://www.imdb.com/name/nm0000001/> , <https://www.imdb.com/name/nm0000002/> ;
    schema:subjectOf <https://www.imdb.com/title/tt0000001/plotsummary/> .
<https://www.imdb.com/title/tt0000001/plotsummary/> a schema:WebPage .
<https://www.imdb.com/title/tt0000002/> a schema:Movie ; schema:name "B" ; schema:genre "Comedy" ;
    schema:actor <https://www.imdb.com/name/nm0000001/> .
<https://www.imdb.com/name/nm0000001/> a schema:Person ; schema:name "P" ; schema:birthDate "1950-01-01" ;
    schema:birthPlace [ a schema:Place ; schema:name "Rome, Italy" ] .
<https://www.imdb.com/name/nm0000002/> a schema:Person ; schema:name "Q" ; schema:birthDate "1960-01-01" .
"""


@requires_files("results/v12_merge/stats/kg_stats_v1.2.json")
def test_tiny_training_writes_the_new_manifest_fields(tmp_path):
    pytest.importorskip("pykeen")
    kg = tmp_path / "tiny.ttl"
    kg.write_text(TINY_KG)
    out = tmp_path / "out"
    for variant in ("full", "person-labels"):
        kr.main(["--kg", str(kg), "--output-dir", str(out), "--variant", variant, "--quick", "--device", "cpu",
                 "--format", "all", "--no-save-model", "--dim", "8"])
    m = json.loads((out / "kg_rotate_person_labels_manifest.json").read_text())
    assert m["removed_triples"] == 3
    assert m["training_variant_triples"] == m["input_triples"] - 3
    assert not {S + "birthDate", S + "birthPlace"} & set(m["training_relations"])
    assert m["epochs_run"] == 5 and m["final_loss"] is not None
    assert m["num_entities"] > 0 and m["num_relations"] == len(m["training_relations"])
    assert m["gpu"] == "none" and m["wall_clock_seconds"] >= 0
    assert m["kg_path"] == str(kg)

    rc = check_rotate_outputs.main(["--dir", str(out), "--out-dir", str(tmp_path / "checks"), "--smoke",
                                    "--variants", "full", "person-labels"])
    report = json.loads((tmp_path / "checks" / "checks_smoke.json").read_text())
    assert rc == 0, report
    uri_table = report["variants"][0]["tables"]["uri"]
    assert uri_table["tt_rows"] == 2 and uri_table["nm_rows"] == 2 and uri_table["suffixed_tt_nm_ids"] == 0


def test_untyped_similar_titles_are_counted_apart_from_movies():
    from rdflib import Graph

    g = Graph().parse(data=TINY_KG + """
<https://www.imdb.com/title/tt0000002/> schema:isSimilarTo <https://www.imdb.com/title/tt0000009/> .
<https://www.imdb.com/title/tt0000001/> schema:isSimilarTo <https://www.imdb.com/title/tt0000009/> .
""", format="turtle")
    typed, untyped = check_rotate_outputs.kg_tt_iris(g)
    assert typed == {"https://www.imdb.com/title/tt0000001/", "https://www.imdb.com/title/tt0000002/"}
    assert untyped == {"https://www.imdb.com/title/tt0000009/"}

    ids = ["tt0000001", "tt0000002", "tt0000009", "nm0000001", "rm42"]
    uris = [f"https://www.imdb.com/title/{i}/" for i in ids[:3]] + [
        "https://www.imdb.com/name/nm0000001/", "https://www.imdb.com/title/tt0000001/mediaviewer/rm42/"]
    counts, problems = check_rotate_outputs.tt_row_check(ids, uris, typed, len(untyped), distinct_movies=2)
    assert counts == {"tt_rows_typed_movie": 2, "tt_rows_untyped": 1} and problems == []

    _, problems = check_rotate_outputs.tt_row_check(ids, uris, typed, untyped_tt_in_kg=279, distinct_movies=2)
    assert problems == ["untyped tt rows 1 != untyped tt IRIs in the KG 279"]
    _, problems = check_rotate_outputs.tt_row_check(ids[1:], uris[1:], typed, len(untyped), distinct_movies=2)
    assert problems == ["tt rows typed schema:Movie 1 != distinct movies 2"]


def test_compare_kg_triples_ignores_blank_node_labels(tmp_path):
    a = tmp_path / "a.ttl"
    b = tmp_path / "b.ttl"
    c = tmp_path / "c.ttl"
    a.write_text('@prefix s: <http://schema.org/> .\n<http://x/1> s:p [ s:q "v" ; s:r [ s:t "w" ] ] .\n')
    b.write_text('@prefix s: <http://schema.org/> .\n<http://x/1> s:p _:zz .\n_:zz s:q "v" ; s:r _:yy .\n_:yy s:t "w" .\n')
    c.write_text('@prefix s: <http://schema.org/> .\n<http://x/1> s:p [ s:q "v" ; s:r [ s:t "DIFFERENT" ] ] .\n')
    assert compare_kg_triples.main([str(a), str(b), "--out", str(tmp_path / "ab.txt")]) == 0
    assert "RESULT: IDENTICAL" in (tmp_path / "ab.txt").read_text()
    assert compare_kg_triples.main([str(a), str(c), "--out", str(tmp_path / "ac.txt")]) == 1
    assert "RESULT: DIFFERENT" in (tmp_path / "ac.txt").read_text()
