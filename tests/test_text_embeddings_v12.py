"""Step 6 (v1.2): text sources, row names, D18 storage, media alignment and analysis exports."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from embeddings.storage import EmbeddingAccumulator, write_all
from embeddings.text_scanner import (
    TEXT_PREDICATES,
    TEXT_PREDICATES_V11,
    KGTextScanner,
    text_source_from_filename,
)

REPO = Path(__file__).resolve().parents[1]
T = "https://www.imdb.com/title/tt0000001/"
NM = "https://www.imdb.com/name/nm0000001/"
REVIEW_A = "A great film."
REVIEW_B = "Not for me."

KG = f"""
@prefix schema: <http://schema.org/> .
<{T}> a schema:Movie ;
    schema:name "Movie" ;
    schema:abstract "Short abstract." ;
    schema:subjectOf <{T}plotsummary/> ;
    schema:review [ schema:reviewBody "{REVIEW_A}" ] , [ schema:reviewBody "{REVIEW_B}" ] ;
    schema:image <{T}mediaviewer/rm123/> , <https://example.org/still.jpg> ;
    schema:trailer <https://www.imdb.com/video/vi1/> ;
    schema:productionBudget [ schema:description "$1,000,000 (estimated)" ] .
<{T}plotsummary/> a schema:WebPage .
<{T}mediaviewer/rm123/> a schema:ImageObject ; schema:caption "Poster caption" .
<https://example.org/still.jpg> a schema:ImageObject ; schema:caption "Still caption" .
<https://www.imdb.com/video/vi1/> a schema:VideoObject ; schema:description "Trailer blurb" .
<{NM}> a schema:Person ; schema:name "Person" ; schema:description "A biography." .
<https://www.imdb.com/name/nm0000002/> a schema:Person ; schema:name "No bio" .
"""


def _scan(tmp_path, synopses=None, predicates=None):
    kg = tmp_path / "kg.ttl"
    kg.write_text(KG, encoding="utf-8")
    syn = tmp_path / "synopsis.json"
    syn.write_text(json.dumps(synopses if synopses is not None else {"tt0000001": "The full synopsis."}))
    scanner = KGTextScanner(kg, predicates=predicates, synopsis_path=syn)
    return scanner, {it.filename: it for it in scanner.scan()}


def _projections():
    spec = importlib.util.spec_from_file_location("ep", REPO / "plots" / "embedding_projections.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_v12_sources_names_and_source_urls(tmp_path):
    scanner, items = _scan(tmp_path)
    first, second = sorted([REVIEW_A, REVIEW_B], key=lambda t: hashlib.sha1(t.encode()).hexdigest())
    assert set(items) == {
        "tt0000001_abstract.txt", "tt0000001_synopsis.txt",
        "tt0000001_review_1.txt", "tt0000001_review_2.txt",
        "tt0000001_caption_rm123.txt", "tt0000001_caption_1.txt",
        "nm0000001_bio.txt",
    }
    assert items["tt0000001_review_1.txt"].text == first
    assert items["tt0000001_review_2.txt"].text == second
    assert items["tt0000001_synopsis.txt"].source_url == T + "plotsummary/"
    assert items["tt0000001_synopsis.txt"].subject_uri == T + "plotsummary/"
    assert items["tt0000001_caption_rm123.txt"].source_url == T + "mediaviewer/rm123/"
    assert items["tt0000001_abstract.txt"].source_url == T
    assert items["tt0000001_review_1.txt"].source_url == T
    bio = items["nm0000001_bio.txt"]
    assert (bio.entity_id, bio.kg_uri, bio.source_url, bio.subject_uri) == ("nm0000001", NM, NM, NM)
    assert {i.entity_id for i in items.values() if i.predicate != "bio"} == {"tt0000001"}
    assert scanner.stats["synopsis"]["entities"] == 1 and scanner.stats["bio"]["entities"] == 1


def test_trailer_and_budget_descriptions_are_not_movie_text(tmp_path):
    _, items = _scan(tmp_path, predicates=list(TEXT_PREDICATES_V11))
    assert not [i for i in items.values() if i.predicate == "description"]
    assert "description" not in TEXT_PREDICATES and "synopsis" in TEXT_PREDICATES


def test_synopsis_of_a_non_movie_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="tt9999999"):
        _scan(tmp_path, synopses={"tt0000001": "x", "tt9999999": "y"})


def test_filename_parsers_agree_on_both_conventions():
    ep = _projections()
    names = {
        "tt0096895_abstract.txt": "abstract",
        "tt0096895_synopsis.txt": "synopsis",
        "tt0096895_review_12.txt": "reviewBody",
        "tt0096895_caption_rm3401886465.txt": "caption",
        "tt0096895_caption_3.txt": "caption",
        "nm0000107_bio.txt": "bio",
        "tt0096895__description__000168__bd2b09521309.txt": "description",
        "tt0096895__reviewBody__000043__38d03c85a175.txt": "reviewBody",
        "MV5Bxyz._V1_.jpg": None,
    }
    for name, source in names.items():
        assert text_source_from_filename(name) == source, name
        assert ep.text_predicate_from_filename(name) == source, name


def test_aggregate_text_by_predicate_takes_sources_from_filenames():
    ep = _projections()
    rng = np.random.default_rng(0)
    v12 = ["tt1_abstract.txt", "tt1_synopsis.txt", "tt1_review_1.txt", "tt1_review_2.txt",
           "tt1_caption_rm1.txt", "nm1_bio.txt"]
    ids = np.array(["tt1"] * 5 + ["nm1"], dtype=object)
    out = ep.aggregate_text_by_predicate(ids, np.array(v12, dtype=object), rng.standard_normal((6, 4)))
    assert list(out) == ["text_abstract", "text_synopsis", "text_reviewBody", "text_caption"]
    v11 = ["tt1__abstract__0__a.txt", "tt1__description__0__b.txt", "tt1__reviewBody__0__c.txt",
           "tt1__caption__0__d.txt"]
    out = ep.aggregate_text_by_predicate(np.array(["tt1"] * 4, dtype=object),
                                         np.array(v11, dtype=object), rng.standard_normal((4, 4)))
    assert list(out) == ["text_abstract", "text_description", "text_reviewBody", "text_caption"]


def test_metrics_table_rows_follow_the_embedded_sources(tmp_path):
    ep = _projections()
    cell = {"decade": {"n": 10, "ncc_acc": 0.5, "silhouette_cosine": 0.1, "ari_kmeans": 0.2, "ncc_baseline": 0.25}}
    metrics = {m: cell for m in ("image", "video", "audio", "kg", "text_abstract", "text_description",
                                 "text_reviewBody", "text_caption", "text_avg", "fused")}
    out = tmp_path / "t.tex"
    ep.write_fusion_metrics_table(metrics, out, labels=("decade",))
    tex = out.read_text()
    assert "description (BGE)" in tex and "synopsis (BGE)" not in tex


def _item(modality, entity_id, kg_uri, filename, source_url=""):
    from embeddings.text_scanner import TextItem

    return TextItem(entity_id=entity_id, kg_uri=kg_uri, source_url=source_url, modality=modality,
                    filepath=f"text://{filename}", filename=filename, text="secret synopsis text",
                    predicate="synopsis", subject_uri=kg_uri)


def test_storage_writes_no_pointer_file_and_no_text(tmp_path):
    import h5py

    acc = EmbeddingAccumulator()
    acc.add(_item("text", "tt0000001", T, "tt0000001_synopsis.txt", T + "plotsummary/"),
            np.ones(1024, dtype=np.float32))
    results = write_all(acc, str(tmp_path))
    assert set(results) == {"parquet", "hdf5"}
    assert not list(tmp_path.glob("*.ttl"))
    assert pq.read_schema(tmp_path / "text_embeddings.parquet").names == [
        "entity_id", "kg_uri", "source_url", "filename", "model_id", "embedding"]
    with h5py.File(tmp_path / "embeddings.h5") as hf:
        assert set(hf["text"]) == {"embeddings", "entity_id", "filename", "kg_uri", "source_url"}
    for path in tmp_path.iterdir():
        assert b"secret synopsis text" not in path.read_bytes()


class _FakeTokenizer:
    def __call__(self, text, **_):
        return {"input_ids": list(range(len(text.split())))}

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def decode(self, ids, skip_special_tokens=True):
        return " ".join("w" for _ in ids)


def test_window_counts_and_report(tmp_path, monkeypatch):
    import sys
    import types

    pytest.importorskip("torch")
    if importlib.util.find_spec("transformers") is None:
        monkeypatch.setitem(sys.modules, "transformers",
                            types.SimpleNamespace(AutoModel=None, AutoTokenizer=None))
    from embeddings.embed_all import write_text_window_report
    from embeddings.text_embedder import TextEmbedder

    emb = TextEmbedder(device="cpu", dtype="float32", max_tokens=12, chunk_stride=2)
    emb._tokenizer = _FakeTokenizer()
    emb._model = object()
    emb._embed_chunks = lambda chunks: np.ones((len(chunks), 4), dtype=np.float32)
    short = _item("text", "tt1", T, "tt1_synopsis.txt")
    long = _item("text", "tt2", T, "tt2_synopsis.txt")
    long = type(long)(**{**long.__dict__, "text": " ".join(["x"] * 25)})
    list(emb.embed([short, long]))
    assert emb.window_counts == {"tt1_synopsis.txt": ("synopsis", 1), "tt2_synopsis.txt": ("synopsis", 3)}
    report = json.loads(Path(write_text_window_report(emb.window_counts, str(tmp_path))).read_text())
    assert report["per_source"]["synopsis"] == {
        "rows": 2, "min": 1, "median": 2.0, "max": 3, "rows_with_more_than_one_window": 1}


def _media_table(rows):
    emb = pa.FixedSizeListArray.from_arrays(pa.array(np.ones(len(rows) * 2, dtype=np.float32)), 2)
    cols = list(zip(*rows))
    return pa.table({
        "entity_id": list(cols[0]), "kg_uri": list(cols[1]), "source_url": list(cols[2]),
        "filename": list(cols[3]), "model_id": ["m"] * len(rows), "embedding": emb,
    })


def test_align_media_rewrites_kg_uri_and_checks_ids():
    from scripts.v12.align_media_embeddings import align_table

    iri_map = {T.rstrip("/"): T}
    table = _media_table([
        ("tt0000001", T.rstrip("/"), "", "a.jpg"),
        ("tt0000001", T.rstrip("/"), "", "b.jpg"),
        ("nm0000001", NM, "https://www.imdb.com/video/vi1/", "c.mp4"),
    ])
    aligned, rep = align_table(table, iri_map, known_iris={T, NM})
    assert aligned.column("kg_uri").to_pylist() == [T, T, NM]
    assert rep["ok"] and rep["kg_uri_rewritten_rows"] == 2 and rep["split_entities"] == []

    split = _media_table([("tt0000001", T.rstrip("/"), "", "a.jpg"), ("tt0000001", T, "", "b.jpg")])
    _, rep = align_table(split, iri_map)
    assert rep["ok"] and rep["split_entities"] == ["tt0000001"]

    clash = _media_table([("tt0000002", T, "", "a.jpg")])
    _, rep = align_table(clash, iri_map)
    assert not rep["ok"] and rep["entity_id_not_last_segment"] == ["tt0000002"]


def test_image_source_url_is_the_kg_image_node():
    from scripts.v12.align_media_embeddings import fill_image_source_urls

    viewer = NM + "mediaviewer/rm1/"
    cdn = "https://m.media-amazon.com/images/M/MV5Bhead@._V1_.jpg"
    poster = "https://m.media-amazon.com/images/M/MV5Bposter@._V1_.jpg"
    images = {
        NM: {"MV5Bhead_._V1_.jpg": [cdn, viewer]},
        T: {"MV5Bposter_._V1_.jpg": [poster]},
    }
    table = _media_table([
        ("nm0000001", NM, cdn, "MV5Bhead_._V1_.jpg"),
        ("tt0000001", T, "", "MV5Bposter_._V1_.jpg"),
        ("tt0000001", T, "", "MV5Bmissing_._V1_.jpg"),
    ])
    filled, rep = fill_image_source_urls(table, images)
    assert filled.column("source_url").to_pylist() == [viewer, poster, ""]
    assert rep["source_url_set_to_mediaviewer_image"] == 1 and rep["source_url_set_to_cdn_image"] == 1
    assert rep["rows_without_image_node"] == ["MV5Bmissing_._V1_.jpg"]


def test_kg_index_matches_iri_and_schema_url(tmp_path):
    from scripts.v12.align_media_embeddings import kg_index

    kg = tmp_path / "kg.ttl"
    kg.write_text(f"""
@prefix schema: <http://schema.org/> .
<{T}> schema:image <{T}mediaviewer/rm1/> ;
    schema:thumbnail <https://m.media-amazon.com/images/M/MV5Bposter@._V1_.jpg> .
<{T}mediaviewer/rm1/> schema:url <https://m.media-amazon.com/images/M/MV5Bstill@._V1_.jpg> .
""", encoding="utf-8")
    iris, images = kg_index(kg)
    assert images[T]["MV5Bstill_._V1_.jpg"] == [T + "mediaviewer/rm1/"]
    assert images[T]["MV5Bposter_._V1_.jpg"] == ["https://m.media-amazon.com/images/M/MV5Bposter@._V1_.jpg"]
    assert T in iris


def test_export_vectors_with_nulls_round_trip(tmp_path):
    from scripts.v12.export_analysis_inputs import build_table, check_text_avg

    a = np.array([1, 0], dtype=np.float32)
    b = np.array([0, 1], dtype=np.float32)
    avg = (a + b) / np.linalg.norm(a + b)
    cols = {
        "text_abstract": {"tt1": a, "tt2": a},
        "text_synopsis": {"tt1": b},
        "text_reviewBody": {"tt9": a},
        "text_caption": {"tt9": a},
        "text_avg": {"tt1": avg, "tt2": a},
    }
    table = build_table(["tt1", "tt2"], cols)
    pq.write_table(table, tmp_path / "t.parquet")
    back = pq.read_table(tmp_path / "t.parquet")
    assert back.column("text_synopsis").to_pylist()[1] is None
    assert check_text_avg(back, ("abstract", "synopsis", "reviewBody", "caption"))["ok"]
