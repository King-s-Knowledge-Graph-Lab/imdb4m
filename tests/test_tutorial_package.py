import gzip
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("networkx")
pytest.importorskip("rdflib")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tutorials"))

import imdb4m_tutorial_utils as tu  # noqa: E402

MOVIES = ("tt0000001", "tt0000002", "tt0000003")
TTL = """# fixture in the serialisation of kg/imdb_kg_v1.2.ttl.gz
@prefix schema: <http://schema.org/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

<https://www.imdb.com/name/nm0000001/>
    a <http://schema.org/Person> ;
    schema:name "A Person" .

""" + "".join(f"""<https://www.imdb.com/title/{tt}/>
    a <http://schema.org/Movie> ;
    schema:contentRating "PG-13" ;
    schema:datePublished "199{i}-01-01"^^xsd:date ;
    schema:director <https://www.imdb.com/name/nm0000001/> ;
    schema:genre "Drama",
        "Romance" ;
    schema:inLanguage "English" ;
    schema:name "Movie {i}" .

""" for i, tt in enumerate(MOVIES, 1))
CQ = """PREFIX schema: <http://schema.org/>

# Q1: Who directed the movie?
SELECT ?movieName ?directorName
WHERE {
    ?movie a schema:Movie ;
           schema:name ?movieName ;
           schema:director ?director .
    ?director schema:name ?directorName .
}

# Q2: What genres does the movie belong to?
SELECT ?movieName ?genre
WHERE {
    ?movie a schema:Movie ;
           schema:name ?movieName ;
           schema:genre ?genre .
}
"""
EXPECTED = "cq,movie,n_results\nQ1,tt0000001,1\nQ2,tt0000001,2\nQ2,tt0000002,5\n"


def _table(path: Path, ids, dim: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(len(ids), dim)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({
        "entity_id": list(ids),
        "kg_uri": [f"https://www.imdb.com/title/{e}/" for e in ids],
        "source_url": [""] * len(ids),
        "filename": [f"{e}_{k}" for k, e in enumerate(ids)],
        "model_id": ["fixture"] * len(ids),
        "embedding": pa.array(list(X), type=pa.list_(pa.float32(), dim)),
    }), path)


@pytest.fixture
def package(tmp_path):
    pkg = tmp_path / "imdb4m-v1.2"
    (pkg / "kg").mkdir(parents=True)
    with gzip.open(pkg / "kg/imdb_kg_v1.2.ttl.gz", "wt", encoding="utf-8") as f:
        f.write(TTL)
    (pkg / "cq").mkdir()
    (pkg / "cq/sparql_queries.txt").write_text(CQ, encoding="utf-8")
    (pkg / "cq/expected_counts.csv").write_text(EXPECTED, encoding="utf-8")
    for k, m in enumerate(("image", "video", "audio", "text")):
        rows = [tt for tt in MOVIES for _ in range(2)]
        _table(pkg / f"embeddings/{m}/{m}_embeddings.parquet", rows, 4, k)
    for k, v in enumerate(tu.KG_VARIANTS):
        _table(pkg / "embeddings/kg" / tu.KG_VARIANT_FILENAMES[v], [*MOVIES, "nm0000001"], 4, 10 + k)
    return pkg


def test_seven_rotate_variants_under_their_v12_names():
    assert tu.KG_VARIANTS == ("full", "genre", "rating", "decade", "language", "all_labels", "person_labels")
    assert tu.KG_VARIANT_FILENAMES["person_labels"] == "kg_heldout_person_labels_embeddings.parquet"
    assert tu.modality_table(Path("e"), "image") == Path("e/image/image_embeddings.parquet")
    assert tu.modality_table(Path("e"), "kg", "decade") == Path("e/kg/kg_heldout_decade_embeddings.parquet")
    with pytest.raises(ValueError):
        tu.modality_table(Path("e"), "kg", "nope")


def test_resolve_paths_data_root_env_and_default(package, monkeypatch):
    monkeypatch.delenv(tu.PACKAGE_ENV, raising=False)
    p = tu.resolve_paths(package)
    assert p == tu.TutorialPaths(package=package.resolve(), kg_path=package.resolve() / "kg/imdb_kg_v1.2.ttl.gz",
                                 embeddings_dir=package.resolve() / "embeddings",
                                 qa_queries=package.resolve() / "cq/sparql_queries.txt",
                                 cq_expected=package.resolve() / "cq/expected_counts.csv")
    monkeypatch.setenv(tu.PACKAGE_ENV, str(package))
    assert tu.resolve_paths(None) == p
    monkeypatch.delenv(tu.PACKAGE_ENV)
    monkeypatch.setattr(tu, "project_root", lambda: package.parent / "repo")
    (package.parent / "repo/release").mkdir(parents=True)
    (package.parent / "repo/release/v1.2").symlink_to(package)
    assert tu.resolve_paths().package == package.resolve()


def test_resolve_paths_fails_clearly_without_the_package(package, tmp_path, monkeypatch):
    monkeypatch.delenv(tu.PACKAGE_ENV, raising=False)
    with pytest.raises(FileNotFoundError, match=r"not found .*missing: kg/imdb_kg_v1.2.ttl.gz.*DATA_ROOT"):
        tu.resolve_paths(tmp_path / "nowhere")
    (package / "embeddings/kg/kg_heldout_person_labels_embeddings.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="kg_heldout_person_labels_embeddings.parquet"):
        tu.resolve_paths(package)
    flat = tmp_path / "flat"
    flat.mkdir()
    (flat / "kg__imdb_kg_v1.2.ttl.gz").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="restore_layout.py"):
        tu.resolve_paths(flat)


def test_graph_labels_and_queries_from_the_package(package):
    p = tu.resolve_paths(package)
    g = tu.load_kg(p.kg_path)
    assert len(g) == 2 + 3 * 8
    labels = tu.parse_movie_labels(p.kg_path)
    assert sorted(labels) == list(MOVIES)
    assert labels["tt0000002"] == {"name": "Movie 2", "genres": ["Drama", "Romance"], "year": 1992,
                                   "decade": "1990s", "contentRating": "PG-13", "languages": ["English"]}
    g.bind("schema", "https://schema.org/", override=True, replace=True)
    cq = tu.run_competency_questions(g, p.qa_queries, p.cq_expected, "tt0000001")
    assert cq.to_dict("records") == [
        {"id": "Q1", "question": "Who directed the movie?", "rows": 1, "expected": 1, "match": True},
        {"id": "Q2", "question": "What genres does the movie belong to?", "rows": 2, "expected": 2, "match": True},
    ]
    cq = tu.run_competency_questions(g, p.qa_queries, p.cq_expected, "tt0000002")
    assert cq[["rows", "match"]].values.tolist() == [[1, False], [2, False]]
    assert cq["expected"].isna().tolist() == [True, False]


def test_cq_helpers_are_copies_of_the_package_functions(package):
    sys.path.insert(0, str(REPO))
    from cq_tests import cq_queries as pkg

    files = [package / "cq/sparql_queries.txt"]
    files += [f for f in (REPO / "QA/sparql_queries.txt",) if f.exists()]
    for f in files:
        ours, theirs = tu.parse_sparql_queries(f), pkg.parse_sparql_queries(f)
        assert ours == theirs and ours
        for name, query in ours.items():
            assert query.startswith("PREFIX schema: <http://schema.org/>")
            assert tu.query_id(name) == pkg.query_id(name)
            for iris in ([pkg.movie_iri("tt0120338")], [pkg.movie_iri("tt0000001"), pkg.movie_iri("tt0000002")]):
                assert tu.bind_movie(query, iris) == pkg.bind_movie(query, iris)
    assert str(tu.imdb_movie_uri("tt0120338")) == pkg.movie_iri("tt0120338")
    with pytest.raises(ValueError):
        tu.bind_movie("SELECT ?x {}", ["x"])


def test_loaders_read_every_modality_and_variant(package):
    p = tu.resolve_paths(package)
    emb = tu.load_movie_embeddings(p.embeddings_dir, kg_variant="full")
    assert list(emb) == list(tu.MODALITIES)
    for m, data in emb.items():
        assert list(data["ids"]) == list(MOVIES)
        np.testing.assert_allclose(np.linalg.norm(data["X"], axis=1), 1.0, rtol=1e-6)
    assert len(emb["image"]["raw_df"]) == 6 and len(emb["kg"]["raw_df"]) == 4
    variants = tu.load_kg_variants(p.embeddings_dir)
    assert list(variants) == list(tu.KG_VARIANTS)
    assert all(list(v["ids"]) == list(MOVIES) for v in variants.values())
    assert len(tu.fused_neighbors("tt0000001", emb, k=5)) == 2
    (package / "embeddings/audio/audio_embeddings.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="audio_embeddings.parquet"):
        tu.load_movie_embeddings(p.embeddings_dir)
