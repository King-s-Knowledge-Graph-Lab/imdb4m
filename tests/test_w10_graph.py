"""W10 Parts C and D: pseudonymisation, the graph rewrite and the RotatE relabelling, on a small fake graph."""
from __future__ import annotations

import gzip
import hashlib
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from rdflib import Literal, URIRef

from _w10_fake import fake_graph, write_fake
from scripts.w10 import common as c
from scripts.w10 import pseudonymise as ps
from scripts.w10 import relabel_rotate as rr
from scripts.w10 import rewrite_graph as rg
from scripts.w10.client import mock_paraphrase
from scripts.w10.scope import Scope, build_scope


def paraphrase(text):
    return mock_paraphrase({"messages": [{"content": f"<original>\n{text}\n</original>"}]})[0] + " (new)"


@pytest.fixture
def kg(tmp_path):
    return write_fake(tmp_path / "kg" / "graph.ttl.gz", header=rg.HEADER_IN)


@pytest.fixture
def mapping(kg, tmp_path, monkeypatch):
    """Paraphrase mapping (mock) plus the pseudonyms of Part C, on the fake graph."""
    monkeypatch.setenv(c.PRIVATE_ENV, str(tmp_path / "private"))
    scope = Scope(build_scope(fake_graph(), "f" * 64))
    m = {Literal(scope.units[k]["text"]): Literal(paraphrase(scope.units[k]["text"])) for k in scope.to_paraphrase()}
    ps.run(kg, tmp_path / "private", tmp_path / "out")
    m.update(ps.load_pseudonyms(tmp_path / "private"))
    return m


# -- Part C -----------------------------------------------------------------------------------------------------

def test_pseudonyms_follow_movie_iri_then_file_order_one_label_per_username(kg, tmp_path):
    summary = ps.run(kg, tmp_path / "private", tmp_path / "out")
    assert summary["author_nodes"] == 3 and summary["usernames"] == 2
    assert summary["usernames_with_several_reviews"] == 1
    labels = {str(k): str(v) for k, v in ps.load_pseudonyms(tmp_path / "private").items()}
    assert labels == {"moviefan42": "IMDb user 1", "cinephile_7": "IMDb user 2"}
    public = (tmp_path / "out" / "pseudonyms_summary.json").read_text()
    assert "moviefan42" not in public and "cinephile_7" not in public
    assert c.read_marker("pseudonymise", tmp_path / "private")["usernames"] == 2


def test_serialisation_scan_agrees_with_the_graph(kg):
    from collections import Counter

    assert Counter(ps.serialisation_order(kg)) == Counter(ps.graph_authors(fake_graph()))


def test_pseudonym_file_is_verified(kg, tmp_path):
    ps.run(kg, tmp_path / "private", tmp_path / "out")
    p = tmp_path / "private" / ps.PSEUDONYMS_FILE
    p.write_text(p.read_text().replace("IMDb user 2", "IMDb user 9"))
    with pytest.raises(SystemExit, match="differs"):
        ps.load_pseudonyms(tmp_path / "private")


# -- Part D1 ----------------------------------------------------------------------------------------------------

def test_rewrite_is_a_bijection_and_changes_nothing_else(kg, mapping, tmp_path, monkeypatch):
    monkeypatch.setattr(c, "SIDELINE_GRAPHS", {})
    out = tmp_path / "new" / "graph.ttl.gz"
    out.parent.mkdir()
    rep = rg.rewrite(kg, tmp_path / "private", out, mapping=mapping, expected=None)
    assert rep["pre_checks"]["input_rewrite_byte_identical"]
    ck = rep["checks"]
    assert rep["ok"], ck
    assert ck["counts_unchanged"] and ck["inverse_mapped_equals_input"] and ck["literal_nodes_bijection"]
    assert ck["changed_triples"] == sum(1 for _, _, o in fake_graph() if o in mapping)
    text = gzip.open(out, "rt", encoding="utf-8").read()
    for old in mapping:
        assert f'"{old}"' not in text
    assert "IMDb user 1" in text and '"Official Trailer"' in text and '"Summary"' in text
    assert text.startswith(rg.HEADER_OUT)
    assert (out.with_suffix("")).exists()                         # the plain Turtle next to it
    assert kg.read_bytes() == kg.read_bytes() and c.sha256_file(kg) == rep["kg_in"]["sha256"]


def test_rewrite_refuses_a_mapping_that_would_split_a_shared_literal(kg, mapping, tmp_path, monkeypatch):
    monkeypatch.setattr(c, "SIDELINE_GRAPHS", {})
    bad = {**mapping, Literal("Official Trailer"): Literal("The official trailer, new")}
    out = tmp_path / "graph.ttl.gz"
    rep = rg.rewrite(kg, tmp_path / "private", out, mapping=bad, expected=None)
    assert not rep["ok"] and rep["pre_checks"]["originals_also_out_of_scope"] == 1
    assert not out.exists()


def test_rewrite_refuses_two_originals_with_one_new_literal(kg, mapping, tmp_path, monkeypatch):
    monkeypatch.setattr(c, "SIDELINE_GRAPHS", {})
    keys = sorted(mapping, key=str)
    bad = {**mapping, keys[1]: mapping[keys[0]]}
    rep = rg.rewrite(kg, tmp_path / "private", tmp_path / "g.ttl.gz", mapping=bad, expected=None)
    assert not rep["ok"] and not rep["pre_checks"]["new_literals_distinct"]


def test_rewrite_refuses_a_new_literal_that_already_exists(kg, mapping, tmp_path, monkeypatch):
    monkeypatch.setattr(c, "SIDELINE_GRAPHS", {})
    k = next(k for k in mapping if str(k).startswith("Not bad at all"))
    rep = rg.rewrite(kg, tmp_path / "private", tmp_path / "g.ttl.gz", mapping={**mapping, k: Literal("Alpha Film")},
                     expected=None)
    assert not rep["ok"] and not rep["pre_checks"]["new_literals_absent_from_input"]


# -- Part D2 ----------------------------------------------------------------------------------------------------

def node_label(node):
    from embeddings.kg_rotate import _node_label

    return _node_label(node)


def fake_rotate_tables(kg_dir, g, dim=4, seed=0):
    """The all-node table, the URI table and the two HDF5 groups of the full variant, for graph ``g``."""
    import h5py

    from embeddings.kg_rotate import _derive_uri_entity_id

    rng = np.random.default_rng(seed)
    nodes = {x for s, _, o in g for x in (s, o)}
    rows = []
    for n in nodes:
        label = node_label(n)
        if isinstance(n, URIRef):
            eid, kind, uri = _derive_uri_entity_id(str(n)), "uri", str(n)
        else:
            kind = "literal" if isinstance(n, Literal) else "bnode"
            eid, uri = f"{kind}_{hashlib.sha1(label.encode()).hexdigest()[:16]}", ""
        rows.append({"entity_id": eid, "kg_uri": uri, "source_url": "", "filename": f"kg_entity:{eid}",
                     "model_id": "pykeen/rotate/fake", "node_kind": kind, "pykeen_label": label})
    rows.sort(key=lambda r: r["entity_id"])
    X = rng.standard_normal((len(rows), dim)).astype(np.float32)
    kg_dir.mkdir(parents=True, exist_ok=True)
    cols = {k: pa.array([r[k] for r in rows], pa.string()) for k in rows[0]}
    emb = pa.FixedSizeListArray.from_arrays(pa.array(X.ravel(), pa.float32()), dim)
    pq.write_table(pa.table({**cols, "embedding": emb}), kg_dir / "kg_pykeen_entities.parquet", compression="zstd")
    uri_rows = [i for i, r in enumerate(rows) if r["node_kind"] == "uri"]
    ucols = {k: pa.array([rows[i][k] for i in uri_rows], pa.string())
             for k in ("entity_id", "kg_uri", "source_url", "filename", "model_id")}
    uemb = pa.FixedSizeListArray.from_arrays(pa.array(X[uri_rows].ravel(), pa.float32()), dim)
    pq.write_table(pa.table({**ucols, "embedding": uemb}), kg_dir / "kg_embeddings.parquet", compression="zstd")
    str_dt = h5py.string_dtype()
    with h5py.File(kg_dir / "embeddings.h5", "w") as hf:
        for name, idx, keys in (("kg", uri_rows, ("entity_id", "filename", "kg_uri", "source_url")),
                                ("kg_pykeen_entities", list(range(len(rows))),
                                 ("entity_id", "filename", "kg_uri", "node_kind", "pykeen_label", "source_url"))):
            grp = hf.create_group(name)
            grp.create_dataset("embeddings", data=X[idx])
            for k in keys:
                grp.create_dataset(k, data=[rows[i][k] for i in idx], dtype=str_dt)
            grp.attrs["count"] = len(idx)
            grp.attrs["model_id"] = "pykeen/rotate/fake"
    return rows, X


def test_model_check_numbers_entities_by_the_training_labels(tmp_path):
    torch = pytest.importorskip("torch")
    from scripts.v12.rename_country_embeddings import model_check

    trained = ["http://b/old", "http://c/x", "literal::en:aa"]
    renamed = {"http://b/old": "http://z/new"}
    current = [renamed.get(x, x) for x in trained]
    rng = np.random.default_rng(0)
    W = rng.normal(size=(3, 4)).astype(np.float32)
    v = np.concatenate([W[:, 0::2], W[:, 1::2]], axis=1)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    table = tmp_path / "t.parquet"
    pq.write_table(pa.table({"pykeen_label": current, "embedding": pa.FixedSizeListArray.from_arrays(
        pa.array(v.ravel()), 4)}), table)
    model = tmp_path / "m.pt"
    torch.save({"entity_representations.0._embeddings.weight": torch.from_numpy(W)}, model)
    assert not model_check(model, table, {}, "full")[0]["rows_match_sorted_old_labels"]
    back = rr.trained_labels(None) | {"http://z/new": "http://b/old"}
    assert model_check(model, table, {}, "full", back)[0]["rows_match_sorted_old_labels"]
    csv_path = tmp_path / "mapping.csv"
    csv_path.write_text("code,old_iri,new_iri\nB,http://b/old,http://z/new\n")
    assert rr.trained_labels(csv_path) == {"http://z/new": "http://b/old"}


def test_literal_label_rule_is_that_of_kg_rotate():
    for lit in (Literal("plain text"), Literal("chat", lang="fr"), Literal("1", datatype=URIRef(
            "http://www.w3.org/2001/XMLSchema#integer"))):
        assert rr.literal_label(lit) == node_label(lit)


def test_relabel_on_a_fake_graph(kg, mapping, tmp_path, monkeypatch):
    import h5py

    monkeypatch.setattr(c, "SIDELINE_GRAPHS", {})
    new_kg = tmp_path / "new" / "graph.ttl.gz"
    new_kg.parent.mkdir()
    assert rg.rewrite(kg, tmp_path / "private", new_kg, mapping=mapping, expected=None)["ok"]
    embed_dir = tmp_path / "emb"
    kg_dir = embed_dir / "kg"
    rows, X = fake_rotate_tables(kg_dir, set(fake_graph()))
    before = {p.name: c.sha256_file(p) for p in kg_dir.iterdir()}
    pkg = tmp_path / "package"
    pkg.mkdir()
    os.link(kg_dir / "kg_pykeen_entities.parquet", pkg / "kg_pykeen_entities.parquet")   # a built package

    rep = rr.run(embed_dir, tmp_path / "private", new_kg, mapping=mapping, variants=("full",), check_models=False)
    assert rep["ok"], json.dumps(rep, indent=1, default=str)
    v = rep["variants"]["full"]
    assert v["all_node_table"]["new_labels_present_after"] == len(mapping)
    assert v["all_node_table"]["vectors_byte_identical_rowwise"] and v["all_node_table"]["vectors_byte_identical_by_label"]
    assert v["uri_table"]["unchanged"] and v["labels_vs_new_graph"]["equal"]
    assert rep["h5_check"]["ok"]

    t = pq.read_table(kg_dir / "kg_pykeen_entities.parquet")
    labels = t.column("pykeen_label").to_pylist()
    lab = {rr.literal_label(o): rr.literal_label(n) for o, n in mapping.items()}
    assert labels == [lab.get(r["pykeen_label"], r["pykeen_label"]) for r in rows]
    for i, r in enumerate(rows):
        if r["pykeen_label"] in lab:
            eid = rr.literal_entity_id(lab[r["pykeen_label"]])
            assert t.column("entity_id")[i].as_py() == eid and t.column("filename")[i].as_py() == f"kg_entity:{eid}"
    assert c.sha256_file(kg_dir / "kg_embeddings.parquet") == before["kg_embeddings.parquet"]
    assert c.sha256_file(pkg / "kg_pykeen_entities.parquet") == before["kg_pykeen_entities.parquet"]
    with h5py.File(kg_dir / "embeddings.h5") as hf:
        assert hf["kg_pykeen_entities"]["pykeen_label"].asstr()[:].tolist() == labels
        assert np.array_equal(hf["kg_pykeen_entities"]["embeddings"][:], X)
    assert not list(kg_dir.glob("*" + rr.TMP_SUFFIX))
    assert (tmp_path / "private" / "pykeen_ids.csv").exists()


def test_relabel_against_the_old_graph_fails_and_replaces_nothing(kg, mapping, tmp_path, monkeypatch):
    monkeypatch.setattr(c, "SIDELINE_GRAPHS", {})
    embed_dir = tmp_path / "emb"
    fake_rotate_tables(embed_dir / "kg", set(fake_graph()))
    before = {p.name: c.sha256_file(p) for p in (embed_dir / "kg").iterdir()}
    rep = rr.run(embed_dir, tmp_path / "private", kg, mapping=mapping, variants=("full",), check_models=False)
    assert not rep["ok"] and not rep["variants"]["full"]["labels_vs_new_graph"]["equal"]
    assert {p.name: c.sha256_file(p) for p in (embed_dir / "kg").iterdir() if not p.name.endswith(rr.TMP_SUFFIX)} \
        == before
