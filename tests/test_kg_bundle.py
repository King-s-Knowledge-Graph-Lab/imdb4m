"""RotatE bundle export/import (merge handover, Section 8b, items 5-7) on a fake bundle.

Each test builds a throwaway git repository holding the bundle code, a fake embeddings_output/v1.2/kg/ with tiny
tables for all seven variants, exports it to a fake USB folder, commits bundle_manifest.json, and runs
scripts/runs/v12_import_bundle.sh against it.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from embeddings.kg_config import ALL_TRAINING_VARIANTS, VARIANT_TO_MODALITY
from embeddings.kg_storage import (
    KGEmbeddingRecord,
    PyKEENEntityEmbeddingRecord,
    write_kg_parquet,
    write_pykeen_entities_parquet,
)
from scripts.v12 import kg_bundle

REPO = Path(__file__).resolve().parents[1]
CODE = [
    "scripts/__init__.py",
    "scripts/v12/__init__.py",
    "scripts/v12/kg_bundle.py",
    "scripts/runs/v12_import_bundle.sh",
    "scripts/runs/v12_export_bundle.sh",
    "embeddings/__init__.py",
    "embeddings/kg_config.py",
    "embeddings/kg_storage.py",
]
MANIFEST = "results/v12_merge/rotate/bundle_manifest.json"
KG = "embeddings_output/v1.2/kg"


def git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def fake_kg(kg: Path, rng):
    for variant in ALL_TRAINING_VARIANTS:
        modality = VARIANT_TO_MODALITY[variant]
        model_id = f"pykeen/rotate/imdb4m-{variant}-d4"
        uri = [
            KGEmbeddingRecord(entity_id=f"tt{i:07d}", kg_uri=f"https://www.imdb.com/title/tt{i:07d}/",
                              embedding=rng.normal(size=8).astype(np.float32))
            for i in range(5)
        ]
        write_kg_parquet(uri, kg, modality, model_id)
        nodes = [
            PyKEENEntityEmbeddingRecord(entity_id=f"kg_{i:016x}", kg_uri="", embedding=rng.normal(size=8).astype(np.float32),
                                        node_kind="literal", pykeen_label=f"lit{i}")
            for i in range(7)
        ]
        write_pykeen_entities_parquet(nodes, kg, f"{modality}_pykeen_entities", model_id)
        model_dir = kg / "kg_rotate_models" / variant
        model_dir.mkdir(parents=True)
        (model_dir / "trained_model_state_dict.pt").write_bytes(rng.bytes(64))
        (model_dir / "best-loss-model.pt").write_bytes(rng.bytes(64))
        (model_dir / "training_summary.json").write_text(json.dumps({"variant": variant}))
        (kg / f"kg_rotate_{variant.replace('-', '_')}_manifest.json").write_text(json.dumps({"variant": variant}))
    (kg / "kg_rotate_runs.json").write_text("[]")
    (kg / "embeddings.h5").write_bytes(b"not in the bundle")


@pytest.fixture
def setup(tmp_path):
    repo = tmp_path / "repo"
    for rel in CODE:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / rel, repo / rel)
    kg = repo / KG
    fake_kg(kg, np.random.default_rng(0))
    run = {"outputs": [{"path": f"{KG}/{p}", "sha256": kg_bundle.sha256(kg / p)}
                       for p in kg_bundle.files_under(kg)]}
    (repo / "results/v12_merge/rotate").mkdir(parents=True)
    (repo / "results/v12_merge/rotate/run_manifest.json").write_text(json.dumps(run))
    usb = tmp_path / "usb"
    usb.mkdir()
    r = subprocess.run(["bash", "scripts/runs/v12_export_bundle.sh", str(usb)], cwd=repo,
                       capture_output=True, text=True, env={**os.environ, "PYTHON": sys.executable})
    assert r.returncode == 0, r.stderr
    git(repo, "init", "-q")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A", "-f", "scripts", "embeddings", "results")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "fake")
    # The laptop has no kg/ yet: the workstation's copy stays behind.
    shutil.move(str(kg), str(tmp_path / "workstation_kg"))
    return repo, usb, usb / kg_bundle.BUNDLE_DIRNAME


def run_import(repo, usb):
    return subprocess.run(["bash", "scripts/runs/v12_import_bundle.sh", str(usb)], cwd=repo, capture_output=True,
                          text=True, env={**os.environ, "PYTHON": sys.executable})


def test_export_writes_only_the_bundle(setup):
    repo, usb, bundle = setup
    manifest = json.loads((repo / MANIFEST).read_text())
    assert [f["path"] for f in manifest["files"]] == kg_bundle.bundle_files()
    assert len(manifest["files"]) == 36 and manifest["model_file"] == "trained_model_state_dict.pt"
    on_drive = kg_bundle.files_under(bundle)
    assert on_drive == kg_bundle.bundle_files()
    assert not any(p.endswith(("best-loss-model.pt", "embeddings.h5")) for p in on_drive)


def test_import_ok_and_h5_rebuilt(setup):
    repo, usb, _ = setup
    r = run_import(repo, usb)
    assert r.returncode == 0, r.stdout + r.stderr
    kg = repo / KG
    assert not (repo / f"{KG}.import").exists()
    report = json.loads((repo / "results/v12_merge/rotate/bundle_import.json").read_text())
    assert report["all_checks_pass"] and report["groups"] == 14
    with h5py.File(kg / "embeddings.h5", "r") as hf:
        assert sorted(hf) == sorted(f[: -len(".parquet")].removesuffix("_embeddings")
                                    for f in kg_bundle.bundle_files() if f.endswith(".parquet"))
        assert hf["kg"]["embeddings"].shape == (5, 8)
        assert hf["kg_pykeen_entities"]["node_kind"].asstr()[0] == "literal"


def test_wrong_checksum_stops_before_kg_dir(setup):
    repo, usb, bundle = setup
    target = bundle / "kg_rotate_models/full/trained_model_state_dict.pt"
    data = bytearray(target.read_bytes())
    data[10] ^= 0xFF
    target.write_bytes(bytes(data))
    r = run_import(repo, usb)
    assert r.returncode != 0
    assert "checksum_mismatch (1)" in r.stderr and "trained_model_state_dict.pt" in r.stderr
    assert not (repo / KG).exists()


def test_missing_file_stops(setup):
    repo, usb, bundle = setup
    (bundle / "kg_heldout_genre_pykeen_entities.parquet").unlink()
    r = run_import(repo, usb)
    assert r.returncode != 0 and "missing (1)" in r.stderr
    assert not (repo / KG).exists() and not (repo / f"{KG}.import").exists()


def test_extra_file_stops(setup):
    repo, usb, bundle = setup
    (bundle / "kg_rotate_models/full/best-loss-model.pt").write_bytes(b"x")
    r = run_import(repo, usb)
    assert r.returncode != 0 and "extra (1)" in r.stderr and "best-loss-model.pt" in r.stderr
    assert not (repo / KG).exists()


def test_size_mismatch_stops(setup):
    repo, usb, bundle = setup
    with open(bundle / "kg_rotate_runs.json", "a") as f:
        f.write(" ")
    r = run_import(repo, usb)
    assert r.returncode != 0 and "wrong_size (1)" in r.stderr


def test_manifest_must_match_git(setup):
    repo, usb, _ = setup
    path = repo / MANIFEST
    manifest = json.loads(path.read_text())
    manifest["files"][0]["sha256"] = "0" * 64
    path.write_text(json.dumps(manifest))
    r = run_import(repo, usb)
    assert r.returncode != 0 and "differs from git" in r.stderr


def test_existing_kg_dir_stops(setup):
    repo, usb, _ = setup
    (repo / KG).mkdir(parents=True)
    r = run_import(repo, usb)
    assert r.returncode != 0 and "move it aside" in r.stderr


def test_export_stops_when_run_manifest_differs(tmp_path):
    kg = tmp_path / "kg"
    fake_kg(kg, np.random.default_rng(1))
    run = tmp_path / "run_manifest.json"
    run.write_text(json.dumps({"outputs": [{"path": f"{kg}/{p}", "sha256": "0" * 64} for p in kg_bundle.files_under(kg)]}))
    rc = kg_bundle.main(["export", "--kg-dir", str(kg), "--dest", str(tmp_path / "usb"),
                         "--manifest-out", str(tmp_path / "m.json"), "--run-manifest", str(run)])
    assert rc == 1 and not (tmp_path / "m.json").exists()


def test_rebuild_is_bit_identical(tmp_path):
    """rebuild-h5 stores the Parquet vectors unchanged (no second normalisation)."""
    kg = tmp_path / "kg"
    rng = np.random.default_rng(2)
    vecs = rng.normal(size=(500, 16)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    recs = [KGEmbeddingRecord(entity_id=f"tt{i:07d}", kg_uri="", embedding=v) for i, v in enumerate(vecs)]
    write_kg_parquet(recs, kg, "kg", "m")
    groups = kg_bundle.rebuild_h5(kg, ["kg_embeddings.parquet"], kg / "embeddings.h5")
    assert all(r["ok"] for r in kg_bundle.check_h5(kg, groups, kg / "embeddings.h5"))


def rename_row_in_place(path: Path, row: int, **values):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    for name, value in values.items():
        col = table.column(name).to_pylist()
        col[row] = value
        table = table.set_column(table.column_names.index(name), name, pa.array(col, type=table.schema.field(name).type))
    pq.write_table(table, path)


@pytest.mark.parametrize("unsorted", ["kg_embeddings.parquet", "kg_pykeen_entities.parquet"])
def test_rebuild_refuses_tables_out_of_writer_order(tmp_path, unsorted):
    """A node renamed in place (as in the country rename) breaks the writer's row order; rebuild-h5 would re-sort."""
    kg = tmp_path / "kg"
    rng = np.random.default_rng(3)
    uri = [KGEmbeddingRecord(entity_id=f"kg_{i:016x}", kg_uri=f"https://example.org/{i}",
                             embedding=rng.normal(size=8).astype(np.float32)) for i in range(6)]
    nodes = [PyKEENEntityEmbeddingRecord(entity_id=f"kg_{i:016x}", kg_uri=f"https://example.org/{i}", node_kind="uri",
                                         pykeen_label=f"https://example.org/{i}",
                                         embedding=rng.normal(size=8).astype(np.float32)) for i in range(6)]
    write_kg_parquet(uri, kg, "kg", "m")
    write_pykeen_entities_parquet(nodes, kg, "kg_pykeen_entities", "m")
    files = ["kg_embeddings.parquet", "kg_pykeen_entities.parquet"]
    assert all(kg_bundle.writer_order_break(kg / f) is None for f in files)

    renamed = {"entity_id": "kg_ffffffffffffffff", "kg_uri": "http://www.wikidata.org/entity/Q30",
               "filename": "kg_entity:kg_ffffffffffffffff"}
    if unsorted.endswith("_pykeen_entities.parquet"):
        renamed["pykeen_label"] = renamed["kg_uri"]
    rename_row_in_place(kg / unsorted, 2, **renamed)
    assert kg_bundle.writer_order_break(kg / unsorted).startswith("sorted by (")

    with pytest.raises(SystemExit) as exc:
        kg_bundle.rebuild_h5(kg, files, kg / "embeddings.h5")
    message = str(exc.value)
    assert "rebuild-h5 refused" in message and unsorted in message and "country rename" in message
    assert "up to row 2" in message
    assert not (kg / "embeddings.h5").exists()

    sorted_only = [f for f in files if f != unsorted]
    groups = kg_bundle.rebuild_h5(kg, sorted_only, kg / "embeddings.h5")
    assert all(r["ok"] for r in kg_bundle.check_h5(kg, groups, kg / "embeddings.h5"))
