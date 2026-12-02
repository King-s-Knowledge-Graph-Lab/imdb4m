"""release/restore_layout.py: flat Zenodo names back to the folder layout of the v1.2 package."""
from __future__ import annotations

import hashlib
import shutil

import pytest

from release import restore_layout as rl

FILES = {
    "README.md": b"# package\n",
    "kg/imdb_kg_v1.2.ttl.gz": b"graph",
    "embeddings/image/embeddings.h5": b"image h5",
    "embeddings/video/embeddings.h5": b"video h5",
    "embeddings/kg/kg_rotate_models/full/trained_model_state_dict.pt": b"model",
}


def manifest(files):
    lines = ["# test manifest"]
    for path, data in sorted(files.items()):
        lines += [f"{rl.PATH_PREFIX}{len(data)}  {path}", f"{hashlib.sha256(data).hexdigest()}  {rl.flat_name(path)}"]
    return "\n".join(lines) + "\n"


@pytest.fixture
def flat(tmp_path):
    folder = tmp_path / "download"
    folder.mkdir()
    for path, data in FILES.items():
        (folder / rl.flat_name(path)).write_bytes(data)
    (folder / rl.MANIFEST).write_text(manifest(FILES))
    return folder


def test_flat_names():
    assert rl.flat_name("embeddings/kg/kg_rotate_models/full/trained_model_state_dict.pt") == \
        "embeddings__kg__kg_rotate_models__full__trained_model_state_dict.pt"
    assert rl.flat_name("README.md") == "README.md"


def test_round_trip(flat, capsys):
    assert rl.main(["--dir", str(flat), "--check"]) == 0
    assert rl.main(["--dir", str(flat)]) == 0
    for path, data in FILES.items():
        assert (flat / path).read_bytes() == data
    assert sorted(p.name for p in flat.iterdir() if p.is_file()) == ["MANIFEST.sha256", "README.md"]
    assert rl.main(["--dir", str(flat), "--check"]) == 0
    assert rl.main(["--dir", str(flat)]) == 0  # already restored: nothing to do
    assert "5 of 5 files OK" in capsys.readouterr().out


def test_missing_file(flat, capsys):
    (flat / rl.flat_name("embeddings/video/embeddings.h5")).unlink()
    assert rl.main(["--dir", str(flat), "--check"]) == 1
    assert "missing: embeddings/video/embeddings.h5" in capsys.readouterr().out
    assert rl.main(["--dir", str(flat)]) == 1
    assert (flat / "embeddings/image/embeddings.h5").is_file()


def test_corrupted_file(flat, capsys):
    name = rl.flat_name("kg/imdb_kg_v1.2.ttl.gz")
    (flat / name).write_bytes(b"GRAPH")  # same size, other bytes
    assert rl.main(["--dir", str(flat), "--check"]) == 1
    assert f"size or SHA-256 differs: {name}" in capsys.readouterr().out


def test_unexpected_file(flat, capsys):
    (flat / "notes.txt").write_text("x")
    assert rl.main(["--dir", str(flat), "--check"]) == 1
    assert "unexpected: notes.txt" in capsys.readouterr().out


def test_never_overwrites(flat, capsys):
    target = flat / "embeddings/image/embeddings.h5"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"other")
    assert rl.main(["--dir", str(flat)]) == 1
    assert target.read_bytes() == b"other"
    assert (flat / rl.flat_name("kg/imdb_kg_v1.2.ttl.gz")).is_file()  # nothing moved
    assert "exists, not overwritten: embeddings/image/embeddings.h5" in capsys.readouterr().out


def test_sha256sum_format(flat):
    sha256sum = shutil.which("sha256sum")
    if sha256sum is None:
        pytest.skip("sha256sum not installed")
    import subprocess

    out = subprocess.run([sha256sum, "-c", "--strict", rl.MANIFEST], cwd=flat, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


@pytest.mark.parametrize("as_module", [False, True])
def test_check_leaves_no_pycache(flat, as_module):
    import subprocess
    import sys

    shutil.copyfile(rl.__file__, flat / "restore_layout.py")
    files = {**FILES, "restore_layout.py": (flat / "restore_layout.py").read_bytes()}
    (flat / rl.MANIFEST).write_text(manifest(files))
    cmd = [sys.executable, *(["-m", "restore_layout"] if as_module else ["restore_layout.py"]), "--check"]
    p = subprocess.run(cmd, cwd=flat, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    assert [d.name for d in flat.iterdir() if d.is_dir()] == []


def test_unexpected_folder(flat, capsys):
    (flat / "__pycache__").mkdir()
    assert rl.main(["--dir", str(flat), "--check"]) == 1
    assert "unexpected folder: __pycache__" in capsys.readouterr().out
    (flat / "__pycache__").rmdir()
    assert rl.main(["--dir", str(flat)]) == 0
    (flat / "embeddings" / ".ipynb_checkpoints").mkdir()
    assert rl.main(["--dir", str(flat), "--check"]) == 1
    assert "unexpected folder: embeddings/.ipynb_checkpoints" in capsys.readouterr().out
