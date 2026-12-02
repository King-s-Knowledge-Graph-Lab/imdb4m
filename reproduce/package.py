"""Access to the files of the Zenodo package, flat or restored, with their SHA-256 checked before use.

The package lists every file in ``MANIFEST.sha256`` (``#> <bytes>  <path>`` followed by ``<sha256>  <flat name>``).
``read_manifest`` and ``locate`` are those of the package's own ``restore_layout.py`` (``restore_layout.py --check``),
so a file is found at its folder path if the layout is restored and under its flat Zenodo name otherwise.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Dict

REPO = Path(__file__).resolve().parents[1]
DOI = "10.5281/zenodo.24309527"
GRAPH_SHA256 = "63bba980903353014a9a9471b4d8dfaf878f037dd23ddfacf597ba71907c4001"
GRAPH = "kg/imdb_kg_v1.2.ttl.gz"


class PackageError(RuntimeError):
    pass


def _restore_layout(folder: Path):
    """The ``restore_layout`` module of the package (the copy in ``release/`` if the package lacks it)."""
    for path in (folder / "restore_layout.py", REPO / "release" / "restore_layout.py"):
        if path.is_file():
            spec = importlib.util.spec_from_file_location("imdb4m_restore_layout", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise PackageError("restore_layout.py not found in the package or in release/")


class Package:
    """``Package(folder).path("kg/imdb_kg_v1.2.ttl.gz")`` returns the file after checking its size and SHA-256."""

    def __init__(self, folder: Path, cache: Path | None = None):
        self.folder = Path(folder).resolve()
        if not (self.folder / "MANIFEST.sha256").is_file():
            raise PackageError(f"MANIFEST.sha256 not found in {self.folder}; pass the folder of the Zenodo package")
        self.rl = _restore_layout(self.folder)
        self.entries = {e.path: e for e in self.rl.read_manifest(self.folder)}
        self.cache = cache
        self.verified: Dict[str, str] = {}
        if cache is not None and cache.is_file():
            self.verified = json.loads(cache.read_text())

    @property
    def layout(self) -> str:
        restored = sum(1 for e in self.entries.values() if (self.folder / e.path).is_file())
        return "restored" if restored == len(self.entries) else "flat" if restored <= 5 else "mixed"

    def path(self, rel: str) -> Path:
        if rel not in self.entries:
            raise PackageError(f"{rel} is not listed in MANIFEST.sha256")
        e = self.entries[rel]
        p = self.rl.locate(self.folder, e)
        if p is None:
            raise PackageError(f"{rel} (Zenodo name {e.flat}) is missing from {self.folder}")
        key = f"{p}:{p.stat().st_size}:{p.stat().st_mtime_ns}"
        if self.verified.get(rel) != key:
            if p.stat().st_size != e.size or self.rl.sha256(p) != e.sha256:
                raise PackageError(f"{rel}: size or SHA-256 differs from MANIFEST.sha256")
            self.verified[rel] = key
            if self.cache is not None:
                self.cache.write_text(json.dumps(self.verified, indent=1))
        return p

    def sha256(self, rel: str) -> str:
        return self.entries[rel].sha256

    def check_graph(self) -> None:
        if self.sha256(GRAPH) != GRAPH_SHA256:
            raise PackageError(f"{GRAPH} in MANIFEST.sha256 is {self.sha256(GRAPH)}, expected {GRAPH_SHA256} "
                               f"(IMDB4M v1.2, {DOI})")
