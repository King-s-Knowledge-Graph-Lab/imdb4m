#!/usr/bin/env python3
"""Restore the folder layout of the IMDB4M v1.2 deposit from its flat Zenodo file names.

Zenodo keeps a flat list of files, so every file of the deposit that is not at the root is uploaded under its
path with ``/`` replaced by ``__`` (``embeddings/image/embeddings.h5`` -> ``embeddings__image__embeddings.h5``).
``MANIFEST.sha256`` lists every file: a line ``#> <bytes>  <folder path>`` followed by the sha256sum line
``<sha256>  <flat name>``, so ``sha256sum -c MANIFEST.sha256`` works on the downloaded files as they are.

Run in the folder that holds the downloaded files (standard library only, Python >= 3.8):

    python restore_layout.py           # rename the files into their folders (sizes checked, nothing overwritten)
    python restore_layout.py --check   # verify the SHA-256 of every file, flat or restored; move nothing

Missing and unexpected files are reported, and so is any folder that is not one of the package's (in the flat
layout, any folder at all); the exit status is 1 if there are any (or a checksum differs).
A file is never overwritten: if its folder path is already taken by a different file, nothing is moved.
``python -m restore_layout`` would leave ``__pycache__/`` in the folder: the script removes its own bytecode
before it checks anything.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path
from typing import Dict, List, NamedTuple, Optional

MANIFEST = "MANIFEST.sha256"
PATH_PREFIX = "#> "


class Entry(NamedTuple):
    sha256: str
    size: int
    path: str
    flat: str


def flat_name(path: str) -> str:
    """The Zenodo name of a package file: its path with ``/`` replaced by ``__`` (root files keep their name)."""
    return path.replace("/", "__")


def read_manifest(folder: Path) -> List[Entry]:
    entries: List[Entry] = []
    pending: Optional[tuple] = None
    for n, line in enumerate((folder / MANIFEST).read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith(PATH_PREFIX):
            size, path = line[len(PATH_PREFIX):].split("  ", 1)
            pending = (int(size), path)
        elif line and not line.startswith("#"):
            digest, flat = line.split("  ", 1)
            if pending is None or flat_name(pending[1]) != flat:
                raise SystemExit(f"{MANIFEST} line {n}: no matching '{PATH_PREFIX}<bytes>  <path>' line for {flat}")
            entries.append(Entry(digest, pending[0], pending[1], flat))
            pending = None
    return entries


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def locate(folder: Path, e: Entry) -> Optional[Path]:
    """The file of ``e`` in ``folder``: at its folder path if already restored, else under its flat name."""
    for rel in (e.path, e.flat):
        p = folder / rel
        if p.is_file():
            return p
    return None


def unexpected_files(folder: Path, entries: List[Entry]) -> List[str]:
    known = {MANIFEST} | {e.path for e in entries} | {e.flat for e in entries}
    found = [p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()]
    return sorted(f for f in found if f not in known)


def unexpected_folders(folder: Path, entries: List[Entry]) -> List[str]:
    """Folders that hold no package file in the folder layout (``__pycache__/``, ``.ipynb_checkpoints/``, ...)."""
    known = {parent.as_posix() for e in entries for parent in Path(e.path).parents if parent != Path(".")}
    found = [p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_dir() and not p.is_symlink()]
    return sorted(d for d in found if d not in known)


def drop_own_bytecode() -> None:
    cached = globals().get("__cached__")
    if __name__ != "__main__" or not cached:
        return
    pyc = Path(cached)
    if pyc.is_file() and pyc.parent.name == "__pycache__" and pyc.name.startswith("restore_layout."):
        pyc.unlink()
        try:
            pyc.parent.rmdir()
        except OSError:
            pass


def check(folder: Path, entries: List[Entry]) -> int:
    missing, bad, ok = [], [], 0
    for e in entries:
        p = locate(folder, e)
        if p is None:
            missing.append(e.path)
        elif p.stat().st_size != e.size or sha256(p) != e.sha256:
            bad.append(p.relative_to(folder).as_posix())
        else:
            ok += 1
    return report(folder, entries, missing, bad, f"{ok} of {len(entries)} files OK")


def restore(folder: Path, entries: List[Entry]) -> int:
    moves: Dict[Path, Path] = {}
    missing, bad, conflicts = [], [], []
    for e in entries:
        src, dst = folder / e.flat, folder / e.path
        if src == dst or (dst.is_file() and not src.exists()):
            if not dst.is_file():
                missing.append(e.path)
            elif dst.stat().st_size != e.size:
                bad.append(e.path)
            continue
        if not src.is_file():
            missing.append(e.path)
        elif src.stat().st_size != e.size:
            bad.append(e.flat)
        elif dst.exists():
            conflicts.append(e.path)
        else:
            moves[src] = dst
    if conflicts:
        for c in conflicts:
            print(f"exists, not overwritten: {c}")
        print(f"nothing moved: {len(conflicts)} destination(s) already exist")
        return 1
    for src, dst in moves.items():
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.rename(src, dst)
    return report(folder, entries, missing, bad, f"{len(moves)} files moved into their folders")


def report(folder: Path, entries: List[Entry], missing: List[str], bad: List[str], summary: str) -> int:
    unexpected = unexpected_files(folder, entries)
    folders = unexpected_folders(folder, entries)
    for label, files in (("missing", missing), ("size or SHA-256 differs", bad), ("unexpected", unexpected),
                         ("unexpected folder", folders)):
        for f in files:
            print(f"{label}: {f}")
    failed = missing or bad or unexpected or folders
    print(summary + (f"; {len(missing)} missing, {len(bad)} differ, {len(unexpected)} unexpected, "
                     f"{len(folders)} unexpected folders" if failed else ""))
    return 1 if failed else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="verify every SHA-256 without moving anything")
    ap.add_argument("--dir", type=Path, default=Path("."), help="folder with the downloaded files (default: here)")
    args = ap.parse_args(argv)
    drop_own_bytecode()
    folder = args.dir.resolve()
    if not (folder / MANIFEST).is_file():
        print(f"{MANIFEST} not found in {folder}")
        return 1
    entries = read_manifest(folder)
    return check(folder, entries) if args.check else restore(folder, entries)


if __name__ == "__main__":
    sys.exit(main())
