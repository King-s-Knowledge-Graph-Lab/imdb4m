"""Annotators appear only as "annotator 1" and "annotator 2": no person's name in that role in any file of the
repository, in content or in file names. The patterns need no name; the author list (creators, citation,
copyright) has none of these forms. IMDb content (the graph and the crawled pages) is not scanned."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = (
    r"[Aa]nnotator.{0,3}[:=(]\s*[A-Z][a-z]+",
    r"\bby [A-Z][a-z]+ in .*annotation",
    r"\b[Aa]nnotator [A-Z][a-z]+",
    r"\b(annotated|judged|labell?ed|listened to|filled in|filled|checked|rated|classified) by [A-Z][a-z]+",
    r"\b[A-Z][a-z]+'s (annotations?|judgements?|labels?|listening|answers|class(es)?)\b",
    r"_listening_[A-Z]",
    r"_listening_(?!annotator\d|sheet|summary|clips)[A-Za-z]+\.(csv|xlsx|json|md)",
)
ANNOTATOR_RE = re.compile("|".join(f"(?:{p})" for p in PATTERNS))
INVENTED = {"Annotatorx", "annotatorx"}          # the name the tests use for an annotator
IMDB_CONTENT = ("data/movies/", "data/sample/", "data/kg/", "data/text/synopses/", "KG/")
BINARY = (".ttl", ".gz", ".nt", ".parquet", ".h5", ".xlsx", ".png", ".jpg", ".pdf", ".pt", ".pkl", ".npy", ".zip")


def repo_files():
    try:
        out = subprocess.check_output(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=ROOT,
                                      text=True, stderr=subprocess.DEVNULL)
        files = [f for f in out.splitlines() if f]
    except (subprocess.CalledProcessError, FileNotFoundError):
        files = [p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
                 if p.is_file() and not {".git", "__pycache__", ".pytest_cache"} & set(p.parts)]
    return [f for f in files if not f.startswith(IMDB_CONTENT)]


def hits(text: str):
    return [m.group(0) for m in ANNOTATOR_RE.finditer(text) if not any(n in m.group(0) for n in INVENTED)]


@pytest.mark.parametrize("sample, found", [
    ("annotator: Maria", True), ("Annotator (Maria)", True), ("judged by Maria", True),
    ("listened to by Maria in the annotation round", True), ("Maria's labels", True),
    ("W2_listening_Maria.csv", True), ("W2_listening_maria.csv", True),
    ("annotator 1 and annotator 2", False), ("W2_listening_annotator1.csv", False),
    ("listening_sheet.csv", False), ("judged by Annotatorx", False),
])
def test_patterns(sample, found):
    assert bool(hits(sample)) == found


def test_no_annotator_name_in_the_repository():
    bad = []
    for f in repo_files():
        if hits(f):
            bad.append((f, "file name"))
        if f.endswith(BINARY) or f == Path(__file__).relative_to(ROOT).as_posix():
            continue
        try:
            text = (ROOT / f).read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
        bad += [(f, h) for h in hits(text)]
    assert not bad, bad
