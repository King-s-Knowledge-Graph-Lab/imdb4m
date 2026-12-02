"""The W10 needles of the exclusion checks (``docs/handovers/HANDOVER_W10_text_substitution.md``, Part E4).

* the usernames of the review authors, matched as whole tokens;
* ``FRAGMENTS_PER_TEXT`` fragments of ``FRAGMENT_LEN`` characters of every original text in scope.

Both are read at run time from the private folder of W10 (``IMDB4M_TEXT_SUBSTITUTION_DIR``, default
``IMDB4M_Claude/text_substitution/`` next to the repository): ``mapping.json`` and ``pseudonyms.json``. No needle is
written into a repository. The originals kept as they are (``kept_shared`` of the mapping, facts of the graph such
as "Official Trailer"; ``kept_short``, texts of at most three words) are not needles: they stay in the graph. Nor is
the header of a biography (``kept_prefix``), kept verbatim: fragments are drawn from the paraphrased part only.

A fragment is a window of the original on one line, starting at a word, without a quotation mark, backslash or tab,
so that it appears verbatim wherever the text is stored, including inside a Turtle string literal (where those
characters are escaped). The windows are evenly spaced; an original with no such window of the full length gives
fewer fragments.

A window that is also public text is not a fragment: the paraphrases keep names, titles and quotations verbatim,
and other literals of the graph (captions, video titles) repeat some of them. ``build`` reads every literal of the
new graph and writes the needles to ``<private>/needles.json``; without that file, only the windows of the new
texts of the mapping are avoided.

Username hits are reviewed by hand (handover: "report the hits and review them"): a hit listed in
``<private>/username_hits_reviewed.json`` (``[{"file", "username"}]``) is reported as reviewed and does not fail.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

PRIVATE_ENV = "IMDB4M_TEXT_SUBSTITUTION_DIR"
FRAGMENT_LEN = 40
FRAGMENTS_PER_TEXT = 3
BAD_CHARS = re.compile(r"[\"\\\t\r\n]")
REVIEWED_FILE = "username_hits_reviewed.json"
NEEDLES_FILE = "needles.json"


def private_dir() -> Path:
    return Path(os.environ.get(PRIVATE_ENV) or Path(__file__).resolve().parents[2] / "text_substitution")


def word_starts(text: str, length: int = FRAGMENT_LEN) -> List[int]:
    """The starts of the windows of ``length`` characters with no character of ``BAD_CHARS`` that begin a word."""
    clean = [m.span() for m in re.finditer(r"[^\"\\\t\r\n]{%d,}" % length, text)]
    return [s for a, b in clean for s in range(a, b - length + 1)
            if (s == 0 or not text[s - 1].isalnum()) and text[s].isalnum()]


def public_windows(texts: Iterable[str], length: int = FRAGMENT_LEN) -> Set[str]:
    """Every window of ``fragments_of`` in ``texts`` (the public texts a fragment must not be)."""
    return {t[s:s + length] for t in texts for s in word_starts(t, length)}


def fragments_of(text: str, length: int = FRAGMENT_LEN, n: int = FRAGMENTS_PER_TEXT,
                 public: Optional[Set[str]] = None) -> List[str]:
    """``n`` evenly spaced windows of ``length`` characters with no character of ``BAD_CHARS``, starting at a word
    and not in ``public``; each window is moved forward to the next such position if needed."""
    if len(text) < length:
        return []
    starts = [s for s in word_starts(text, length) if not public or text[s:s + length] not in public]
    if not starts:
        return []
    out: List[str] = []
    for i in range(n):
        target = round(i * (len(text) - length) / max(n - 1, 1))
        s = next((s for s in starts if s >= target), starts[-1])
        frag = text[s:s + length]
        if frag.strip() and frag not in out:
            out.append(frag)
    return out


def file_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def compute_fragments(mapping: Dict, public_texts: Iterable[str] = ()) -> Dict:
    """``{"fragments", "texts", "texts_without_fragment"}`` of the originals in scope of ``mapping``, avoiding the
    windows of its new texts and of ``public_texts``."""
    kept = {e["original"] for key in ("kept_shared", "kept_short") for e in mapping.get(key, [])}
    texts = sorted({e["original"][len(e.get("kept_prefix") or ""):] for e in mapping["entries"]
                    if e["original"] not in kept})
    public = public_windows([*(e["new"] for e in mapping["entries"]), *public_texts])
    frags: Set[str] = set()
    without = 0
    for t in texts:
        f = fragments_of(t, public=public)
        without += not f
        frags.update(f)
    return {"fragments": sorted(frags), "texts": len(texts), "texts_without_fragment": without}


def load_needles(root: Optional[Path] = None) -> Optional[Dict]:
    """``{"usernames": [...], "fragments": [...], "texts": n, "texts_without_fragment": n}``, or None when the
    private folder has no mapping (outside the laptop of the build). The fragments come from ``needles.json``
    when it was built from the current mapping."""
    root = Path(root) if root else private_dir()
    m_path, p_path = root / "mapping.json", root / "pseudonyms.json"
    if not m_path.exists() or not p_path.exists():
        return None
    pseudonyms = json.loads(p_path.read_text(encoding="utf-8"))
    built = json.loads((root / NEEDLES_FILE).read_text(encoding="utf-8")) if (root / NEEDLES_FILE).exists() else {}
    if built.get("mapping_sha256") == file_sha256(m_path):
        frags = {k: built[k] for k in ("fragments", "texts", "texts_without_fragment")}
        frags["graph_sha256"] = built.get("graph_sha256")
    else:
        frags = compute_fragments(json.loads(m_path.read_text(encoding="utf-8")))
    return {"usernames": sorted({e["username"] for e in pseudonyms["entries"]}), **frags,
            "fragment_length": FRAGMENT_LEN, "fragments_per_text": FRAGMENTS_PER_TEXT, "reviewed": reviewed_hits(root)}


def graph_literals(path: Path) -> List[str]:
    """The lexical forms of every literal of the Turtle graph at ``path`` (``.gz`` allowed)."""
    import gzip

    import pyoxigraph as ox

    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as fh:
        return sorted({q.object.value for q in ox.parse(fh, format=ox.RdfFormat.TURTLE)
                       if isinstance(q.object, ox.Literal)})


def build(graph: Path, root: Optional[Path] = None, rg: Optional[str] = None) -> Dict:
    """Write ``<private>/needles.json``: the fragments, avoiding every literal of the new ``graph``. A fragment that
    still matches the graph (a window inside a word of a literal) is dropped."""
    import shutil

    root = Path(root) if root else private_dir()
    m_path = root / "mapping.json"
    res = compute_fragments(json.loads(m_path.read_text(encoding="utf-8")), graph_literals(graph))
    rg = rg or shutil.which("rg")
    plain = Path(str(graph)[:-3]) if str(graph).endswith(".gz") and Path(str(graph)[:-3]).exists() else None
    paths = [str(plain or graph)]
    extra = () if plain else ("-z",)
    left = {m for _, m in rg_hits(rg, res["fragments"], paths, extra=extra)}
    res["fragments"] = [f for f in res["fragments"] if f not in left]
    out = {"mapping_sha256": file_sha256(m_path), "graph_sha256": file_sha256(graph), **res,
           "dropped_inside_words": len(left)}
    (root / NEEDLES_FILE).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return {k: v for k, v in out.items() if k != "fragments"} | {"fragment_count": len(res["fragments"])}


def reviewed_hits(root: Path) -> Set[Tuple[str, str]]:
    p = Path(root) / REVIEWED_FILE
    if not p.exists():
        return set()
    return {(h["file"], h["username"]) for h in json.loads(p.read_text(encoding="utf-8"))}


def digest(s: str) -> str:
    import hashlib

    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def tree_hits(root: Path, files: List[str], rg: str, needles: Optional[Dict] = None,
              load: bool = True) -> Tuple[Dict[str, List[Dict]], Optional[Dict]]:
    """The W10 scan of ``release.public_check``: ``({"original_text_fragment": [...], "username": [...]}, info)``
    over the text ``files`` of the tree at ``root``; ``info`` is None when no needle could be loaded. Matches are
    given by a SHA-256 prefix, never by the text."""
    if needles is None and load:
        needles = load_needles()
    hits: Dict[str, List[Dict]] = {"original_text_fragment": [], "username": []}
    if not needles:
        return hits, None
    allowed = needles.get("reviewed", set())
    reviewed = []
    for f, m in rg_hits(rg, needles["fragments"], files, cwd=root, extra=("--no-ignore", "--hidden")):
        hits["original_text_fragment"].append({"file": f, "match_sha256": digest(m)})
    for f, m in rg_hits(rg, needles["usernames"], files, cwd=root, words=True, extra=("--no-ignore", "--hidden")):
        (reviewed if (f, m) in allowed else hits["username"]).append({"file": f, "match_sha256": digest(m)})
    return hits, {"original_text_fragments": len(needles["fragments"]), "usernames": len(needles["usernames"]),
                  "texts_without_fragment": needles["texts_without_fragment"], "username_hits_reviewed": reviewed}


def rg_hits(rg: str, needles: List[str], paths: List[str], cwd: Optional[Path] = None, words: bool = False,
            extra: Tuple[str, ...] = ()) -> List[Tuple[str, str]]:
    """``[(path, match)]`` of every fixed-string needle (``words``: whole tokens) in ``paths``."""
    import subprocess
    import tempfile

    if not needles or not paths:
        return []
    with tempfile.TemporaryDirectory(prefix="imdb4m_w10_needles_") as tmp:
        nf = Path(tmp) / "needles.txt"
        nf.write_text("\n".join(needles) + "\n", encoding="utf-8")
        cmd = [rg, "-F", "-o", "-N", "--no-heading", "--with-filename", "-a", *extra, *(["-w"] if words else []),
               "-f", str(nf), "--", *paths]
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if proc.returncode not in (0, 1):
        raise SystemExit(f"rg failed: {proc.stderr}")
    out = []
    for line in proc.stdout.splitlines():
        f, _, m = line.partition(":")
        out.append((f, m))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write <private>/needles.json from the new graph")
    b.add_argument("--graph", type=Path, default=Path("data/kg/v1.2/imdb_kg_v1.2.ttl.gz"))
    args = ap.parse_args(argv)
    print(json.dumps(build(args.graph), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
