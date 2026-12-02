"""Shared definitions of W10 (docs/handovers/HANDOVER_W10_text_substitution.md): the scope, the private folder,
atomic writes and the completion markers of the steps.

The private folder (``IMDB4M_Claude/text_substitution/``, outside every repository; ``IMDB4M_TEXT_SUBSTITUTION_DIR``
overrides it) holds everything that contains an original text or username: the API store, the mapping, the
examples, the manual sheets and the step markers. Committed files under ``results/w10/`` hold numbers, hashes and
identifiers only.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from rdflib import RDF, BNode, Literal, URIRef

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results" / "w10"
KG = REPO / "data" / "kg" / "v1.2" / "imdb_kg_v1.2.ttl.gz"
KG_PLAIN = REPO / "data" / "kg" / "v1.2" / "imdb_kg_v1.2.ttl"
SIDELINE_GRAPHS = {"person_audio": REPO / "data/kg/v1.2/person_audio_v1.2.ttl.gz",
                   "sameas_mappings": REPO / "data/kg/v1.2/sameas_mappings_v1.2.ttl"}
INPUT_SHA256 = "133b6366eeaccdfee35f19f87885baf3a43b6987ca22e89b800e1b331e0e85b0"
PRIVATE_ENV = "IMDB4M_TEXT_SUBSTITUTION_DIR"
BACKUP = Path.home() / "imdb4m_backup" / "imdb_kg_v1.2_pre_w10.ttl.gz"

SCHEMA = "http://schema.org/"
S_ABSTRACT = URIRef(SCHEMA + "abstract")
S_REVIEW_BODY = URIRef(SCHEMA + "reviewBody")
S_NAME = URIRef(SCHEMA + "name")
S_DESCRIPTION = URIRef(SCHEMA + "description")
S_AUTHOR = URIRef(SCHEMA + "author")
S_REVIEW = URIRef(SCHEMA + "review")
S_ITEM_REVIEWED = URIRef(SCHEMA + "itemReviewed")
C_MOVIE = URIRef(SCHEMA + "Movie")
C_REVIEW = URIRef(SCHEMA + "Review")
C_PERSON = URIRef(SCHEMA + "Person")
C_VIDEO = URIRef(SCHEMA + "VideoObject")
C_SOFTWARE = URIRef(SCHEMA + "SoftwareApplication")
AI_SUMMARY_NAME = "Summary"
AI_AUTHOR_NAME = "AI-Generated Review"

# Text types of the scope (handover, Part A). The order is the priority when one original string occurs under
# several types: the string gets one paraphrase, generated with the prompt of its first type.
PARAPHRASE_TYPES = ("abstract", "bio", "review_body", "video_description", "review_title")
USERNAME = "username"
TEXT_TYPES = (*PARAPHRASE_TYPES, USERNAME)
TYPE_CODES = {"abstract": "ab", "bio": "bi", "review_body": "rb", "video_description": "vd", "review_title": "rt",
              USERNAME: "un"}
# The paraphrasing run of the release: its own store (``store/v2``) and markers (``pilot_v2``, ``full_v2``,
# ``manual_v2``). The first pilot (``store/events.jsonl``, marker ``pilot``) was measured with other rules.
PARAPHRASE_RUN = "v2"
EXPECTED_SCOPE = {"abstract": 376, "review_body": 563, "bio": 5484, "video_description": 3847, USERNAME: 376}
EXPECTED_DISTINCT = {"video_description": 2860}


def private_dir() -> Path:
    return Path(os.environ.get(PRIVATE_ENV) or (REPO.parent / "text_substitution"))


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_key(text: str) -> str:
    """The key of an original string: SHA-256 of its UTF-8 bytes."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def rel(path: Path) -> str:
    path = Path(path).resolve()
    for base in (REPO, REPO.parent):
        try:
            return str(path.relative_to(base))
        except ValueError:
            continue
    return str(path)


# ---------------------------------------------------------------------------
# Atomic writes and step markers
# ---------------------------------------------------------------------------

def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to a temporary file in the same folder, fsync it, then rename it over ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, obj) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n")


def atomic_write_csv(path: Path, header: List[str], rows: Iterable[Iterable]) -> None:
    import csv
    import io

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    atomic_write_text(path, buf.getvalue())


def marker_path(step: str, root: Optional[Path] = None) -> Path:
    return (root or private_dir()) / "markers" / f"{step}.done.json"


def read_marker(step: str, root: Optional[Path] = None) -> Optional[dict]:
    p = marker_path(step, root)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def write_marker(step: str, info: dict, root: Optional[Path] = None) -> Path:
    """The completion marker of a step: written last, atomically, so a step without a marker did not finish."""
    p = marker_path(step, root)
    atomic_write_json(p, {"step": step, "finished": now(), "git_commit": git_commit(), **info})
    return p


def require_marker(step: str, root: Optional[Path] = None) -> dict:
    m = read_marker(step, root)
    if m is None:
        raise SystemExit(f"step {step!r} has not finished (no marker {marker_path(step, root)}); run it first")
    return m


# ---------------------------------------------------------------------------
# Scope
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Occurrence:
    """One in-scope triple: ``(subject, predicate, literal)`` of text type ``type``."""

    type: str
    subject: object
    predicate: URIRef
    literal: Literal


def is_empty(lit: Literal) -> bool:
    return not str(lit).strip()


def types_of(g) -> Dict[object, set]:
    out: Dict[object, set] = defaultdict(set)
    for s, o in g.subject_objects(RDF.type):
        out[s].add(o)
    return out


def review_authors(g, types: Dict[object, set]) -> Dict[object, List[object]]:
    """``{author node: [review nodes]}`` for the authors that are ``schema:Person`` blank nodes."""
    out: Dict[object, List[object]] = defaultdict(list)
    for review, author in g.subject_objects(S_AUTHOR):
        if C_REVIEW in types.get(review, ()) and isinstance(author, BNode) and C_PERSON in types.get(author, ()):
            out[author].append(review)
    return out


def ai_reviews(g, types: Dict[object, set]) -> set:
    """Reviews whose author is a ``schema:SoftwareApplication`` (the AI-generated summaries)."""
    return {r for r, a in g.subject_objects(S_AUTHOR)
            if C_REVIEW in types.get(r, ()) and C_SOFTWARE in types.get(a, ())}


def classify(g, types: Optional[Dict[object, set]] = None) -> Tuple[List[Occurrence], List[Tuple]]:
    """Split the literal-object triples of ``g`` into the in-scope occurrences and the rest.

    In scope (handover, Part A): ``schema:abstract`` of movies; ``schema:reviewBody`` and ``schema:name`` (titles) of
    reviews, except the fixed name "Summary" of the AI summaries; ``schema:description`` of persons (biographies, IRI
    subjects) and of ``schema:VideoObject``; ``schema:name`` of the ``schema:Person`` blank nodes that are review
    authors (usernames). Empty strings stay out.
    """
    types = types if types is not None else types_of(g)
    authors = set(review_authors(g, types))
    ai = ai_reviews(g, types)
    inside: List[Occurrence] = []
    outside: List[Tuple] = []
    for s, p, o in g:
        if not isinstance(o, Literal):
            continue
        t = None
        if not is_empty(o):
            st = types.get(s, ())
            if p == S_ABSTRACT and C_MOVIE in st:
                t = "abstract"
            elif p == S_REVIEW_BODY and C_REVIEW in st:
                t = "review_body"
            elif p == S_NAME and C_REVIEW in st and not (s in ai and str(o) == AI_SUMMARY_NAME):
                t = "review_title"
            elif p == S_DESCRIPTION and C_PERSON in st and isinstance(s, URIRef):
                t = "bio"
            elif p == S_DESCRIPTION and C_VIDEO in st:
                t = "video_description"
            elif p == S_NAME and s in authors:
                t = USERNAME
        if t is None:
            outside.append((s, p, o))
        else:
            inside.append(Occurrence(t, s, p, o))
    return inside, outside


def primary_type(types: Iterable[str]) -> str:
    ts = set(types)
    for t in TEXT_TYPES:
        if t in ts:
            return t
    raise ValueError(ts)


@dataclass
class TextUnit:
    """One distinct original literal of the scope: the unit that gets one new literal."""

    key: str            # text_key(str(literal))
    literal: Literal
    type: str           # primary type (prompt)
    types: Tuple[str, ...]
    occurrences: int
    subjects: Tuple[str, ...]

    @property
    def text(self) -> str:
        return str(self.literal)


def text_units(inside: List[Occurrence]) -> Dict[str, TextUnit]:
    """``{key: TextUnit}``. Two literals with the same string but a different language tag or datatype would share
    a key; the graph has none (checked by the inventory), and this raises if it had."""
    by_lit: Dict[Literal, List[Occurrence]] = defaultdict(list)
    for occ in inside:
        by_lit[occ.literal].append(occ)
    units: Dict[str, TextUnit] = {}
    for lit, occs in by_lit.items():
        k = text_key(str(lit))
        if k in units:
            raise ValueError(f"two in-scope literals share the string of key {k[:12]} (language or datatype differ)")
        ts = tuple(t for t in TEXT_TYPES if any(o.type == t for o in occs))
        units[k] = TextUnit(k, lit, primary_type(ts), ts, len(occs),
                            tuple(sorted({o.subject.n3() if isinstance(o.subject, URIRef) else "_:b" for o in occs})))
    return units


def load_graph(path: Path = KG):
    from scripts.utils.kg_io import load_kg

    return load_kg(path)
