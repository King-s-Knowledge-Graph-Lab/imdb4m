"""The texts of the scope, as the paraphrasing run and the later parts see them (W10 Parts B–E).

``load_scope`` parses the graph once and caches, in the private folder, keyed by the graph's SHA-256:

* ``units``: every distinct in-scope original (``common.TextUnit``): key, primary type, all types, text;
* ``shared``: the keys of the originals that are also the object of an out-of-scope triple (one literal node with a
  fact, e.g. a video description "Official Trailer" that is also the name of 840 videos). Under the policy
  ``SHARED_POLICY = "keep"`` they are not paraphrased and stay as they are, as facts: replacing only their in-scope
  occurrences would split a literal node, which the bijection of Part D forbids;
* ``outside_strings``: the strings of every out-of-scope literal (a new literal must not equal one, or two nodes
  would merge);
* ``names``: the names of the person and title nodes (``checks.NameIndex``).

What is sent of a text is its ``body`` (``split``): a biography keeps its leading IMDb header ("Name. Role:
Title.") exactly as it is, and only the rest is paraphrased and checked. A text whose body has at most
``SHORT_MAX_WORDS`` words (``kept_short``; a biography that is only its header included) stays as it is, like the
shared strings, and is not sent.

``gold_units`` adds the plot answers of the gold standard that are not originals of the graph (Part E1), read from
``<private>/gold_extra.json`` (written by ``scripts.w10.gold prepare``).
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rdflib import Literal

from . import common as c

SHARED_POLICY = "keep"
SHORT_POLICY = "keep"
SHORT_MAX_WORDS = 3
PILOT_SIZE = 200
PILOT_ENDS = 5          # the shortest and the longest texts of each type
PILOT_SEED = 0
# "Name. Role: Title." then the body; the role is one to five capitalised words ("Self", "Music Department").
BIO_HEADER_RE = re.compile(r"(?P<name>[^\n]+?)\. (?P<role>[A-Z][A-Za-z]*(?:[ /&-]+[A-Za-z]+){0,4}): ")
TITLE_END_RE = re.compile(r"\.(?=\s|$)")


def split_bio(text: str, titles: set) -> Tuple[str, str]:
    """``(header, body)``: the header with the whitespace after it, kept verbatim. The title ends at the first
    ". " (or the end of the text) at which the title is a graph name; else at the first ". ", else at the end (a
    biography that is only its header)."""
    m = BIO_HEADER_RE.match(text)
    if not m:
        return "", text
    ends = [e.start() for e in TITLE_END_RE.finditer(text, m.end())]
    end = next((e for e in [*ends, len(text)] if text[m.end():e].rstrip(".") in titles),
               ends[0] if ends else len(text))
    body = text[end + 1:].lstrip()
    return text[:len(text) - len(body)], body


class Scope:
    def __init__(self, data: Dict):
        self.kg_sha256 = data["kg_sha256"]
        self.units: Dict[str, Dict] = data["units"]
        self.shared = set(data["shared"])
        self.outside_strings = set(data["outside_strings"])
        self.names = data["names"]
        self.gold: Dict[str, Dict] = {}
        self._name_index = None
        self._names_set = None
        self._split: Dict[str, Tuple[str, str]] = {}

    def split(self, key: str) -> Tuple[str, str]:
        """``(prefix, body)`` of a text: the kept biography header and the part that is paraphrased."""
        if key not in self._split:
            u = self.unit(key)
            if u["type"] == "bio":
                if self._names_set is None:
                    self._names_set = set(self.names)
                self._split[key] = split_bio(u["text"], self._names_set)
            else:
                self._split[key] = ("", u["text"])
        return self._split[key]

    def body(self, key: str) -> str:
        return self.split(key)[1]

    def is_short(self, key: str) -> bool:
        from .checks import words

        return len(words(self.body(key))) <= SHORT_MAX_WORDS

    def candidates(self) -> List[str]:
        """Every non-username unit that is not shared, plus the gold plot answers (the pilot draws from these)."""
        keys = [k for k, u in self.units.items() if u["type"] != c.USERNAME and k not in self.shared]
        return sorted(keys) + sorted(k for k in self.gold if k not in self.units)

    @property
    def kept_short(self) -> List[str]:
        return [k for k in self.candidates() if self.is_short(k)]

    @property
    def name_index(self):
        from .checks import NameIndex, build_lexicon

        if self._name_index is None:
            texts = [u["text"] for u in self.units.values() if u["type"] != c.USERNAME]
            self._name_index = NameIndex(self.names, build_lexicon(texts))
        return self._name_index

    def to_paraphrase(self) -> List[str]:
        """Keys sent to the model: every non-username unit, minus the shared ones (policy ``keep``) and the short
        ones (policy ``keep``), plus the gold plot answers that are not in the graph."""
        return [k for k in self.candidates() if not self.is_short(k)]

    def unit(self, key: str) -> Dict:
        return self.units.get(key) or self.gold[key]

    def usernames(self) -> List[str]:
        return sorted(u["text"] for u in self.units.values() if u["type"] == c.USERNAME)

    def originals(self) -> set:
        return {u["text"] for u in self.units.values()} | {u["text"] for u in self.gold.values()}


def cache_path(kg_sha: str, root: Optional[Path] = None) -> Path:
    return (root or c.private_dir()) / "cache" / f"scope_{kg_sha[:16]}.json"


def build_scope(g, kg_sha: str) -> Dict:
    types = c.types_of(g)
    inside, outside = c.classify(g, types)
    units = c.text_units(inside)
    outside_lits = {o for _, _, o in outside if isinstance(o, Literal)}
    shared = sorted(k for k, u in units.items() if u.literal in outside_lits)
    from rdflib import URIRef

    keep = {c.C_PERSON, c.C_MOVIE}
    typed = {s for s, ts in types.items() if isinstance(s, URIRef) and ts & keep}
    names = sorted({str(o) for p in (c.S_NAME, URIRef(c.SCHEMA + "alternateName"))
                    for s, o in g.subject_objects(p) if s in typed and isinstance(o, Literal)})
    return {"kg_sha256": kg_sha, "policy": SHARED_POLICY,
            "units": {k: {"key": k, "type": u.type, "types": list(u.types), "text": u.text,
                          "occurrences": u.occurrences, "in_graph": True} for k, u in sorted(units.items())},
            "shared": shared, "outside_strings": sorted({str(o) for o in outside_lits}), "names": names}


def load_scope(kg: Path = c.KG, root: Optional[Path] = None, graph=None) -> Scope:
    kg_sha = c.sha256_file(kg)
    p = cache_path(kg_sha, root)
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
    else:
        data = build_scope(graph if graph is not None else c.load_graph(kg), kg_sha)
        c.atomic_write_json(p, data)
    s = Scope(data)
    s.gold = gold_units(root)
    return s


def gold_units(root: Optional[Path] = None) -> Dict[str, Dict]:
    p = (root or c.private_dir()) / "gold_extra.json"
    if not p.exists():
        return {}
    out = {}
    for text in json.loads(p.read_text(encoding="utf-8"))["texts"]:
        k = c.text_key(text)
        out[k] = {"key": k, "type": "abstract", "types": ["gold_plot"], "text": text, "occurrences": 0,
                  "in_graph": False}
    return out


def pilot_sample(scope: Scope, size: int = PILOT_SIZE, ends: int = PILOT_ENDS, seed: int = PILOT_SEED) -> List[str]:
    """``size`` keys stratified by type (equal shares of the five paraphrased types), each share holding the
    ``ends`` shortest and ``ends`` longest texts of the type and a seeded random draw of the rest. Drawn from
    ``candidates`` (the short texts included), so that the sample is the same under every policy for them; the
    caller drops the keys that are not sent."""
    keys = [k for k in scope.candidates() if k in scope.units]
    by_type: Dict[str, List[str]] = {}
    for k in keys:
        by_type.setdefault(scope.units[k]["type"], []).append(k)
    types = [t for t in c.PARAPHRASE_TYPES if t in by_type]
    share = {t: size // len(types) + (1 if i < size % len(types) else 0) for i, t in enumerate(types)}
    rng = random.Random(seed)
    out: List[str] = []
    for t in types:
        ks = sorted(by_type[t], key=lambda k: (len(scope.units[k]["text"]), k))
        n = min(share[t], len(ks))
        e = min(ends, n // 2)
        chosen = ks[:e] + ks[len(ks) - e:] if e else []
        rest = [k for k in ks if k not in set(chosen)]
        chosen += rng.sample(rest, n - len(chosen))
        out += sorted(chosen)
    return out
