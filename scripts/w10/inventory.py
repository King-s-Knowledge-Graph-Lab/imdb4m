#!/usr/bin/env python3
"""W10 Part A: inventory of the literal predicates of the released graph (no API calls, read only).

    python -m scripts.w10.inventory [--kg data/kg/v1.2/imdb_kg_v1.2.ttl.gz]

1. Profiles every literal predicate, per subject class: triples, distinct values, mean and maximum length in
   characters, and the share of values that read as prose (at least ``PROSE_MIN_WORDS`` words and a sentence end).
2. Confirms the scope of the handover (``scripts.w10.common.classify``) against the expected counts, and lists every
   other predicate (and subject class) whose literals look like free text: a mean length above ``FREE_TEXT_MEAN``
   characters or a prose share above ``PROSE_SHARE``. These are reported, never added to the scope.
3. Counts what the bijection of Part D depends on: in-scope strings that are also the object of an out-of-scope
   triple (one literal node of the graph and of RotatE, which a replacement would split), strings shared by two
   in-scope types (one paraphrase), and usernames that are also paraphrased strings.

Writes ``results/w10/inventory_predicates.csv`` and ``results/w10/inventory.json`` (numbers only) and the marker
``inventory``. The texts are held in memory only.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from rdflib import BNode, Literal

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.w10 import common as c  # noqa: E402

FREE_TEXT_MEAN = 60.0
PROSE_MIN_WORDS = 10
PROSE_SHARE = 0.2
SENTENCE_END = re.compile(r"[.!?][\"')\]]?\s*$|[.!?]\s+[A-Z]")
# Predicates and classes the handover puts out of scope as facts (Part A, "Out of scope").
DECLARED_OUT_OF_SCOPE = {
    ("schema:caption", "ImageObject"): "image captions (facts)",
    ("schema:keywords", "Movie"): "keywords (facts)",
    ("schema:name", "Movie"): "names of titles (facts)",
    ("schema:name", "Person"): "names of persons (facts)",
    ("schema:alternateName", "Person"): "alternate names (facts)",
    ("schema:alternateName", "Movie"): "alternate names (facts)",
    ("schema:characterName", "PerformanceRole (blank)"): "character names (facts)",
    ("schema:description", "MonetaryAmount (blank)"): "descriptions of blank nodes (facts)",
    ("schema:description", "QuantitativeValue (blank)"): "descriptions of blank nodes (facts)",
    ("schema:description", "Place (blank)"): "descriptions of blank nodes (facts)",
    ("schema:description", "Award (blank)"): "descriptions of blank nodes (facts)",
    ("schema:name", "SoftwareApplication (blank)"): "the AI author's name (fixed)",
}


def short(iri) -> str:
    s = str(iri)
    return "schema:" + s[len(c.SCHEMA):] if s.startswith(c.SCHEMA) else s


def class_label(node, types: Dict[object, set]) -> str:
    ts = sorted(short(t).replace("schema:", "") for t in types.get(node, ()))
    label = "|".join(ts) or "(untyped)"
    return label + (" (blank)" if isinstance(node, BNode) else "")


def is_prose(text: str) -> bool:
    return len(text.split()) >= PROSE_MIN_WORDS and bool(SENTENCE_END.search(text))


class Profile:
    def __init__(self):
        self.n = 0
        self.values = set()
        self.total_len = 0
        self.max_len = 0
        self.prose = 0
        self.empty = 0
        self.datatypes = Counter()
        self.languages = Counter()

    def add(self, lit: Literal) -> None:
        s = str(lit)
        self.n += 1
        self.values.add(lit)
        self.total_len += len(s)
        self.max_len = max(self.max_len, len(s))
        self.prose += is_prose(s)
        self.empty += not s.strip()
        self.datatypes[short(lit.datatype) if lit.datatype else ""] += 1
        self.languages[lit.language or ""] += 1

    def row(self) -> dict:
        return {"triples": self.n, "distinct": len(self.values), "mean_length": round(self.total_len / self.n, 1),
                "max_length": self.max_len, "prose_share": round(self.prose / self.n, 3), "empty": self.empty,
                "datatypes": "|".join(f"{k or 'plain'}:{v}" for k, v in sorted(self.datatypes.items())),
                "languages": "|".join(f"{k or 'none'}:{v}" for k, v in sorted(self.languages.items()))}


def free_text(row: dict) -> bool:
    return row["mean_length"] > FREE_TEXT_MEAN or row["prose_share"] > PROSE_SHARE


def run(kg: Path) -> dict:
    t0 = time.time()
    g = c.load_graph(kg)
    types = c.types_of(g)
    per_pc: Dict[tuple, Profile] = defaultdict(Profile)
    per_p: Dict[str, Profile] = defaultdict(Profile)
    for s, p, o in g:
        if isinstance(o, Literal):
            per_pc[(short(p), class_label(s, types))].add(o)
            per_p[short(p)].add(o)

    inside, outside = c.classify(g, types)
    units = c.text_units(inside)
    scope_pc = Counter((short(o.predicate), class_label(o.subject, types), o.type) for o in inside)
    in_scope_pairs = {(p, cl) for p, cl, _ in scope_pc}

    rows: List[dict] = []
    for (p, cl), prof in sorted(per_pc.items()):
        r = {"predicate": p, "subject_class": cl, **prof.row()}
        r["in_scope_triples"] = sum(v for (pp, cc, _), v in scope_pc.items() if (pp, cc) == (p, cl))
        r["scope_types"] = "|".join(sorted({t for (pp, cc, t) in scope_pc if (pp, cc) == (p, cl)}))
        r["free_text_by_rule"] = free_text(r)
        r["declared_out_of_scope"] = DECLARED_OUT_OF_SCOPE.get((p, cl), "")
        rows.append(r)

    flagged = [{k: r[k] for k in ("predicate", "subject_class", "triples", "distinct", "mean_length", "max_length",
                                  "prose_share", "declared_out_of_scope")}
               for r in rows if r["free_text_by_rule"] and (r["predicate"], r["subject_class"]) not in in_scope_pairs]

    # Scope against the handover.
    occ_by_type = Counter(o.type for o in inside)
    distinct_by_type = {t: len({o.literal for o in inside if o.type == t}) for t in c.TEXT_TYPES}
    scope = {t: {"triples": occ_by_type.get(t, 0), "distinct": distinct_by_type[t],
                 "expected_triples": c.EXPECTED_SCOPE.get(t), "expected_distinct": c.EXPECTED_DISTINCT.get(t)}
             for t in c.TEXT_TYPES}
    for t, v in scope.items():
        v["matches_expected"] = ((v["expected_triples"] is None or v["triples"] == v["expected_triples"])
                                 and (v["expected_distinct"] is None or v["distinct"] == v["expected_distinct"]))
    ai = c.ai_reviews(g, types)
    reviews = {s for s, ts in types.items() if c.C_REVIEW in ts}
    authors = c.review_authors(g, types)
    scope["review_title"]["user_reviews"] = len(reviews - ai)
    scope["review_title"]["ai_summaries_named_Summary_kept"] = sum(
        1 for r in ai for o in g.objects(r, c.S_NAME) if str(o) == c.AI_SUMMARY_NAME)
    scope["review_body"]["of_ai_summaries"] = sum(1 for o in inside if o.type == "review_body" and o.subject in ai)
    scope["review_body"]["of_user_reviews"] = sum(1 for o in inside if o.type == "review_body" and o.subject not in ai)
    scope[c.USERNAME]["author_nodes"] = len(authors)
    scope[c.USERNAME]["authors_with_several_reviews"] = sum(1 for v in authors.values() if len(v) > 1)
    names_per_author = Counter(len(list(g.objects(a, c.S_NAME))) for a in authors)
    scope[c.USERNAME]["names_per_author_node"] = dict(sorted(names_per_author.items()))
    scope[c.USERNAME]["usernames_with_several_author_nodes"] = sum(
        1 for v in Counter(o.literal for o in inside if o.type == c.USERNAME).values() if v > 1)
    scope[c.USERNAME]["labels_IMDb_user_1_to_N"] = distinct_by_type[c.USERNAME]

    # The bijection of Part D.
    out_values = defaultdict(Counter)
    for s, p, o in outside:
        out_values[o][(short(p), class_label(s, types))] += 1
    shared_out = defaultdict(Counter)
    shared_out_units = Counter()
    for u in units.values():
        if u.literal in out_values:
            shared_out_units[u.type] += 1
            for pc, n in out_values[u.literal].items():
                shared_out[u.type][f"{pc[0]} on {pc[1]}"] += n
    multi = Counter("+".join(u.types) for u in units.values() if len(u.types) > 1)
    lang_dt = Counter((u.literal.language or "", short(u.literal.datatype) if u.literal.datatype else "")
                      for u in units.values())
    empty_in_scope_positions = sum(1 for s, p, o in outside if isinstance(o, Literal) and c.is_empty(o) and (
        (p == c.S_ABSTRACT) or (p == c.S_REVIEW_BODY) or (p == c.S_DESCRIPTION
                                                          and (c.C_PERSON in types.get(s, ()) or c.C_VIDEO in types.get(s, ())))))

    side = {}
    in_lits = {u.literal for u in units.values()}
    for name, path in c.SIDELINE_GRAPHS.items():
        sg = c.load_graph(path)
        side[name] = {"path": c.rel(path), "sha256": c.sha256_file(path), "triples": len(sg),
                      "in_scope_literal_objects": sum(1 for _, _, o in sg if isinstance(o, Literal) and o in in_lits)}

    units_by_type = Counter(u.type for u in units.values())
    report = {
        "task": "w10-inventory",
        "kg": {"path": c.rel(kg), "sha256": c.sha256_file(kg), "expected_sha256": c.INPUT_SHA256, "triples": len(g)},
        "thresholds": {"free_text_mean_length": FREE_TEXT_MEAN, "prose_min_words": PROSE_MIN_WORDS,
                       "prose_share": PROSE_SHARE},
        "literal_predicates": len(per_p),
        "literal_predicate_class_pairs": len(rows),
        "per_predicate": {p: prof.row() for p, prof in sorted(per_p.items())},
        "scope": scope,
        "free_text_outside_scope": flagged,
        "text_units": {"total": len(units), "by_primary_type": dict(units_by_type),
                       "to_paraphrase": sum(v for t, v in units_by_type.items() if t != c.USERNAME),
                       "strings_in_several_types": dict(multi),
                       "language_datatype": {f"{k[0] or 'none'}/{k[1] or 'plain'}": v for k, v in lang_dt.items()}},
        "shared_with_out_of_scope": {
            "units_by_type": dict(shared_out_units),
            "triples_by_type_and_predicate": {t: dict(v) for t, v in shared_out.items()},
            "note": ("each such string is one literal node, in the graph and in RotatE; replacing only its in-scope "
                     "occurrences would split the node (Part D requires a bijection on literal nodes)"),
        },
        "usernames_also_paraphrased": sum(1 for u in units.values() if c.USERNAME in u.types and len(u.types) > 1),
        "empty_strings_kept": empty_in_scope_positions,
        "sideline_graphs": side,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    report["ok"] = (report["kg"]["sha256"] == c.INPUT_SHA256 and all(v["matches_expected"] for v in scope.values()))
    return {"report": report, "rows": rows}


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", type=Path, default=c.KG)
    ap.add_argument("--out-dir", type=Path, default=c.RESULTS)
    args = ap.parse_args(argv)
    out = run(args.kg.resolve())
    report, rows = out["report"], out["rows"]
    header = ["predicate", "subject_class", "triples", "distinct", "mean_length", "max_length", "prose_share",
              "empty", "datatypes", "languages", "in_scope_triples", "scope_types", "free_text_by_rule",
              "declared_out_of_scope"]
    c.atomic_write_csv(args.out_dir / "inventory_predicates.csv", header, ([r[h] for h in header] for r in rows))
    c.atomic_write_json(args.out_dir / "inventory.json", report)
    c.write_marker("inventory", {"kg_sha256": report["kg"]["sha256"], "ok": report["ok"],
                                 "outputs": [c.rel(args.out_dir / n) for n in ("inventory_predicates.csv",
                                                                                "inventory.json")]})
    import json

    print(json.dumps({k: report[k] for k in ("kg", "scope", "free_text_outside_scope", "text_units",
                                             "shared_with_out_of_scope", "usernames_also_paraphrased",
                                             "empty_strings_kept", "sideline_graphs")}, indent=1))
    print("INVENTORY:", "scope as expected" if report["ok"] else "scope differs from the handover (see 'scope')")
    return 0


if __name__ == "__main__":
    sys.exit(main())
