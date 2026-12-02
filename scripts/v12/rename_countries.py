#!/usr/bin/env python3
"""Rename the 27 schema:countryOfOrigin nodes of the v1.2 graph to their Wikidata items (decision #33).

    python -m scripts.v12.rename_countries

Reads ``data/kg/v1.2/imdb_kg_v1.2.ttl.gz`` and ``results/country_rename/mapping.csv`` (written by
``scripts/v12/country_mapping.py``) and rewrites the graph in place with the deterministic writer of
``build_kg_v12.py``. Pure renaming: no triple is added or removed. Before writing, the input graph is rewritten
alone and must reproduce the input file byte for byte. The written file is re-read and checked (handover
Section 3.2); the graph is replaced only if every check passes. Results go to the ``graph`` section of
``results/country_rename/checks.json``.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, Optional

from rdflib import RDF, BNode, Literal, URIRef

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.utils.kg_io import load_kg  # noqa: E402
from scripts.v12.build_kg_v12 import git_commit, sha256  # noqa: E402
from scripts.v12.merge_person_audio import AUDIO_HEADER, BUILD_HEADER, PREFIXES  # noqa: E402
from scripts.v12.turtle_writer import write_turtle_gz  # noqa: E402

COUNTRY_HEADER = (
    "# schema:countryOfOrigin nodes renamed from IMDb search pages to Wikidata items by\n"
    "# scripts/v12/rename_countries.py (docs/handovers/HANDOVER_country_rename.md; no triple added or removed).\n"
)
COUNTRY = URIRef("http://schema.org/countryOfOrigin")
WIKIDATA_ITEM_RE = re.compile(r"^http://www\.wikidata\.org/entity/Q\d+$")
INPUT_SHA256 = "4ae13573099578e161dc14e6b7f2e3a08f69f986b0820723a8dcf4540f75959d"
EXPECTED = {
    "triples": 1_802_289,
    "nodes": 656_384,
    "uri_nodes": 139_981,
    "literal_nodes": 259_481,
    "bnode_nodes": 256_922,
    "predicates": 60,
    "classes": 19,
}


def load_mapping(path: Path) -> Dict[URIRef, URIRef]:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {URIRef(r["old_iri"]): URIRef(r["new_iri"]) for r in rows}


def update_checks(path: Path, section: str, value: dict) -> None:
    checks = json.loads(path.read_text()) if path.exists() else {}
    checks[section] = value
    path.write_text(json.dumps(checks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def graph_counts(triples: Iterable[tuple]) -> dict:
    """The definitions of scripts/analysis/kg_statistics.py (nodes = subjects | objects)."""
    nodes, preds, classes = set(), set(), set()
    n = 0
    for s, p, o in triples:
        n += 1
        nodes.add(s)
        nodes.add(o)
        preds.add(p)
        if p == RDF.type:
            classes.add(o)
    return {
        "triples": n,
        "nodes": len(nodes),
        "uri_nodes": sum(1 for x in nodes if isinstance(x, URIRef)),
        "literal_nodes": sum(1 for x in nodes if isinstance(x, Literal)),
        "bnode_nodes": sum(1 for x in nodes if isinstance(x, BNode)),
        "predicates": len(preds),
        "classes": len(classes),
    }


def canonical_triples(triples: Iterable[tuple]) -> Counter:
    """Multiset of N3 triples with every blank node replaced by a hash of its content, as in
    scripts/v12/compare_kg_triples.py (outgoing predicates and objects, recursively; the graph has no
    blank-node cycles)."""
    triples = list(triples)
    out_edges = defaultdict(list)
    for s, p, o in triples:
        if isinstance(s, BNode):
            out_edges[s].append((p, o))
    labels: dict = {}

    def label(b: BNode, stack: frozenset = frozenset()) -> str:
        if b in labels:
            return labels[b]
        if b in stack:
            raise ValueError(f"blank-node cycle through {b}")
        parts = sorted(f"{p.n3()} {label(o, stack | {b}) if isinstance(o, BNode) else o.n3()}"
                       for p, o in out_edges.get(b, ()))
        labels[b] = "_:h" + hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()[:20]
        return labels[b]

    sys.setrecursionlimit(10000)
    return Counter(
        f"{label(s) if isinstance(s, BNode) else s.n3()} {p.n3()} {label(o) if isinstance(o, BNode) else o.n3()}"
        for s, p, o in triples
    )


def occurrences(triples: Iterable[tuple], iris: set) -> Dict[str, Counter]:
    """For each IRI of ``iris``: Counter of ``position:predicate`` over every triple it occurs in."""
    out: Dict[str, Counter] = {str(i): Counter() for i in iris}
    for s, p, o in triples:
        for pos, x in (("subject", s), ("predicate", p), ("object", o)):
            if x in iris:
                out[str(x)][f"{pos}:{p}"] += 1
    return out


def turtle_body(path: Path) -> str:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        text = fh.read()
    return text[text.index("@prefix"):]


def rename(kg: Path, mapping_path: Path, out: Path, sideline: Dict[str, Path]) -> dict:
    t0 = time.time()
    mapping = load_mapping(mapping_path)
    inverse = {v: k for k, v in mapping.items()}
    old_iris, new_iris = set(mapping), set(mapping.values())
    kg_sha = sha256(kg)
    report: dict = {"kg_in": {"path": str(kg.relative_to(REPO)), "sha256": kg_sha},
                    "mapping": {"path": str(mapping_path.relative_to(REPO)), "sha256": sha256(mapping_path),
                                "rows": len(mapping)}}
    pre = {
        "input_sha256_expected": kg_sha == INPUT_SHA256,
        "mapping_rows_27": len(mapping) == 27 and len(new_iris) == 27,
        "new_iris_wikidata_items": all(WIKIDATA_ITEM_RE.match(str(n)) for n in new_iris),
    }

    print(f"loading {kg} ...", flush=True)
    base = set(load_kg(kg))
    with tempfile.TemporaryDirectory() as tmp:
        again = Path(tmp) / "rewrite.ttl.gz"
        write_turtle_gz(base, again, PREFIXES, header=BUILD_HEADER + AUDIO_HEADER + "\n")
        pre["input_rewrite_byte_identical"] = sha256(again) == kg_sha

    old_occ = occurrences(base, old_iris)
    pre["old_iris_present"] = sum(1 for c in old_occ.values() if c)
    pre["old_iris_only_objects_of_countryOfOrigin"] = all(
        set(c) == {f"object:{COUNTRY}"} for c in old_occ.values())
    new_in_base = {k: dict(c) for k, c in occurrences(base, new_iris).items() if c}
    pre["new_iris_absent_from_input"] = not new_in_base
    pre["new_iris_in_input"] = new_in_base
    report["pre_checks"] = pre
    if not all(v for k, v in pre.items() if k != "new_iris_in_input"):
        report["ok"] = False
        return report

    m = lambda x: mapping.get(x, x)  # noqa: E731
    renamed = {(m(s), m(p), m(o)) for s, p, o in base}
    tmp_out = out.with_name(out.name + ".tmp.gz")
    print("writing the renamed graph ...", flush=True)
    write_turtle_gz(renamed, tmp_out, PREFIXES, header=BUILD_HEADER + AUDIO_HEADER + COUNTRY_HEADER + "\n")
    del renamed

    print("re-reading the written graph ...", flush=True)
    reread = set(load_kg(tmp_out))
    counts_old, counts_new = graph_counts(base), graph_counts(reread)
    c: dict = {"counts_before": counts_old, "counts_after": counts_new, "expected": EXPECTED}
    c["counts_unchanged_and_as_expected"] = counts_old == counts_new == EXPECTED

    print("comparing the triple sets (inverse mapping, canonical blank nodes) ...", flush=True)
    inv = lambda x: inverse.get(x, x)  # noqa: E731
    canon_old = canonical_triples(base)
    canon_back = canonical_triples((inv(s), inv(p), inv(o)) for s, p, o in reread)
    c["inverse_mapped_equals_input"] = canon_back == canon_old
    c["inverse_mapped_only_in_input"] = sum((canon_old - canon_back).values())
    c["inverse_mapped_only_in_output"] = sum((canon_back - canon_old).values())
    c["blank_node_comparison"] = ("multiset of N3 triples with each blank node replaced by the hash of its content "
                                  "(outgoing predicates and objects, recursively), as in "
                                  "scripts/v12/compare_kg_triples.py")
    del canon_old, canon_back

    old_body = turtle_body(kg)
    pattern = re.compile("|".join(re.escape(f"<{o}>") for o in sorted(old_iris)))
    expected_body = pattern.sub(lambda mo: f"<{mapping[URIRef(mo.group(0)[1:-1])]}>", old_body)
    c["turtle_body_equals_input_with_27_iris_replaced"] = turtle_body(tmp_out) == expected_body
    c["turtle_replacements"] = len(pattern.findall(old_body))
    del old_body, expected_body

    search_iris = sorted({str(x) for t in reread for x in t
                          if isinstance(x, URIRef) and str(x).startswith(("https://www.imdb.com/search/",
                                                                          "http://www.imdb.com/search/"))})
    c["imdb_search_iris_remaining"] = len(search_iris)
    countries = {o for s, p, o in reread if p == COUNTRY}
    c["countryOfOrigin_distinct_objects"] = len(countries)
    c["countryOfOrigin_objects_all_wikidata_items"] = all(
        isinstance(o, URIRef) and WIKIDATA_ITEM_RE.match(str(o)) for o in countries)
    c["countryOfOrigin_objects_equal_mapping"] = countries == new_iris
    new_occ = occurrences(reread, new_iris)
    c["new_iris_only_objects_of_countryOfOrigin"] = all(set(v) == {f"object:{COUNTRY}"} for v in new_occ.values())
    c["new_iri_occurrences"] = {k: sum(v.values()) for k, v in sorted(new_occ.items())}
    c["new_iri_occurrences_equal_old"] = all(
        sum(new_occ[str(mapping[o])].values()) == sum(old_occ[str(o)].values()) for o in old_iris)

    side = {}
    for name, path in sideline.items():
        g = set(load_kg(path))
        side[name] = {"path": str(path.relative_to(REPO)), "sha256": sha256(path), "triples": len(g),
                      "old_iris": sum(sum(v.values()) for v in occurrences(g, old_iris).values()),
                      "imdb_search_iris": sum(1 for t in g for x in t if "imdb.com/search/" in str(x)),
                      "new_iris": sum(sum(v.values()) for v in occurrences(g, new_iris).values())}
    c["other_graph_files"] = side
    c["other_graph_files_free_of_country_iris"] = all(
        v["old_iris"] == 0 and v["imdb_search_iris"] == 0 and v["new_iris"] == 0 for v in side.values())

    c["ok"] = all(c[k] for k in (
        "counts_unchanged_and_as_expected", "inverse_mapped_equals_input",
        "turtle_body_equals_input_with_27_iris_replaced", "countryOfOrigin_objects_all_wikidata_items",
        "countryOfOrigin_objects_equal_mapping", "new_iris_only_objects_of_countryOfOrigin",
        "new_iri_occurrences_equal_old", "other_graph_files_free_of_country_iris")) and (
        c["imdb_search_iris_remaining"] == 0 and c["countryOfOrigin_distinct_objects"] == 27
        and c["turtle_replacements"] == 376)
    report["checks"] = c
    report["ok"] = c["ok"]
    tmp_out.with_suffix("").unlink(missing_ok=True)  # the plain Turtle write_turtle_gz leaves next to the .gz
    if c["ok"]:
        tmp_out.replace(out)
        report["kg_out"] = {"path": str(out.relative_to(REPO)), "sha256": sha256(out), "bytes": out.stat().st_size,
                            "triples": len(reread)}
    report["git_commit"] = git_commit()
    report["runtime_seconds"] = round(time.time() - t0, 1)
    return report


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", type=Path, default=REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz")
    ap.add_argument("--mapping", type=Path, default=REPO / "results/country_rename/mapping.csv")
    ap.add_argument("--out", type=Path, default=None, help="default: overwrite --kg")
    ap.add_argument("--checks", type=Path, default=REPO / "results/country_rename/checks.json")
    args = ap.parse_args(argv)
    sideline = {"sameas_mappings": REPO / "data/kg/v1.2/sameas_mappings_v1.2.ttl",
                "person_audio": REPO / "data/kg/v1.2/person_audio_v1.2.ttl.gz"}

    report = rename(args.kg.resolve(), args.mapping.resolve(), (args.out or args.kg).resolve(), sideline)
    update_checks(args.checks, "graph", report)
    print(json.dumps({k: v for k, v in report.items()}, indent=2, default=str)[:6000])
    print("RENAME:", "PASS" if report["ok"] else "FAIL (the input graph was not changed)")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
