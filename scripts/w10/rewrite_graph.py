#!/usr/bin/env python3
"""W10 Part D1: the new graph, with the paraphrases (Part B) and the pseudonyms (Part C) applied.

    python -m scripts.w10.rewrite_graph [--kg data/kg/v1.2/imdb_kg_v1.2.ttl.gz]

Needs the markers ``mapping`` and ``pseudonymise``. The mapping on literals (original -> new, plain literals, same
language tag and datatype) is applied to every literal object; no other node changes. Before writing, the input is
rewritten alone and must reproduce the input file byte for byte (so the writer and its settings are those of the
released file). The new graph is written next to the old one, re-read and checked, and replaces it only if every
check passes; the old one is kept at ``~/imdb4m_backup/imdb_kg_v1.2_pre_w10.ttl.gz``.

Checks (``results/w10/graph_checks.json``):
- the mapping is one to one on literal nodes: no two originals share a new literal, no new literal is a literal of the
  input, every original is a literal of the input and occurs only in in-scope triples;
- triples, nodes (URI, literal, blank), predicates and classes unchanged and as expected;
- the triple set of the new graph, mapped back through the inverse mapping, equals the input exactly (blank nodes in
  the canonical form of ``scripts/v12/rename_countries.canonical_triples``): every other triple is unchanged;
- the literal nodes: the input's minus the originals, plus the new ones, equal the output's;
- no original of the mapping, and no username, remains as a literal of the new graph;
- the side graphs (``person_audio_v1.2.ttl.gz``, ``sameas_mappings_v1.2.ttl``) hold no original (checked; they are
  not rewritten).

The new graph is written as gzip-compressed Turtle (the released serialisation, ``kg/imdb_kg_v1.2.ttl.gz``) and as the
plain Turtle next to it (git-ignored, read by several scripts). Marker: ``graph`` (with the new SHA-256).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, Optional

from rdflib import Literal

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.v12.merge_person_audio import AUDIO_HEADER, BUILD_HEADER, PREFIXES  # noqa: E402
from scripts.v12.rename_countries import COUNTRY_HEADER, EXPECTED, canonical_triples, graph_counts  # noqa: E402
from scripts.v12.turtle_writer import write_turtle_gz  # noqa: E402
from scripts.w10 import common as c  # noqa: E402

W10_HEADER = (
    "# Free texts paraphrased and review authors pseudonymised by scripts/w10/rewrite_graph.py\n"
    "# (docs/handovers/HANDOVER_W10_text_substitution.md; no triple added or removed).\n"
)
HEADER_IN = BUILD_HEADER + AUDIO_HEADER + COUNTRY_HEADER + "\n"
HEADER_OUT = BUILD_HEADER + AUDIO_HEADER + COUNTRY_HEADER + W10_HEADER + "\n"


def literal_mapping(root: Path) -> Dict[Literal, Literal]:
    """Original literal -> new literal: the paraphrases of the graph's texts and the pseudonyms."""
    from scripts.w10.mapping import load_mapping
    from scripts.w10.pseudonymise import load_pseudonyms

    m = load_mapping(root)
    out: Dict[Literal, Literal] = {}
    for e in m["entries"]:
        if e["in_graph"]:
            out[Literal(e["original"])] = Literal(e["new"])
    for old, new in load_pseudonyms(root).items():
        if old in out:
            raise SystemExit("a username is also a paraphrased text")
        out[old] = new
    return out


def pre_checks(base: set, mapping: Dict[Literal, Literal], outside_literals: set) -> Dict:
    """``outside_literals``: the objects of the out-of-scope triples. An original among them would be split: its
    in-scope triples would get the new literal, its other triples keep the old one."""
    lits = {o for _, _, o in base if isinstance(o, Literal)}
    news = list(mapping.values())
    out_of_scope = set(mapping) & outside_literals
    return {
        "mapping_entries": len(mapping),
        "new_literals_distinct": len(set(news)) == len(news),
        "originals_present_in_input": sum(1 for k in mapping if k in lits),
        "originals_all_present": all(k in lits for k in mapping),
        "new_literals_absent_from_input": not any(n in lits for n in news),
        "originals_only_in_scope": not out_of_scope,
        "originals_also_out_of_scope": len(out_of_scope),
        "originals_plain": all(not k.datatype and not k.language for k in mapping),
    }


def rewrite(kg: Path, root: Path, out: Path, mapping: Optional[Dict[Literal, Literal]] = None,
            expected: Optional[Dict] = EXPECTED, verify_input_rewrite: bool = True) -> Dict:
    t0 = time.time()
    mapping = mapping if mapping is not None else literal_mapping(root)
    inverse = {v: k for k, v in mapping.items()}
    kg_sha = c.sha256_file(kg)
    report: Dict = {"kg_in": {"path": c.rel(kg), "sha256": kg_sha, "expected": c.INPUT_SHA256}}
    print(f"loading {kg} ...", flush=True)
    g = c.load_graph(kg)
    _, outside = c.classify(g)
    outside_lits = {o for _, _, o in outside if isinstance(o, Literal)}
    base = set(g)
    del g, outside
    pre = pre_checks(base, mapping, outside_lits)
    if verify_input_rewrite:
        with tempfile.TemporaryDirectory() as tmp:
            again = Path(tmp) / "rewrite.ttl.gz"
            write_turtle_gz(base, again, PREFIXES, header=HEADER_IN)
            pre["input_rewrite_byte_identical"] = c.sha256_file(again) == kg_sha
    report["pre_checks"] = pre
    if not all(v for k, v in pre.items() if isinstance(v, bool)):
        report["ok"] = False
        return report

    m = lambda x: mapping.get(x, x) if isinstance(x, Literal) else x  # noqa: E731
    new = {(s, p, m(o)) for s, p, o in base}
    tmp_out = out.with_name(out.name + ".w10.tmp.gz")
    print("writing the new graph ...", flush=True)
    write_turtle_gz(new, tmp_out, PREFIXES, header=HEADER_OUT if verify_input_rewrite else "")
    plain_tmp = tmp_out.with_suffix("")          # the plain Turtle write_turtle_gz leaves next to the .gz
    del new

    print("re-reading and checking ...", flush=True)
    reread = set(c.load_graph(tmp_out))
    ck: Dict = {"counts_before": graph_counts(base), "counts_after": graph_counts(reread)}
    ck["counts_unchanged"] = ck["counts_before"] == ck["counts_after"]
    ck["counts_as_expected"] = expected is None or ck["counts_after"] == expected
    inv = lambda x: inverse.get(x, x) if isinstance(x, Literal) else x  # noqa: E731
    canon_in = canonical_triples(base)
    canon_back = canonical_triples((s, p, inv(o)) for s, p, o in reread)
    ck["inverse_mapped_equals_input"] = canon_back == canon_in
    ck["inverse_mapped_only_in_input"] = sum((canon_in - canon_back).values())
    ck["inverse_mapped_only_in_output"] = sum((canon_back - canon_in).values())
    del canon_in, canon_back
    lits_in = {o for _, _, o in base if isinstance(o, Literal)}
    lits_out = {o for _, _, o in reread if isinstance(o, Literal)}
    ck["literal_nodes_before"], ck["literal_nodes_after"] = len(lits_in), len(lits_out)
    ck["literal_nodes_bijection"] = (lits_in - set(mapping)) | set(mapping.values()) == lits_out
    ck["originals_remaining"] = sum(1 for k in mapping if k in lits_out)
    ck["changed_triples"] = sum(1 for _, _, o in base if isinstance(o, Literal) and o in mapping)
    side = {}
    for name, path in c.SIDELINE_GRAPHS.items():
        if path.exists():
            sg = set(c.load_graph(path))
            side[name] = {"sha256": c.sha256_file(path), "originals": sum(1 for _, _, o in sg if o in mapping)}
    ck["side_graphs"] = side
    ck["side_graphs_free_of_originals"] = all(v["originals"] == 0 for v in side.values())
    ck["ok"] = all(ck[k] for k in ("counts_unchanged", "counts_as_expected", "inverse_mapped_equals_input",
                                   "literal_nodes_bijection", "side_graphs_free_of_originals")) \
        and ck["originals_remaining"] == 0
    report["checks"] = ck
    report["ok"] = ck["ok"]
    if ck["ok"]:
        if out.exists() and out == kg and verify_input_rewrite:
            c.BACKUP.parent.mkdir(parents=True, exist_ok=True)
            if not c.BACKUP.exists():
                shutil.copy2(kg, c.BACKUP)
            report["backup"] = {"path": "~/" + str(c.BACKUP.relative_to(Path.home())), "sha256": c.sha256_file(c.BACKUP)}
        os.replace(tmp_out, out)
        plain_out = out.with_suffix("") if str(out).endswith(".gz") else None
        if plain_out is not None:
            os.replace(plain_tmp, plain_out)
        report["kg_out"] = {"path": c.rel(out), "sha256": c.sha256_file(out), "bytes": out.stat().st_size,
                            "plain": c.rel(plain_out) if plain_out else None,
                            "plain_sha256": c.sha256_file(plain_out) if plain_out else None}
    else:
        tmp_out.unlink(missing_ok=True)
        plain_tmp.unlink(missing_ok=True)
    report["runtime_seconds"] = round(time.time() - t0, 1)
    return report


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", type=Path, default=c.KG)
    ap.add_argument("--out", type=Path, default=None, help="default: replace --kg")
    ap.add_argument("--out-dir", type=Path, default=c.RESULTS)
    args = ap.parse_args(argv)
    root = c.private_dir()
    done = c.read_marker("graph", root)
    if done and c.sha256_file(args.kg) == done["kg_sha256_new"]:
        print(f"the graph is already the new one ({done['kg_sha256_new'][:12]}); nothing to do")
        return 0
    if c.sha256_file(args.kg) != c.INPUT_SHA256:
        raise SystemExit(f"{args.kg} is not the released graph {c.INPUT_SHA256[:12]}")
    report = rewrite(args.kg.resolve(), root, (args.out or args.kg).resolve())
    report["git_commit"] = c.git_commit()
    c.atomic_write_json(args.out_dir / "graph_checks.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "checks"}, indent=1, default=str))
    print(json.dumps(report.get("checks", {}), indent=1, default=str)[:4000])
    if report["ok"]:
        c.write_marker("graph", {"kg_sha256_old": report["kg_in"]["sha256"],
                                 "kg_sha256_new": report["kg_out"]["sha256"],
                                 "plain_sha256_new": report["kg_out"]["plain_sha256"]}, root)
    print("GRAPH:", "PASS" if report["ok"] else "FAIL (the graph was not changed)")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
