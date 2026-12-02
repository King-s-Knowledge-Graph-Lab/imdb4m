#!/usr/bin/env python3
"""Merge the W2 person-audio nodes into the v1.2 release graph (merge handover, Section 8b, item 4).

    python -m scripts.v12.merge_person_audio

Reads ``data/kg/v1.2/imdb_kg_v1.2.ttl.gz`` and ``data/kg/v1.2/person_audio_v1.2.ttl.gz`` (written by
``scripts/w2/audio_triples.py``), and rewrites ``imdb_kg_v1.2.ttl.gz`` with the deterministic writer of
``build_kg_v12.py``. Each audio node is referenced once, so it is written inline
(``schema:audio [ a schema:AudioObject ; schema:isBasedOn <video> ]``); blank nodes from the two files are
distinct rdflib nodes, so no label can clash. Before writing, the input graph is rewritten alone and must reproduce
the input file byte for byte (so the merge changes nothing but the added triples). The written file is re-read
and checked: triples = input + audio, the non-audio triples are the input's, and every audio node has exactly the
three triples of the W2 pattern. Report: ``results/v12_merge/merge_person_audio_report.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set

from rdflib import RDF, XSD, BNode, URIRef

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.utils.kg_io import load_kg  # noqa: E402
from scripts.v12.build_kg_v12 import SCHEMA, git_commit  # noqa: E402
from scripts.v12.turtle_writer import write_turtle_gz  # noqa: E402

AUDIO = URIRef(SCHEMA + "audio")
AUDIO_OBJECT = URIRef(SCHEMA + "AudioObject")
IS_BASED_ON = URIRef(SCHEMA + "isBasedOn")
BUILD_HEADER = (
    "# IMDB4M v1.2 knowledge graph. Built from KG/imdb_kg_cleaned.ttl (v1.1) by\n"
    "# scripts/v12/build_kg_v12.py (see docs/handovers/HANDOVER_v1.2_merge_and_rotate.md, Step 2).\n"
)
AUDIO_HEADER = (
    "# Person-video audio nodes (W2, docs/handovers/HANDOVER_W2_person_audio.md, Step 6) merged by\n"
    "# scripts/v12/merge_person_audio.py (merge handover, Section 8b, item 4).\n"
)
PREFIXES = {"schema": SCHEMA, "xsd": str(XSD)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def audio_nodes(triples) -> Dict[BNode, Set[tuple]]:
    """Blank nodes typed schema:AudioObject, with every triple they occur in."""
    nodes = {s for s, p, o in triples if isinstance(s, BNode) and p == RDF.type and o == AUDIO_OBJECT}
    out: Dict[BNode, Set[tuple]] = defaultdict(set)
    for t in triples:
        for x in (t[0], t[2]):
            if x in nodes:
                out[x].add(t)
    return out


def pattern_problems(nodes: Dict[BNode, Set[tuple]]) -> List[str]:
    bad = []
    for b, ts in nodes.items():
        based = [o for s, p, o in ts if s == b and p == IS_BASED_ON]
        video = based[0] if len(based) == 1 else None
        want = {(video, AUDIO, b), (b, RDF.type, AUDIO_OBJECT), (b, IS_BASED_ON, video)}
        if video is None or ts != want:
            bad.append(str(video or b))
    return sorted(bad)


def merge(kg: Path, audio: Path, out: Path, report_path: Path) -> dict:
    t0 = time.time()
    kg_sha = sha256(kg)
    base = set(load_kg(kg))
    add = set(load_kg(audio))
    report: dict = {"kg_in": {"path": str(kg), "sha256": kg_sha, "triples": len(base)},
                    "person_audio": {"path": str(audio), "sha256": sha256(audio), "triples": len(add)}}

    with tempfile.TemporaryDirectory() as tmp:
        again = Path(tmp) / "rewrite.ttl.gz"
        write_turtle_gz(base, again, PREFIXES, header=BUILD_HEADER + "\n")
        report["input_rewrite_byte_identical"] = sha256(again) == kg_sha

    add_nodes = audio_nodes(add)
    report["audio_nodes_in_file"] = len(add_nodes)
    report["audio_file_pattern_problems"] = pattern_problems(add_nodes)
    report["audio_object_nodes_already_in_kg"] = len(audio_nodes(base))
    report["audio_triples_overlapping_kg"] = len(base & add)
    ok = (report["input_rewrite_byte_identical"] and not report["audio_file_pattern_problems"]
          and report["audio_object_nodes_already_in_kg"] == 0 and report["audio_triples_overlapping_kg"] == 0
          and len(add) == 3 * len(add_nodes))
    if not ok:
        report["ok"] = False
        return report

    merged = base | add
    tmp_out = out.with_name(out.name + ".tmp.gz")
    write_turtle_gz(merged, tmp_out, PREFIXES, header=BUILD_HEADER + AUDIO_HEADER + "\n")

    reread = set(load_kg(tmp_out))
    nodes = audio_nodes(reread)
    audio_triples = set().union(*nodes.values()) if nodes else set()
    rest = reread - audio_triples
    no_bnode = lambda ts: {t for t in ts if not any(isinstance(x, BNode) for x in t)}  # noqa: E731
    videos = sorted(str(o) for b, ts in nodes.items() for s, p, o in ts if s == b and p == IS_BASED_ON)
    want_videos = sorted(str(o) for b, ts in add_nodes.items() for s, p, o in ts if s == b and p == IS_BASED_ON)
    checks = {
        "triples_written": len(reread),
        "expected_triples": len(base) + len(add),
        "audio_nodes_written": len(nodes),
        "audio_triples_written": len(audio_triples),
        "audio_videos_identical_to_file": videos == want_videos,
        "audio_pattern_problems": pattern_problems(nodes),
        "non_audio_triples": len(rest),
        "non_audio_triples_without_bnodes_identical": no_bnode(rest) == no_bnode(base),
        "non_audio_bnode_triples": len(rest) - len(no_bnode(rest)),
        "input_bnode_triples": len(base) - len(no_bnode(base)),
    }
    checks["ok"] = (checks["triples_written"] == checks["expected_triples"]
                    and checks["audio_nodes_written"] == len(add_nodes)
                    and checks["audio_triples_written"] == len(add)
                    and checks["audio_videos_identical_to_file"] and not checks["audio_pattern_problems"]
                    and checks["non_audio_triples"] == len(base)
                    and checks["non_audio_triples_without_bnodes_identical"]
                    and checks["non_audio_bnode_triples"] == checks["input_bnode_triples"])
    report["checks"] = checks
    report["ok"] = checks["ok"]
    tmp_out.with_suffix("").unlink(missing_ok=True)  # the plain Turtle write_turtle_gz leaves next to the .gz
    if checks["ok"]:
        tmp_out.replace(out)
        report["kg_out"] = {"path": str(out), "sha256": sha256(out), "bytes": out.stat().st_size,
                            "triples": len(reread)}
    report["git_commit"] = git_commit()
    report["runtime_seconds"] = round(time.time() - t0, 1)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", type=Path, default=Path("data/kg/v1.2/imdb_kg_v1.2.ttl.gz"))
    ap.add_argument("--audio", type=Path, default=Path("data/kg/v1.2/person_audio_v1.2.ttl.gz"))
    ap.add_argument("--out", type=Path, default=None, help="default: overwrite --kg")
    ap.add_argument("--report", type=Path, default=Path("results/v12_merge/merge_person_audio_report.json"))
    args = ap.parse_args(argv)

    report = merge(args.kg, args.audio, args.out or args.kg, args.report)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "audio_file_pattern_problems"}, indent=2))
    print("MERGE:", "PASS" if report["ok"] else "FAIL (the input graph was not changed)")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
