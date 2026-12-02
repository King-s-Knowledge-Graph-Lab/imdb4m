#!/usr/bin/env python3
"""W2 Step 6: one blank-node ``schema:AudioObject`` per person video with an audio track (HANDOVER_W2, Section 8).

    python -m scripts.w2.audio_triples --rows results/w2_person_audio/extraction_rows.csv \
        --kg data/kg/v1.2/imdb_kg_v1.2.ttl.gz --out data/kg/v1.2/person_audio_v1.2.ttl.gz

For each distinct video IRI whose extraction flag is ``ok`` or ``silent``::

    <https://www.imdb.com/video/viX/> schema:audio _:audio_viX .
    _:audio_viX a schema:AudioObject ; schema:isBasedOn <https://www.imdb.com/video/viX/> .

Nothing else (no person link, name, duration or file). Sorted by video ID; gzip without a timestamp, so the
file is byte-for-byte reproducible. The file is **not** merged into the KG here (merge handover, Section 8b).
"""
from __future__ import annotations

import argparse
import gzip
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

from scripts.w2 import common as c

SCHEMA = "http://schema.org/"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
HEADER = ("# IMDB4M v1.2: audio track of the person videos (W2, docs/handovers/HANDOVER_W2_person_audio.md, Step 6).\n"
          "# One schema:AudioObject per video with an audio stream; no speaker attribution.\n"
          "@prefix schema: <http://schema.org/> .\n\n")


def audio_videos(rows) -> List[str]:
    """Distinct vi IDs with an audio stream (flag ok or silent), sorted numerically."""
    flags: Dict[str, set] = {}
    for r in rows:
        flags.setdefault(r["video_iri"], set()).add(r["flag"])
    vis = []
    for iri, f in flags.items():
        vi = c.vi_from_iri(iri)
        if iri != c.video_iri(vi):
            raise ValueError(f"non-canonical video IRI {iri}")
        if f & set(c.WITH_AUDIO):
            vis.append(vi)
    return sorted(vis, key=lambda v: int(v[2:]))


def turtle(vis: List[str]) -> str:
    parts = [HEADER]
    for vi in vis:
        iri = c.video_iri(vi)
        parts.append(f"<{iri}> schema:audio _:audio_{vi} .\n"
                     f"_:audio_{vi} a schema:AudioObject ;\n    schema:isBasedOn <{iri}> .\n\n")
    return "".join(parts)


def write_gz(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        gz.write(text.encode("utf-8"))


def checks(out: Path, vis: List[str], kg_path: Path) -> Dict:
    from rdflib import BNode, Graph, URIRef

    from scripts.utils.kg_io import load_kg

    audio = load_kg(out)
    n = len(vis)
    preds = sorted({str(p) for p in audio.predicates()})
    nodes = {s for s in audio.subjects(URIRef(RDF_TYPE), URIRef(SCHEMA + "AudioObject"))}
    report = {"audio_nodes": n, "audio_nodes_parsed": len(nodes), "triples": len(audio), "expected_triples": 3 * n,
              "predicates": preds}
    report["only_expected_predicates"] = preds == sorted([SCHEMA + "audio", RDF_TYPE, SCHEMA + "isBasedOn"])
    report["all_audio_nodes_are_blank"] = all(isinstance(s, BNode) for s in nodes)

    with gzip.open(kg_path, "rt", encoding="utf-8") if kg_path.suffix == ".gz" else open(kg_path, encoding="utf-8") as fh:
        kg_text = fh.read()
    report["kg_label_clashes"] = sorted(set(re.findall(r"_:(audio_vi\d+)", kg_text)))[:20]
    del kg_text

    kg = load_kg(kg_path)
    kg_triples = len(kg)
    persons = set(kg.subjects(URIRef(RDF_TYPE), URIRef(SCHEMA + "Person")))
    videos = set(kg.subjects(URIRef(RDF_TYPE), URIRef(SCHEMA + "VideoObject")))
    linked = {o for s, o in kg.subject_objects(URIRef(SCHEMA + "video")) if s in persons}
    not_video = [vi for vi in vis if URIRef(c.video_iri(vi)) not in videos]
    not_linked = [vi for vi in vis if URIRef(c.video_iri(vi)) not in linked]
    report["videos_not_VideoObject_in_kg"] = not_video[:50]
    report["videos_not_linked_from_a_person"] = not_linked[:50]
    report["audio_triples_already_in_kg"] = sum(1 for vi in vis if (URIRef(c.video_iri(vi)), URIRef(SCHEMA + "audio"), None) in kg)
    load_kg(out, kg)
    report["kg_triples"] = kg_triples
    report["kg_plus_audio_triples"] = len(kg)
    report["added_triples"] = len(kg) - kg_triples
    report["ok"] = (len(nodes) == n and len(audio) == 3 * n and report["only_expected_predicates"]
                    and report["all_audio_nodes_are_blank"] and not report["kg_label_clashes"]
                    and not not_video and not not_linked and report["added_triples"] == 3 * n)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, default=c.RESULTS / "extraction_rows.csv")
    ap.add_argument("--kg", type=Path, default=c.REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz")
    ap.add_argument("--out", type=Path, default=c.REPO / "data/kg/v1.2/person_audio_v1.2.ttl.gz")
    ap.add_argument("--report-dir", type=Path, default=c.RESULTS)
    args = ap.parse_args(argv)
    t0 = time.time()

    rows = c.read_rows(args.rows)
    vis = audio_videos(rows)
    write_gz(turtle(vis), args.out)
    report = checks(args.out, vis, args.kg)
    report["distinct_videos_in_rows"] = len({r["video_iri"] for r in rows})
    report["distinct_videos_without_audio"] = report["distinct_videos_in_rows"] - len(vis)
    report["output"] = {"path": c.rel(args.out), "sha256": c.sha256(args.out), "bytes": args.out.stat().st_size}
    c.json_dump(args.report_dir / "audio_triples_report.json", report)
    c.write_manifest(args.report_dir / "run_manifest_audio_triples.json", "w2 step 6: audio triples",
                     ["python -m scripts.w2.audio_triples", *(argv if argv is not None else sys.argv[1:])],
                     [args.rows, args.kg], [args.out, args.report_dir / "audio_triples_report.json"], t0)
    print(f"audio nodes {len(vis)}, triples {report['triples']}, added to KG {report['added_triples']}; "
          f"checks {'PASS' if report['ok'] else 'FAIL'}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
