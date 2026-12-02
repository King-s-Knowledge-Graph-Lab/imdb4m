#!/usr/bin/env python3
"""Checks of the soundtrack YouTube links in the final release graph (merge handover, Section 8c, item 3).

    python -m scripts.v12.check_soundtrack_links --prev <copy of the previous final graph, c116d435…>

Compares the final graph with the previous final graph (every triple other than the added ``schema:url`` triples
unchanged, blank nodes compared by content), checks predicates, classes and new URI nodes, the consistency with the
soundtrack rows of the audio embedding table, and the judged links of the 20 gold movies. The matching report of
Step 2 (``cleanup_report.json``, key ``soundtrack_links``) is copied into the output.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl
from rdflib import RDF, BNode, URIRef

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.utils.kg_io import load_kg  # noqa: E402
from scripts.v12.build_kg_v12 import git_commit, sha256  # noqa: E402
from scripts.v12.soundtrack_links import AUDIO, MUSIC_RECORDING, URL, YOUTUBE_WATCH  # noqa: E402

PREV_SHA256 = "c116d435a28ee65fe62da3a2a8fa7163eff24c907bd14eab35499c72fdef6876"


def canonical_counter(triples) -> Counter:
    """Triples with blank nodes replaced by a hash of their content (the KG has no blank-node cycles)."""
    out_edges = defaultdict(list)
    for s, p, o in triples:
        if isinstance(s, BNode):
            out_edges[s].append((p, o))
    labels: dict = {}

    def label(b):
        if b not in labels:
            parts = sorted(f"{p.n3()} {label(o) if isinstance(o, BNode) else o.n3()}" for p, o in out_edges.get(b, ()))
            labels[b] = "_:h" + hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()[:20]
        return labels[b]

    sys.setrecursionlimit(10000)
    return Counter(
        f"{label(s) if isinstance(s, BNode) else s.n3()} {p.n3()} {label(o) if isinstance(o, BNode) else o.n3()}"
        for s, p, o in triples)


def uri_nodes(triples) -> set:
    return {str(x) for s, p, o in triples for x in (s, o) if isinstance(x, URIRef)}


def classify(tt: str, url: str, matching: dict) -> str:
    for key, label in (("left_out_urls_by_movie", "left-out URL (rule 4)"),
                       ("unassigned_by_movie", "unassigned entry (rule 2)"),
                       ("unmatched_by_movie", "unmatched entry (rule 6)")):
        if any(e["url"] == url for e in matching[key].get(tt, ())):
            return label
    return "unexplained"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", type=Path, default=REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz")
    ap.add_argument("--prev", type=Path, required=True)
    ap.add_argument("--cleanup-report", type=Path, default=REPO / "results/v12_merge/cleanup_report.json")
    ap.add_argument("--audio-rows", type=Path, default=REPO / "data/kg/v1.2/soundtrack_audio_rows.tsv")
    ap.add_argument("--gold", type=Path, default=REPO / "reports/validation/soundtrack_links.xlsx")
    ap.add_argument("--out", type=Path, default=REPO / "results/v12_merge/soundtrack_links_report.json")
    args = ap.parse_args(argv)

    matching = json.loads(args.cleanup_report.read_text(encoding="utf-8"))["soundtrack_links"]
    prev_sha = sha256(args.prev)
    new = set(load_kg(args.kg))
    prev = set(load_kg(args.prev))

    recordings = {s for s, p, o in new if p == RDF.type and o == MUSIC_RECORDING}
    movie_of = {o: s for s, p, o in new if p == AUDIO and o in recordings}
    url_triples = {(s, p, o) for s, p, o in new if p == URL and s in recordings}
    per_rec = Counter(s for s, _, _ in url_triples)
    links = defaultdict(set)
    for s, _, o in url_triples:
        links[str(movie_of[s]).rstrip("/").rsplit("/", 1)[1]].add(str(o))
    yt_urls = {str(o) for _, _, o in url_triples}

    rest = new - url_triples
    same_rest = canonical_counter(rest) == canonical_counter(prev)
    preds = lambda ts: {str(p) for _, p, _ in ts}  # noqa: E731
    classes = lambda ts: {str(o) for _, p, o in ts if p == RDF.type}  # noqa: E731
    new_uris, prev_uris = uri_nodes(new), uri_nodes(prev)

    checks = {
        "previous_graph": {"path": str(args.prev), "sha256": prev_sha, "is_c116d435": prev_sha == PREV_SHA256,
                           "triples": len(prev)},
        "final_graph": {"path": str(args.kg.relative_to(REPO)), "sha256": sha256(args.kg), "triples": len(new)},
        "triples_added": len(new) - len(prev),
        "schema_url_triples_on_recordings": len(url_triples),
        "recordings_with_a_url": len(per_rec),
        "recordings_with_several_urls": sum(1 for n in per_rec.values() if n > 1),
        "triples_added_equals_recordings_with_a_url": len(new) - len(prev) == len(per_rec) == matching["triples_added"],
        "all_urls_canonical_youtube_watch": all(u.startswith(YOUTUBE_WATCH) and len(u) == len(YOUTUBE_WATCH) + 11
                                                for u in yt_urls),
        "every_other_triple_unchanged": same_rest,
        "predicates": len(preds(new)), "predicates_previous": len(preds(prev)),
        "classes": len(classes(new)), "classes_previous": len(classes(prev)),
        "predicate_and_class_sets_unchanged": preds(new) == preds(prev) and classes(new) == classes(prev),
        "new_uri_nodes": len(new_uris - prev_uris),
        "uri_nodes_removed": len(prev_uris - new_uris),
        "distinct_youtube_urls": len(yt_urls),
        "new_uri_nodes_equal_distinct_youtube_urls": new_uris - prev_uris == yt_urls and not prev_uris - new_uris,
        "youtube_urls_on_several_recordings": sum(1 for n in Counter(str(o) for _, _, o in url_triples).values() if n > 1),
    }

    # consistency with the audio embedding table
    with open(args.audio_rows, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    with_url = [r for r in rows if r["source_url"]]
    mism = [dict(r, cause=classify(r["entity_id"], r["source_url"], matching))
            for r in with_url if r["source_url"] not in links.get(r["entity_id"], ())]
    checks["embedding_table"] = {
        "source": str(args.audio_rows.relative_to(REPO)), "sha256": sha256(args.audio_rows),
        "soundtrack_rows": len(rows), "rows_without_source_url": len(rows) - len(with_url),
        "rows_with_source_url": len(with_url),
        "rows_whose_source_url_is_in_the_graph": len(with_url) - len(mism),
        "mismatches": len(mism),
        "mismatches_by_cause": dict(Counter(m["cause"] for m in mism)),
        "distinct_mismatched_urls": len({(m["entity_id"], m["source_url"]) for m in mism}),
        "mismatch_rows": sorted(mism, key=lambda m: (m["entity_id"], m["source_url"], m["filename"])),
    }

    # gold movies of the link validation
    ws = openpyxl.load_workbook(args.gold, read_only=True).worksheets[0]
    judged = [r for r in list(ws.iter_rows(values_only=True))[1:] if r and r[0]]
    gold_movies = sorted({r[0] for r in judged})
    judged_links = [(r[0], r[2], r[3], r[4]) for r in judged if r[3]]
    missing = [{"movie": tt, "track": tr, "url": u, "judged_correct": c,
                "cause": classify(tt, u, matching)}
               for tt, tr, u, c in judged_links if u not in links.get(tt, ())]
    judged_set = {(tt, u) for tt, _, u, _ in judged_links}
    extra = sorted((tt, u) for tt in gold_movies for u in links.get(tt, ()) if (tt, u) not in judged_set)
    checks["gold"] = {
        "source": str(args.gold.relative_to(REPO)), "movies": len(gold_movies), "judged_rows": len(judged),
        "judged_links": len(judged_links), "judged_rows_without_link": len(judged) - len(judged_links),
        "judged_links_in_graph": len(judged_links) - len(missing),
        "distinct_judged_links": len(judged_set),
        "distinct_judged_links_in_graph": len({(tt, u) for tt, u in judged_set if u in links.get(tt, ())}),
        "judged_links_not_in_graph": missing,
        "graph_links_of_gold_movies_not_judged": [{"movie": tt, "url": u} for tt, u in extra],
    }

    ok = (checks["previous_graph"]["is_c116d435"] and checks["triples_added_equals_recordings_with_a_url"]
          and checks["recordings_with_several_urls"] == 0 and checks["all_urls_canonical_youtube_watch"]
          and checks["every_other_triple_unchanged"] and checks["predicates"] == 60 and checks["classes"] == 19
          and checks["predicate_and_class_sets_unchanged"] and checks["new_uri_nodes_equal_distinct_youtube_urls"]
          and checks["embedding_table"]["mismatches_by_cause"].get("unexplained", 0) == 0)
    report = {"task": "v12-merge Section 8c (D25): soundtrack YouTube links", "git_commit": git_commit(),
              "command": "python -m scripts.v12.check_soundtrack_links " + " ".join(argv if argv is not None else sys.argv[1:]),
              "all_checks_pass": ok, "checks": checks, "matching": matching}
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {k: v for k, v in checks.items() if not isinstance(v, (dict, list))}
    summary["embedding_table"] = {k: v for k, v in checks["embedding_table"].items() if k != "mismatch_rows"}
    summary["gold"] = checks["gold"]
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print("CHECKS:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
