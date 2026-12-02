#!/usr/bin/env python3
"""Build the IMDB4M v1.2 KG from the v1.1 release by post-processing (handover Step 2).

Rules, in order: (1) canonical IMDb entity IRIs, (2) literal clean-up, (3) literal
``schema:thumbnailUrl`` values to IRIs, (4) conflicts between the two copies of a merged
entity, (5) the plot-summary link, set semantics, then (6) the soundtrack YouTube links
(``schema:url`` on the ``schema:MusicRecording``s; Section 8c, D25; ``scripts/v12/soundtrack_links.py``).
Rules 1-3 and set semantics are applied to the Wikidata ``owl:sameAs`` file as well (rule 7).

Usage (from the repo root):
    python -m scripts.v12.build_kg_v12
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import platform
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import rdflib
from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import RDF, XSD
from rdflib.plugins.serializers.nt import _nt_row

from scripts.utils.imdb_iri import SLASHLESS_ENTITY_IRI_RE, plot_summary_page_iri
from scripts.v12 import soundtrack_links
from scripts.v12.turtle_writer import write_turtle_gz

REPO = Path(__file__).resolve().parents[2]
SCHEMA = "http://schema.org/"


def S(local: str) -> URIRef:
    return URIRef(SCHEMA + local)


ENTITY_ANY_FORM_RE = re.compile(
    r"^https?://(?:www\.)?imdb\.com/(title|name|video|company)/((?:tt|nm|vi|co)\d+)/?(?:[?#].*)?$"
)
NS_OF_PREFIX = {"tt": "title", "nm": "name", "vi": "video", "co": "company"}

EXPECTED = {
    "triples_in": 1_800_490,
    "triples_out_before_soundtrack_links": 1_787_447,
    "plot_summary_links_remodelled": 376,
    "iris_rewritten": 7_416,
    "iris_rewritten_by_namespace": {"title": 376, "name": 6_137, "video": 372, "company": 531},
    "literals_html_unescaped": 522,
    "literals_whitespace_stripped": 125,
    "thumbnailUrl_literals_to_iris": 3_609,
    "datePublished_values_dropped": 370,
    "datePublished_gYear_dropped": 297,
    "datePublished_date_dropped": 73,
    "datePublished_year_mismatches": 73,
    "movie_titles_to_alternateName": 61,
    "uploadDate_less_precise_dropped": 36,
    "merged_movies_with_several_names": 4,
    "movies_with_more_than_one_name": 133,
    "distinct_movies": 50_381,
    "distinct_persons": 11_105,
    "person_biographies": 5_484,
    "sameas_triples_in": 4_660,
    "sameas_triples_out": 4_660,
}

# Seed movies without schema:PerformanceRole in either v1.1 copy; accepted as a documented
# v1.1 coverage gap (project decision, 20 Oct 2026). No role nodes are generated.
_AFTER_CUTOFF = "released after the actor parser's --max-actor-year 2019 cut-off"
ACCEPTED_NO_PERFORMANCE_ROLE = {
    "tt0310793": "cast credited as themselves, not recorded as acting roles",
    "tt10189514": _AFTER_CUTOFF,
    "tt10272386": _AFTER_CUTOFF,
    "tt2948372": _AFTER_CUTOFF,
    "tt8110330": _AFTER_CUTOFF,
    "tt8503618": _AFTER_CUTOFF,
}

DECISIONS = {
    "11": {
        "question": "Keep the seed movies' direct schema:actor edges alongside the schema:PerformanceRole edges?",
        "decision": "Keep the direct schema:actor -> Person edges (title page) alongside the "
                    "schema:actor -> schema:PerformanceRole edges (filmography); CQ query Q3 relies on them, "
                    "and for the 6 seed movies without PerformanceRoles they are the only cast information.",
        "status": "decided",
        "by": "project",
        "date": "2026-10-20",
    },
    "seed_movies_without_performance_roles": {
        "decision": "Accept the 6 seed movies without schema:PerformanceRole as a documented v1.1 coverage gap; "
                    "do not generate role nodes and do not re-run the actor parser.",
        "status": "decided",
        "by": "project",
        "date": "2026-10-20",
    },
}

DEFAULTS_RECORDED = [
    "Movies with several localised schema:name values coming from different filmography pages keep all of them.",
    "schema:jobTitle is multi-valued by design and is not resolved.",
    "The v1.2 KG is added next to KG/imdb_kg_cleaned.ttl; it does not replace it (decision belongs to W7).",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_graph(path: Path) -> Graph:
    rdflib.NORMALIZE_LITERALS = False  # keep every lexical form as released
    g = Graph()
    g.parse(str(path), format="turtle")
    return g


def is_plain_string(lit: Literal) -> bool:
    return lit.language is None and lit.datatype in (None, XSD.string)


# --------------------------------------------------------------------------- rules 1-3

def apply_rules_1_to_3(triples, stats: dict, iri_map: Dict[str, str]):
    """Return a list of [s, p, o, subject_was_slashless] after rules 1-3."""
    by_pred_unescaped: Counter = Counter()

    def canon(t):
        if isinstance(t, URIRef):
            s = str(t)
            if SLASHLESS_ENTITY_IRI_RE.match(s):
                iri_map[s] = s + "/"
                return URIRef(s + "/")
        return t

    out = []
    for s, p, o in triples:
        s2, o2 = canon(s), canon(o)
        if isinstance(o2, Literal):
            text = str(o2)
            new = html.unescape(text)
            if new != text:
                stats["literals_html_unescaped"] += 1
                by_pred_unescaped[str(p).replace(SCHEMA, "schema:")] += 1
            if is_plain_string(o2):
                stripped = new.strip()
                if stripped != new:
                    stats["literals_whitespace_stripped"] += 1
                new = stripped
            if new != text:
                o2 = Literal(new, lang=o2.language, datatype=o2.datatype)
            if p == S("thumbnailUrl") and str(o2).startswith("http"):
                o2 = URIRef(str(o2))
                stats["thumbnailUrl_literals_to_iris"] += 1
        out.append([s2, p, o2, s2 is not s])
    stats["literals_html_unescaped_by_predicate"] = dict(sorted(by_pred_unescaped.items()))
    return out


# --------------------------------------------------------------------------- rule 4

def _parse_instant(lex: str) -> Tuple[Optional[datetime], int]:
    s = lex.strip().replace("Z", "+00:00")
    m = re.match(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?(.*)$", s)
    if not m:
        return None, 0
    frac = m.group(2) or ""
    try:
        dt = datetime.fromisoformat(m.group(1) + m.group(3))
    except ValueError:
        return None, 0
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
    micro = int((frac + "000000")[:6]) if frac else 0
    return dt.replace(microsecond=micro), len(frac.rstrip("0")) if frac else 0


def apply_rule_4(rows, merged: Set[URIRef], stats: dict, report: dict):
    """Resolve name / datePublished / uploadDate conflicts. Mutates and filters ``rows``."""
    TYPE, NAME, ALT = RDF.type, S("name"), S("alternateName")
    DATE, UPLOAD = S("datePublished"), S("uploadDate")

    movies: Set[URIRef] = set()
    videos: Set[URIRef] = set()
    for s, p, o, _ in rows:
        if p == TYPE and o == S("Movie"):
            movies.add(s)
        elif p == TYPE and o == S("VideoObject"):
            videos.add(s)

    names_from: Dict[URIRef, Dict[str, Set[Literal]]] = defaultdict(lambda: {"title": set(), "film": set()})
    dates: Dict[URIRef, List[int]] = defaultdict(list)
    uploads: Dict[URIRef, List[int]] = defaultdict(list)
    for i, (s, p, o, from_slashless) in enumerate(rows):
        if p == NAME and s in merged and s in movies:
            names_from[s]["title" if from_slashless else "film"].add(o)
        elif p == DATE and s in movies and isinstance(o, Literal):
            dates[s].append(i)
        elif p == UPLOAD and s in videos and isinstance(o, Literal):
            uploads[s].append(i)

    # schema:name on merged movies
    rename: Dict[Tuple[URIRef, Literal], bool] = {}
    unresolved = []
    moved = 0
    for movie, src in sorted(names_from.items(), key=lambda kv: str(kv[0])):
        all_names = src["title"] | src["film"]
        if len(all_names) <= 1:
            continue
        both = src["title"] & src["film"]
        if len(both) == 1:
            keep = both
        elif len(src["film"]) == 1:
            keep = src["film"]
        else:
            unresolved.append({"movie": str(movie), "names": sorted(str(n) for n in all_names)})
            continue
        for n in all_names - keep:
            rename[(movie, n)] = True
            moved += 1
    stats["movie_titles_to_alternateName"] = moved
    stats["merged_movies_with_several_names"] = len(unresolved)
    report["merged_movies_with_several_names"] = unresolved

    # schema:datePublished: same year -> keep xsd:date, drop xsd:gYear;
    # different years -> keep xsd:gYear, drop xsd:date (revised 29 Oct)
    drop: Set[int] = set()
    mismatches = []
    gyear_dropped = date_dropped = 0
    for movie, idxs in dates.items():
        full = [i for i in idxs if rows[i][2].datatype == XSD.date]
        years = [i for i in idxs if rows[i][2].datatype == XSD.gYear]
        if not full or not years:
            continue
        date_years = {str(rows[i][2])[:4] for i in full}
        gyear_years = {str(rows[i][2])[:4] for i in years}
        if date_years == gyear_years:
            drop.update(years)
            gyear_dropped += len(years)
        else:
            drop.update(full)
            date_dropped += len(full)
            mismatches.append((str(movie),
                               ";".join(sorted(str(rows[i][2]) for i in years)),
                               ";".join(sorted(str(rows[i][2]) for i in full))))
    stats["datePublished_values_dropped"] = gyear_dropped + date_dropped
    stats["datePublished_gYear_dropped"] = gyear_dropped
    stats["datePublished_date_dropped"] = date_dropped
    stats["datePublished_year_mismatches"] = len(mismatches)
    report["date_year_mismatch"] = sorted(mismatches)

    # schema:uploadDate: same instant at different precision -> keep the more precise
    upload_dropped = []
    for video, idxs in uploads.items():
        if len(idxs) < 2:
            continue
        parsed = [(i, *_parse_instant(str(rows[i][2]))) for i in idxs]
        for i, dt, prec in parsed:
            if dt is None:
                continue
            for j, dt2, prec2 in parsed:
                if j == i or dt2 is None or prec2 <= prec:
                    continue
                # value i is the more precise value j truncated to i's precision
                unit = 10 ** (6 - prec)
                if dt2.replace(microsecond=dt2.microsecond // unit * unit) == dt:
                    drop.add(i)
                    upload_dropped.append((str(video), str(rows[i][2]), str(rows[j][2])))
                    break
    stats["uploadDate_less_precise_dropped"] = len(upload_dropped)
    report["uploadDate_dropped"] = sorted(upload_dropped)

    out = []
    for i, (s, p, o, f) in enumerate(rows):
        if i in drop:
            continue
        if p == NAME and (s, o) in rename:
            p = ALT
        out.append([s, p, o, f])
    return out


# --------------------------------------------------------------------------- rule 5

def apply_rule_5(rows, stats: dict):
    out = []
    added_pages = []
    n = 0
    for s, p, o, f in rows:
        if p == S("description") and isinstance(o, URIRef) and "/plotsummary/" in str(o):
            page = URIRef(plot_summary_page_iri(str(s)))
            if f"/title/{str(page).split('/title/')[1].split('/')[0]}/" not in str(o):
                raise ValueError(f"plot-summary IRI {o} does not belong to {s}")
            out.append([s, S("subjectOf"), page, f])
            added_pages.append(page)
            n += 1
            continue
        out.append([s, p, o, f])
    for page in added_pages:
        out.append([page, RDF.type, S("WebPage"), False])
    stats["plot_summary_links_remodelled"] = n
    return out


# --------------------------------------------------------------------------- statistics / checks

def graph_counts(triples: Set[tuple]) -> dict:
    TYPE = RDF.type
    typed: Dict[object, Set[URIRef]] = defaultdict(set)
    names: Dict[object, int] = Counter()
    desc_lit: Set[object] = set()
    preds: Set[URIRef] = set()
    for s, p, o in triples:
        preds.add(p)
        if p == TYPE:
            typed[s].add(o)
        elif p == S("name"):
            names[s] += 1
        elif p == S("description") and isinstance(o, Literal):
            desc_lit.add(s)
    classes = {c for cs in typed.values() for c in cs}

    def ids(cls, prefix):
        out = set()
        for s, cs in typed.items():
            if cls in cs and isinstance(s, URIRef):
                m = ENTITY_ANY_FORM_RE.match(str(s))
                if m and m.group(2).startswith(prefix):
                    out.add(m.group(2))
        return out

    movies = [s for s, cs in typed.items() if S("Movie") in cs]
    persons = [s for s, cs in typed.items() if S("Person") in cs and isinstance(s, URIRef) and "/name/nm" in str(s)]
    return {
        "triples": len(triples),
        "predicates": len(preds),
        "classes": len(classes),
        "predicate_set": sorted(str(p) for p in preds),
        "class_set": sorted(str(c) for c in classes),
        "movie_nodes": len(movies),
        "distinct_movies": len(ids(S("Movie"), "tt")),
        "person_nodes": sum(1 for cs in typed.values() if S("Person") in cs),
        "distinct_persons": len(ids(S("Person"), "nm")),
        "distinct_videos": len(ids(S("VideoObject"), "vi")),
        "distinct_organisations": len(ids(S("Organization"), "co")),
        "movies_with_more_than_one_name": sum(1 for m in movies if names[m] > 1),
        "person_biographies": sum(1 for p in persons if p in desc_lit),
    }


def run_checks(triples: Set[tuple], seeds: List[str], synopses: Dict[str, str]) -> dict:
    checks = {}
    TYPE = RDF.type
    spo: Dict[object, Dict[URIRef, list]] = defaultdict(lambda: defaultdict(list))
    iris_by_id: Dict[str, Set[str]] = defaultdict(set)
    slashless = 0
    for s, p, o in triples:
        spo[s][p].append(o)
        for t in (s, o):
            if isinstance(t, URIRef):
                st = str(t)
                if SLASHLESS_ENTITY_IRI_RE.match(st):
                    slashless += 1
                m = ENTITY_ANY_FORM_RE.match(st)
                if m:
                    iris_by_id[m.group(2)].add(st)
    checks["slashless_entity_iris"] = slashless
    multi = {k: sorted(v) for k, v in iris_by_id.items() if len(v) > 1}
    checks["imdb_ids_with_more_than_one_iri"] = len(multi)
    checks["imdb_ids_with_more_than_one_iri_examples"] = dict(sorted(multi.items())[:10])

    seed_problems = []
    accepted = []
    with_direct_actor = with_roles = 0
    for tt in seeds:
        m = URIRef(f"https://www.imdb.com/title/{tt}/")
        po = spo.get(m, {})
        roles = [r for r in po.get(S("actor"), []) if S("PerformanceRole") in spo.get(r, {}).get(TYPE, [])]
        persons = [r for r in po.get(S("actor"), []) if isinstance(r, URIRef)]
        pages = po.get(S("subjectOf"), [])
        page = URIRef(plot_summary_page_iri(tt))
        problems = []
        if S("Movie") not in po.get(TYPE, []):
            problems.append("not typed schema:Movie")
        if not po.get(S("abstract")):
            problems.append("no abstract")
        if not po.get(S("aggregateRating")):
            problems.append("no aggregateRating")
        if not roles:
            problems.append("no PerformanceRole")
        if pages != [page] or S("WebPage") not in spo.get(page, {}).get(TYPE, []):
            problems.append(f"subjectOf {pages}")
        if (URIRef(str(m).rstrip("/")), TYPE, S("Movie")) in triples:
            problems.append("slash-less copy still present")
        if roles:
            with_roles += 1
        elif tt in ACCEPTED_NO_PERFORMANCE_ROLE:
            problems.remove("no PerformanceRole")
            dates = sorted(str(d) for d in po.get(S("datePublished"), []))
            accepted.append({
                "movie": tt,
                "title": "; ".join(sorted(str(n) for n in po.get(S("name"), []))),
                "release_date": dates[0] if dates else None,
                "direct_actor_edges": len(persons),
                "reason": ACCEPTED_NO_PERFORMANCE_ROLE[tt],
            })
        if problems:
            seed_problems.append({"movie": tt, "problems": problems})
        if persons:
            with_direct_actor += 1
    checks["seed_movies"] = len(seeds)
    checks["seed_movies_with_problems"] = seed_problems
    checks["seed_movies_with_direct_actor_person_edges"] = with_direct_actor
    checks["seed_movies_performance_roles"] = (
        f"{with_roles}/{len(seeds)} seed movies have PerformanceRoles; {len(accepted)} accepted exceptions"
    )
    checks["accepted_exceptions"] = accepted

    checks["description_with_iri_object"] = sum(
        1 for s, p, o in triples if p == S("description") and isinstance(o, URIRef)
    )
    movies = {s for s, po in spo.items() if S("Movie") in po.get(TYPE, [])}
    long_movie_literals = [
        (str(s), str(p), len(str(o)))
        for s in movies for p, objs in spo[s].items() for o in objs
        if isinstance(o, Literal) and len(str(o)) > 2000
    ]
    checks["movie_literals_over_2000_chars"] = len(long_movie_literals)
    syn_set = set(synopses.values())
    min_len = min(len(v) for v in synopses.values())
    heads = [v[:200] for v in synopses.values()]
    equal = contain = 0
    for s, p, o in triples:
        if isinstance(o, Literal):
            t = str(o)
            if t in syn_set:
                equal += 1
            elif len(t) >= min_len and any(h in t for h in heads):
                contain += 1
    checks["literals_equal_to_a_synopsis"] = equal
    checks["literals_containing_a_synopsis_start"] = contain
    gyear_only = []
    for tt in seeds:
        dts = {d.datatype for d in spo.get(URIRef(f"https://www.imdb.com/title/{tt}/"), {}).get(S("datePublished"), [])
               if isinstance(d, Literal)}
        if XSD.gYear in dts and XSD.date not in dts:
            gyear_only.append(tt)
    checks["seed_movies_with_gYear_and_no_date"] = len(gyear_only)
    checks["datePublished_tt1220719"] = sorted(
        f"{d}^^{d.datatype}" for d in spo.get(URIRef("https://www.imdb.com/title/tt1220719/"), {}).get(S("datePublished"), [])
    )
    checks["mainEntity_to_nm0634240"] = sum(
        1 for s, p, o in triples if p == S("mainEntity") and o == URIRef("https://www.imdb.com/name/nm0634240/")
    )
    return checks


# --------------------------------------------------------------------------- main

def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:
        return "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", type=Path, default=REPO / "KG/imdb_kg_cleaned.ttl")
    ap.add_argument("--kg-copy", type=Path, default=REPO / "data/kg/imdb_kg_cleaned.ttl")
    ap.add_argument("--sameas", type=Path, default=REPO / "data/kg/sameas_mappings.ttl")
    ap.add_argument("--synopses", type=Path, default=REPO / "data/text/synopses/synopsis.json")
    ap.add_argument("--failed", type=Path, default=REPO / "data/text/synopses/failed.json")
    ap.add_argument("--movies-dir", type=Path, default=REPO / "data/movies",
                    help="per-movie folders with movie_soundtrack/soundtrack_links.json (rule 6)")
    ap.add_argument("--soundtrack-audio-rows", type=Path, default=REPO / "data/kg/v1.2/soundtrack_audio_rows.tsv",
                    help="soundtrack rows of the audio embedding table (rule 6, case 4)")
    ap.add_argument("--out-dir", type=Path, default=REPO / "data/kg/v1.2")
    ap.add_argument("--report-dir", type=Path, default=REPO / "results/v12_merge")
    args = ap.parse_args(argv)

    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.report_dir.mkdir(parents=True, exist_ok=True)

    inputs = {p: sha256(p) for p in (args.kg, args.kg_copy, args.sameas, args.synopses, args.failed,
                                     args.soundtrack_audio_rows)}
    link_files = soundtrack_links.load_link_files(args.movies_dir)
    link_digest = hashlib.sha256()
    for path in sorted(args.movies_dir.glob("tt*/movie_soundtrack/soundtrack_links.json")):
        link_digest.update(f"{path.relative_to(args.movies_dir)}\t{sha256(path)}\n".encode())
    if inputs[args.kg] != inputs[args.kg_copy]:
        print(f"ERROR: {args.kg} and {args.kg_copy} differ", file=sys.stderr)
        return 2

    print(f"Parsing {args.kg} ...", flush=True)
    g = load_graph(args.kg)
    triples_in = list(g)
    del g
    stats: dict = Counter()
    report: dict = {}
    print(f"  {len(triples_in):,} triples ({time.time()-t0:.0f}s)", flush=True)
    stats["triples_in"] = len(triples_in)
    counts_v11 = graph_counts(set(triples_in))

    # seeds: the movies with a plot-summary link in v1.1
    seeds = sorted(
        {re.search(r"/title/(tt\d+)/", str(o)).group(1)
         for s, p, o in triples_in if p == S("description") and isinstance(o, URIRef) and "/plotsummary/" in str(o)}
    )

    # rules 1-3
    iri_map: Dict[str, str] = {}
    rows = apply_rules_1_to_3(triples_in, stats, iri_map)
    stats["iris_rewritten"] = len(iri_map)
    by_ns = Counter(SLASHLESS_ENTITY_IRI_RE.match(k).group(1) for k in iri_map)
    stats["iris_rewritten_by_namespace"] = {k: by_ns.get(k, 0) for k in ("title", "name", "video", "company")}
    all_iris_in = set()
    for s, p, o in triples_in:
        for t in (s, o):
            if isinstance(t, URIRef):
                all_iris_in.add(str(t))
    merged = {URIRef(v) for k, v in iri_map.items() if v in all_iris_in}
    by_ns_merged = Counter(SLASHLESS_ENTITY_IRI_RE.match(str(m).rstrip("/")).group(1) for m in merged)
    report["entities_present_under_both_forms"] = {k: by_ns_merged.get(k, 0) for k in ("title", "name", "video", "company")}

    # rule 4, rule 5
    rows = apply_rule_4(rows, merged, stats, report)
    rows = apply_rule_5(rows, stats)

    # set semantics
    final: Set[tuple] = {(s, p, o) for s, p, o, _ in rows}
    stats["triples_out_before_soundtrack_links"] = len(final)
    stats["duplicate_triples_removed"] = len(rows) - len(final)
    del rows

    # rule 6: soundtrack YouTube links
    added, links_report = soundtrack_links.match_links(
        final, link_files, soundtrack_links.load_embedded_urls(args.soundtrack_audio_rows))
    if final & set(added):
        raise ValueError("a soundtrack link triple is already in the graph")
    final |= set(added)
    stats["soundtrack_url_triples_added"] = len(added)
    stats["triples_out"] = len(final)
    print(f"  v1.2: {len(final):,} triples ({time.time()-t0:.0f}s)", flush=True)

    counts_v12 = graph_counts(final)
    for k in ("distinct_movies", "distinct_persons", "movies_with_more_than_one_name", "person_biographies"):
        stats[k] = counts_v12[k]

    # rule 7: sameAs file
    rdflib.NORMALIZE_LITERALS = False
    gs = Graph()
    gs.parse(str(args.sameas), format="turtle")
    s_stats: dict = Counter()
    s_map: Dict[str, str] = {}
    s_rows = apply_rules_1_to_3(list(gs), s_stats, s_map)
    sameas_final = {(s, p, o) for s, p, o, _ in s_rows}
    stats["sameas_triples_in"] = len(gs)
    stats["sameas_triples_out"] = len(sameas_final)
    report["sameas_iris_rewritten"] = len(s_map)
    report["sameas_literals_changed"] = s_stats["literals_html_unescaped"] + s_stats["literals_whitespace_stripped"]

    # outputs
    kg_out = args.out_dir / "imdb_kg_v1.2.ttl.gz"
    header = (
        "# IMDB4M v1.2 knowledge graph. Built from KG/imdb_kg_cleaned.ttl (v1.1) by\n"
        "# scripts/v12/build_kg_v12.py (see docs/handovers/HANDOVER_v1.2_merge_and_rotate.md, Step 2).\n\n"
    )
    print("Writing Turtle ...", flush=True)
    write_turtle_gz(final, kg_out, {"schema": SCHEMA, "xsd": str(XSD)}, header=header)
    write_turtle_gz(sameas_final, args.out_dir / "sameas_mappings_v1.2.ttl",
                    {"owl": "http://www.w3.org/2002/07/owl#", "wd": "http://www.wikidata.org/entity/"})
    with open(args.out_dir / "iri_map.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["old_iri", "canonical_iri"])
        for k in sorted(set(iri_map) | set(s_map)):
            w.writerow([k, iri_map.get(k) or s_map[k]])
    with open(args.out_dir / "date_year_mismatch.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["movie", "kept_year", "dropped_date"])
        for row in report["date_year_mismatch"]:
            w.writerow(row)
    nt_path = args.out_dir / "imdb_kg_v1.2.nt"
    print("Writing sorted N-Triples (git-ignored) ...", flush=True)
    with open(nt_path, "w", encoding="utf-8") as fh:
        for line in sorted(_nt_row(t) for t in final):
            fh.write(line)

    # checks: re-read the written file so the checks cover what is committed
    print("Re-reading the written KG for the checks ...", flush=True)
    from scripts.utils.kg_io import load_kg
    g2 = load_kg(kg_out)
    reread = set(g2)
    del g2
    synopses = json.loads(args.synopses.read_text(encoding="utf-8"))
    checks = run_checks(reread, seeds, synopses)
    recordings = {s for s, p, o in reread if p == RDF.type and o == S("MusicRecording")}
    urls_per_recording = Counter(s for s, p, o in reread if p == S("url") and s in recordings)
    checks["music_recordings_with_a_url"] = len(urls_per_recording)
    checks["music_recordings_with_several_urls"] = sum(1 for n in urls_per_recording.values() if n > 1)
    checks["reread_triples"] = len(reread)
    checks["reread_equals_built_graph_without_bnodes"] = (
        {t for t in reread if not any(isinstance(x, BNode) for x in t)}
        == {t for t in final if not any(isinstance(x, BNode) for x in t)}
    )
    nt_text = nt_path.read_text(encoding="utf-8")
    checks["slashless_matches_in_ntriples"] = len(
        re.findall(r"<https://www\.imdb\.com/(?:title|name|video|company)/(?:tt|nm|vi|co)\d+>", nt_text)
    )
    del nt_text

    comparison = {}
    ok = True
    for k, exp in EXPECTED.items():
        got = stats.get(k)
        if isinstance(exp, dict):
            got = dict(got or {})
        match = got == exp
        ok &= match
        comparison[k] = {"expected": exp, "actual": got, "match": match}
    checks_ok = (
        checks["slashless_entity_iris"] == 0
        and checks["slashless_matches_in_ntriples"] == 0
        and checks["imdb_ids_with_more_than_one_iri"] == 0
        and not checks["seed_movies_with_problems"]
        and checks["seed_movies"] == 376
        and {a["movie"] for a in checks["accepted_exceptions"]} <= set(ACCEPTED_NO_PERFORMANCE_ROLE)
        and checks["description_with_iri_object"] == 0
        and checks["movie_literals_over_2000_chars"] == 0
        and checks["literals_equal_to_a_synopsis"] == 0
        and checks["literals_containing_a_synopsis_start"] == 0
        and checks["reread_triples"] == stats["triples_out"]
        and checks["reread_equals_built_graph_without_bnodes"]
        and checks["seed_movies_with_gYear_and_no_date"] == 73
        and checks["datePublished_tt1220719"] == [f"2008^^{XSD.gYear}"]
        and checks["music_recordings_with_a_url"] == stats["soundtrack_url_triples_added"]
        and checks["music_recordings_with_several_urls"] == 0
    )

    v11_preds, v12_preds = set(counts_v11.pop("predicate_set")), set(counts_v12.pop("predicate_set"))
    v11_cls, v12_cls = set(counts_v11.pop("class_set")), set(counts_v12.pop("class_set"))
    out_files = [kg_out, args.out_dir / "iri_map.tsv", args.out_dir / "date_year_mismatch.tsv",
                 args.out_dir / "sameas_mappings_v1.2.ttl"]
    cleanup = {
        "task": "v12-merge step 2",
        "all_counts_match_section_9": ok,
        "all_checks_pass": checks_ok,
        "section_9_comparison": comparison,
        "counts": {k: v for k, v in stats.items()},
        "entities_present_under_both_forms": report["entities_present_under_both_forms"],
        "merged_movies_with_several_names": report["merged_movies_with_several_names"],
        "uploadDate_dropped": [list(x) for x in report["uploadDate_dropped"]],
        "graph_v1.1": counts_v11,
        "graph_v1.2": counts_v12,
        "predicates_added": sorted(v12_preds - v11_preds),
        "predicates_removed": sorted(v11_preds - v12_preds),
        "classes_added": sorted(v12_cls - v11_cls),
        "classes_removed": sorted(v11_cls - v12_cls),
        "sameas": {"iris_rewritten": report["sameas_iris_rewritten"], "literals_changed": report["sameas_literals_changed"]},
        "checks": checks,
        "soundtrack_links": links_report,
        "decisions": DECISIONS,
        "defaults_recorded": DEFAULTS_RECORDED,
        "outputs": [{"path": str(p.relative_to(REPO)), "sha256": sha256(p), "bytes": p.stat().st_size} for p in out_files],
        "uncompressed_kg_bytes": (args.out_dir / "imdb_kg_v1.2.ttl").stat().st_size,
    }
    (args.report_dir / "cleanup_report.json").write_text(json.dumps(cleanup, indent=2, ensure_ascii=False) + "\n")

    manifest = {
        "task": "v12-merge step 2",
        "git_commit": git_commit(),
        "command": "python -m scripts.v12.build_kg_v12 " + " ".join(argv if argv is not None else sys.argv[1:]),
        "inputs": [{"path": str(p.relative_to(REPO)), "sha256": h} for p, h in inputs.items()] + [{
            "path": "data/movies/tt*/movie_soundtrack/soundtrack_links.json",
            "files": len(link_files),
            "sha256": link_digest.hexdigest(),
            "note": "sha256 over the sorted lines '<path relative to data/movies>\\t<sha256 of the file>\\n' (git-ignored raw files)",
        }],
        "outputs": cleanup["outputs"],
        "seeds": {"global": None, "note": "deterministic; no randomness"},
        "machine": "laptop",
        "gpu": "none",
        "started": started,
        "runtime_seconds": round(time.time() - t0, 1),
        "library_versions": {"python": platform.python_version(), "rdflib": rdflib.__version__},
    }
    (args.report_dir / "run_manifest_step2.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(json.dumps({k: (v["actual"], v["expected"]) for k, v in comparison.items() if not v["match"]}, indent=1))
    print(f"counts match Section 9: {ok}; checks pass: {checks_ok}; {time.time()-t0:.0f}s")
    return 0 if (ok and checks_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
