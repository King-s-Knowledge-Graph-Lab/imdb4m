#!/usr/bin/env python3
"""eval-v2 Part D: diagnostics for the reviewer's questions (docs/handovers/HANDOVER_eval_v2.md).

Read-only queries on the release graph (``data/kg/v1.2/imdb_kg_v1.2.ttl.gz``, loaded into an in-memory pyoxigraph
store), on the stored person pages (``data/movies/actors/``), and on existing outputs (Step 5 RotatE manifests, Step 3
statistics and coverage, the soundtrack-link report). Nothing is written except ``results/diagnostics_v2/``.

    python3 -m scripts.eval_v2.diagnostics
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Set, Tuple

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

S = "http://schema.org/"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
VARIANTS = ("full", "decade", "rating", "genre", "language", "all_labels", "person_labels")
TRAILER_RE = re.compile(r"trailer|teaser|bande[- ]annonce|tr[aá]iler", re.IGNORECASE)
TITLE_RE = re.compile(r"^https://www\.imdb\.com/title/(tt\d+)/$")
NAME_RE = re.compile(r"^https://www\.imdb\.com/name/(nm\d+)/$")
FAILED_MEDIA_LABEL = "<imdb4m-release-v1>/kg/imdb_kg_failed_media.ttl"
IRI_IN_TTL = re.compile(r"<https://www\.imdb\.com/title/(tt\d+)/>\s+a\s+schema:Movie")


class Graph:
    """The release graph as subject/object indexes over pyoxigraph terms."""

    def __init__(self, path: Path, gz: bool = True):
        from pyoxigraph import RdfFormat, Store

        self.store = Store()
        self.store.bulk_load(gzip.open(path).read() if gz else path.read_bytes(), format=RdfFormat.TURTLE)
        self.n = len(self.store)

    def quads(self, s=None, p=None, o=None):
        from pyoxigraph import NamedNode

        return self.store.quads_for_pattern(s, NamedNode(p) if isinstance(p, str) else p, o)

    def objs(self, s, p: str) -> list:
        return [q.object for q in self.quads(s, S + p)]

    def subs(self, p: str, o=None) -> list:
        return [q.subject for q in self.quads(None, S + p, o)]

    def types(self, s) -> Set[str]:
        return {q.object.value for q in self.quads(s, RDF_TYPE)}


def kind(term) -> str:
    return type(term).__name__


# ---------------------------------------------------------------------------
# 1. Held-out variants
# ---------------------------------------------------------------------------

def item1(g: Graph, rotate_dir: Path, decade_pool: Set[str]) -> Dict:
    from pyoxigraph import NamedNode

    variants = {}
    for v in VARIANTS:
        m = json.loads((rotate_dir / f"kg_rotate_{v}_manifest.json").read_text())
        variants[v] = {"heldout_predicates": m["heldout_predicates"], "removed_triples": m["removed_triples"],
                       "training_variant_triples": m["training_variant_triples"]}
    by_type = {}
    for p in ("datePublished", "dateCreated", "inLanguage", "contentRating", "genre"):
        c = Counter()
        for q in g.quads(None, S + p):
            c["/".join(sorted(t.rsplit("/", 1)[-1] for t in g.types(q.subject))) or kind(q.subject)] += 1
        by_type[p] = dict(c)
    for v, info in variants.items():
        expected = sum(sum(by_type[p.rsplit("/", 1)[-1]].values()) for p in info["heldout_predicates"]
                       if p.rsplit("/", 1)[-1] in by_type)
        if v not in ("full", "person_labels"):
            info["graph_triples_with_heldout_predicates"] = expected
            info["removal_is_predicate_wide"] = expected == info["removed_triples"]

    review_of = {}
    for q in g.quads(None, S + "review"):
        review_of[q.object] = q.subject
    movie_dc, review_dc = [], []
    for q in g.quads(None, S + "dateCreated"):
        t = g.types(q.subject)
        if S + "Movie" in t:
            tt = TITLE_RE.match(q.subject.value).group(1)
            movie_dc.append({"movie": tt, "dateCreated": q.object.value,
                             "datePublished": sorted(o.value for o in g.objs(q.subject, "datePublished")),
                             "in_w3_decade_pool": tt in decade_pool})
        elif S + "Review" in t:
            m = review_of.get(q.subject)
            review_dc.append({"movie": TITLE_RE.match(m.value).group(1) if m is not None else None,
                              "year": int(q.object.value[:4])})
    rev_movies = sorted({r["movie"] for r in review_dc if r["movie"]})
    seed_reviews = Counter(TITLE_RE.match(review_of[r].value).group(1) for r in review_of
                           if TITLE_RE.match(review_of[r].value))
    lang_reviews = sum(1 for q in g.quads(None, S + "inLanguage") if S + "Review" in g.types(q.subject))
    first_year = {}
    for m in rev_movies:
        years = [int(o.value[:4]) for o in g.objs(NamedNode(f"https://www.imdb.com/title/{m}/"), "datePublished")]
        first_year[m] = min(years) if years else None
    same_decade = sum(1 for r in review_dc if r["movie"] and first_year.get(r["movie"])
                      and r["year"] // 10 == first_year[r["movie"]] // 10)
    return {
        "variants": variants,
        "predicate_triples_by_subject_type": by_type,
        "dateCreated_on_movies": {
            "held_out_in_decade_variant": False, "held_out_in_all_labels_variant": False,
            "movies": len(movie_dc), "in_w3_decade_pool": sum(m["in_w3_decade_pool"] for m in movie_dc),
            "list": sorted(movie_dc, key=lambda x: x["movie"]),
        },
        "dateCreated_on_reviews": {
            "held_out_in_decade_variant": False, "held_out_in_all_labels_variant": False,
            "reviews": len(review_dc), "reviews_in_graph": len(review_of), "seed_movies_with_reviews": len(seed_reviews),
            "seed_movies_with_a_dated_review": len(rev_movies),
            "seed_movies_with_a_dated_review_in_w3_decade_pool": sum(1 for m in rev_movies if m in decade_pool),
            "review_dates_in_the_release_decade": same_decade,
        },
        "inLanguage_on_reviews": {"triples": lang_reviews,
                                  "removed_in_language_variant": "http://schema.org/inLanguage" in
                                  variants["language"]["heldout_predicates"],
                                  "removed_in_all_labels_variant": "http://schema.org/inLanguage" in
                                  variants["all_labels"]["heldout_predicates"],
                                  "affected_movies": 0},
    }


# ---------------------------------------------------------------------------
# 2. Performance roles of the title-page cast
# ---------------------------------------------------------------------------

def person_page_sections(path: Path) -> Dict[str, Set[str]]:
    """Titles in the KNOWN FOR stub section and in the role section of a stored person page."""
    text = path.read_text(encoding="utf-8")
    kf = text.find("# KNOWN FOR")
    roles = text.find("# MOVIE DEFINITIONS (With Character Roles)")
    known = set(IRI_IN_TTL.findall(text[kf:roles if roles > kf else len(text)])) if kf >= 0 else set()
    with_roles = set(IRI_IN_TTL.findall(text[roles:])) if roles >= 0 else set()
    return {"known_for": known, "role_section": with_roles}


def item2(g: Graph, actors_dir: Path, seeds: List) -> Dict:
    from pyoxigraph import BlankNode, NamedNode

    credits, rows = 0, []
    for m in seeds:
        cast = {o for o in g.objs(m, "actor") if isinstance(o, NamedNode)}
        roles = {a for r in g.objs(m, "actor") if isinstance(r, BlankNode) for a in g.objs(r, "actor")}
        credits += len(cast)
        for p in sorted(cast, key=lambda x: x.value):
            rows.append((m, p, p in roles))
    with_role = sum(1 for r in rows if r[2])
    sections: Dict[str, Dict] = {}
    cause = Counter()
    missing_sizes = Counter()
    examples = defaultdict(list)
    for m, p, has in rows:
        tt, nm = TITLE_RE.match(m.value).group(1), NAME_RE.match(p.value).group(1)
        f = actors_dir / nm / f"{nm}.ttl"
        if nm not in sections:
            sections[nm] = person_page_sections(f) if f.exists() else None
        sec = sections[nm]
        performer = any(o == m for o in g.objs(p, "performerIn"))
        if has:
            cause["role_present" + ("" if sec and tt in sec["role_section"] else "_not_from_role_section")] += 1
            continue
        if sec is None:
            c = "no stored person page"
        elif tt in sec["known_for"]:
            c = "title in the person's Known For block (parser skips Known For titles when writing roles)"
        elif tt in sec["role_section"]:
            c = "title in the role section but no role on the movie"
        elif performer:
            c = "performerIn without a role entry (other)"
        else:
            c = "title not in the stored filmography (no performerIn, no role)"
        cause[c] += 1
        if sec is not None and c.startswith("title not in the stored filmography"):
            missing_sizes[len(sec["role_section"])] += 1
        if len(examples[c]) < 3:
            name = next((o.value for o in g.objs(p, "name")), "")
            mname = next((o.value for o in g.objs(m, "name")), "")
            examples[c].append({"movie": tt, "movie_name": mname, "person": nm, "person_name": name,
                                "performerIn_movie": performer})
    known_with_role = 0
    known_pairs = 0
    for nm, sec in sections.items():
        if not sec:
            continue
        p = NamedNode(f"https://www.imdb.com/name/{nm}/")
        role_movies = {q.subject for r in g.subs("actor", p) if isinstance(r, BlankNode)
                       for q in g.quads(None, S + "actor", r)}
        for tt in sec["known_for"]:
            known_pairs += 1
            known_with_role += NamedNode(f"https://www.imdb.com/title/{tt}/") in role_movies
    titanic = NamedNode("https://www.imdb.com/title/tt0120338/")
    tit = {}
    for nm in ("nm0000138", "nm0000701"):
        p = NamedNode(f"https://www.imdb.com/name/{nm}/")
        sec = sections.get(nm) or person_page_sections(actors_dir / nm / f"{nm}.ttl")
        tit[nm] = {"cast_on_title_page": any(o == p for o in g.objs(titanic, "actor")),
                   "performerIn_titanic": any(o == titanic for o in g.objs(p, "performerIn")),
                   "titanic_in_known_for": "tt0120338" in sec["known_for"],
                   "known_for": sorted(sec["known_for"])}
    page_sizes = Counter(len(person_page_sections(f)["role_section"]) for f in actors_dir.glob("nm*/nm*.ttl"))
    no_role = credits - with_role
    return {
        "title_page_credits": credits, "with_role": with_role, "share_with_role": with_role / credits,
        "without_role": no_role,
        "causes": {c: {"n": n, "share_of_without_role": n / no_role} for c, n in cause.items()
                   if not c.startswith("role_present")},
        "credits_with_role_from_role_section": cause["role_present"],
        "credits_with_role_not_from_role_section": cause["role_present_not_from_role_section"],
        "credits_in_role_section_without_role": cause["title in the role section but no role on the movie"],
        "filmography_size": {
            "person_pages": sum(page_sizes.values()),
            "pages_by_role_entries_10_to_20": {k: page_sizes[k] for k in range(10, 21)},
            "pages_with_no_role_entry": page_sizes[0],
            "not_in_filmography_credits_by_role_entries_of_the_page": dict(sorted(missing_sizes.items())),
            "not_in_filmography_credits_on_pages_with_15_entries": missing_sizes[15],
            "not_in_filmography_credits_on_pages_with_no_entry": missing_sizes[0],
        },
        "examples": dict(examples),
        "known_for_titles_in_person_pages": known_pairs, "known_for_titles_with_a_role_in_graph": known_with_role,
        "titanic": tit,
        "code": "scripts/parsing/parse_imdb_actor.py: performer_known_for = the Known For titles; in the loop over the "
                "filmography entries, `if entry[\"id\"] in performer_known_for: continue` skips them, so they get "
                "schema:performerIn but no PerformanceRole (no characterName); the stub movie of the Known For "
                "section has only schema:name and schema:url",
    }


# ---------------------------------------------------------------------------
# 3. Person videos
# ---------------------------------------------------------------------------

def item3(g: Graph, seeds: List) -> Dict:
    from pyoxigraph import NamedNode

    persons = defaultdict(set)
    for q in g.quads(None, S + "video"):
        if isinstance(q.subject, NamedNode) and NAME_RE.match(q.subject.value):
            persons[q.object].add(q.subject)
    names = {v: [o.value for o in g.objs(v, "name")] for v in persons}
    trailer_like = [v for v, ns in names.items() if any(TRAILER_RE.search(n) for n in ns)]
    word = Counter()
    for v in trailer_like:
        for n in names[v]:
            for w in ("trailer", "teaser", "bande-annonce", "bande annonce", "tráiler"):
                if w in n.lower():
                    word[w] += 1
    dist = Counter(len(ps) for ps in persons.values())
    seed_trailers = {o for m in seeds for o in g.objs(m, "trailer")}
    all_trailers = {q.object for q in g.quads(None, S + "trailer")}
    overlap = set(persons) & seed_trailers
    return {
        "distinct_person_videos": len(persons),
        "person_video_links": sum(len(ps) for ps in persons.values()),
        "persons_with_a_video": len({p for ps in persons.values() for p in ps}),
        "trailer_like_names": {"n": len(trailer_like), "share": len(trailer_like) / len(persons),
                               "regex": TRAILER_RE.pattern, "case_insensitive": True,
                               "by_word": dict(word), "videos_without_a_name": sum(1 for ns in names.values() if not ns)},
        "persons_per_video": {str(k): dist[k] for k in sorted(dist)},
        "videos_linked_from_more_than_one_person": sum(n for k, n in dist.items() if k > 1),
        "also_trailer_of_a_seed_movie": len(overlap), "expected": 134, "equals_expected": len(overlap) == 134,
        "also_trailer_of_any_movie": len(set(persons) & all_trailers),
        "overlap_trailer_like": sum(1 for v in overlap if v in set(trailer_like)),
    }


# ---------------------------------------------------------------------------
# 4. Coverage definitions
# ---------------------------------------------------------------------------

def item4(g: Graph, coverage_json: Path) -> Dict:
    from pyoxigraph import BlankNode, Literal as OxLiteral, NamedNode
    from rdflib import BNode, Literal, URIRef

    from scripts.analysis import modality_count_from_cleaned_kg as mc

    def conv(t):
        if isinstance(t, NamedNode):
            return URIRef(t.value)
        if isinstance(t, BlankNode):
            return BNode(t.value)
        if isinstance(t, OxLiteral):
            return Literal(t.value)
        raise TypeError(t)

    spo, ops, types = defaultdict(list), defaultdict(list), defaultdict(set)
    for q in g.store:
        s, p, o = conv(q.subject), URIRef(q.predicate.value), conv(q.object)
        spo[s].append((p, o))
        ops[o].append((s, p))
        if q.predicate.value == RDF_TYPE:
            types[s].add(o)
    movie_ids, actor_ids = mc.discover_seed_ids()

    def breakdown(uris, inverse_actor: bool) -> Tuple[Counter, int]:
        """The traversal of mc.count_modalities, counting text literals per (holder class, predicate)."""
        counts = Counter()
        visited = set(uris)
        stack = list(uris)
        if inverse_actor:
            for e in uris:
                for s, p in ops.get(e, ()):
                    if p == mc.SCHEMA.actor and mc.SCHEMA.PerformanceRole in types.get(s, set()) and s not in visited:
                        visited.add(s)
                        stack.append(s)
                for s, p in ops.get(e, ()):
                    if p == mc.SCHEMA.mainEntity and mc.SCHEMA.ImageObject in types.get(s, set()) and s not in visited:
                        visited.add(s)
                        stack.append(s)
        while stack:
            node = stack.pop()
            holder = "entity" if node in uris else ("/".join(sorted(str(t).rsplit("/", 1)[-1] for t in types.get(node, ())))
                                                    or "untyped blank node")
            for p, o in spo.get(node, ()):
                if p in mc.TEXT_PREDICATES and isinstance(o, Literal):
                    counts[(holder, str(p).rsplit("/", 1)[-1])] += 1
                if isinstance(o, BNode) and o not in visited:
                    visited.add(o)
                    stack.append(o)
                    continue
                if isinstance(o, URIRef) and o not in visited and types.get(o, set()) & mc.EXPAND_TYPES:
                    visited.add(o)
                    stack.append(o)
        return counts, sum(counts.values())

    out = {}
    published = json.loads(coverage_json.read_text())
    for label, ids, prefix, inverse, key in (("movies", movie_ids, "https://www.imdb.com/title/", False, "movies"),
                                             ("persons", actor_ids, "https://www.imdb.com/name/", True, "actors")):
        total = Counter()
        mismatch = 0
        for i in ids:
            uris = mc.entity_uri_variants(prefix, i)
            c, n = breakdown(uris, inverse)
            t, *_ = mc.count_modalities(uris, spo, ops, types, include_audio=label == "movies", include_inverse_actor=inverse)
            mismatch += n != t
            total.update(c)
        n = len(ids)
        avg = sum(total.values()) / n
        by_holder = Counter()
        for (h, _p), v in total.items():
            by_holder[h] += v
        out[label] = {
            "entities": n, "avg_text_elements": avg, "published_avg": published[key]["avg_count"]["text"],
            "equals_published": abs(avg - published[key]["avg_count"]["text"]) < 1e-9,
            "breakdown_sums_equal_count_modalities": mismatch == 0,
            "avg_by_holder": {h: v / n for h, v in by_holder.most_common()},
            "avg_by_holder_and_predicate": {f"{h}.{p}": v / n for (h, p), v in total.most_common(25)},
        }
    out["definition"] = (
        "scripts/analysis/modality_count_from_cleaned_kg.py: per entity, the number of literal-valued triples with one "
        "of 14 text predicates (name, abstract, description, reviewBody, caption, keywords, genre, inLanguage, "
        "contentRating, alternateName, characterName, jobTitle, currency, unitCode), on the entity itself, on blank "
        "nodes reached from it (reviews, ratings, roles, recordings, compositions, places, awards, ...) and on linked "
        "nodes of the expanded classes (ImageObject, VideoObject, MusicRecording, ...); for persons also the "
        "PerformanceRole nodes that point to the person (schema:actor) and the ImageObjects whose schema:mainEntity "
        "is the person. Every literal counts (a name or a keyword counts like a review), and the Avg. is the mean over "
        "the 376 seed movies / 5,484 persons of the person tier")
    return out


# ---------------------------------------------------------------------------
# 5. Degree statistics
# ---------------------------------------------------------------------------

def item5(kg_path: Path, stats_json: Path) -> Dict:
    """The node and edge sets of kg_statistics.rdf_to_networkx_directed, on the graph as rdflib parses it."""
    import rdflib
    from rdflib import Literal

    rg = rdflib.Graph()
    rg.parse(data=gzip.open(kg_path).read().decode("utf-8"), format="turtle")
    n_triples = len(rg)
    terms = set()
    edges = set()
    for s, _p, o in rg:
        terms.add(s)
        terms.add(o)
        edges.add((str(s), str(o)))
    del rg
    str_nodes = {str(t) for t in terms}
    deg = Counter()
    for s, o in edges:
        deg[s] += 1
        deg[o] += 1
    values = sorted(deg.values(), reverse=True)
    thr = values[len(values) // 100]
    hubs = sum(1 for v in values if v >= thr)
    published = json.loads(stats_json.read_text())
    dg = published["directed_graph"]
    collapsed = Counter()
    by_value = defaultdict(set)
    for t in terms:
        if not isinstance(t, Literal):
            kind_ = type(t).__name__
        elif t.language:
            kind_ = "Literal@" + t.language
        else:
            kind_ = "Literal^^" + (str(t.datatype).rsplit("#", 1)[-1] if t.datatype else "plain")
        by_value[str(t)].add(kind_)
    for v, ks in by_value.items():
        if len(ks) > 1:
            collapsed[" = ".join(sorted(ks))] += 1
    lit_dupes = len(terms) - len(str_nodes)
    return {
        "rdf_terms": len(terms), "published_rdf_nodes": published["nodes"]["num_nodes"],
        "networkx_nodes_str_keyed": len(str_nodes), "published_directed_nodes": dg["nodes"],
        "terms_collapsed_by_str": lit_dupes, "collapse_kinds_by_lexical_value": dict(collapsed.most_common()),
        "triples": n_triples, "distinct_subject_object_pairs": len(edges), "published_directed_edges": dg["edges"],
        "parallel_triples_merged": n_triples - len(edges),
        "avg_in_degree_recomputed": len(edges) / len(str_nodes), "published_avg_in_degree": dg["avg_in_degree"],
        "triples_over_rdf_nodes": n_triples / published["nodes"]["num_nodes"],
        "hub_threshold": thr, "published_hub_threshold": dg["hub_degree_threshold"],
        "hubs_degree_ge_threshold": hubs, "published_hubs": dg["hub_nodes_top1pct"],
        "nodes_with_degree_gt_threshold": sum(1 for v in values if v > thr),
        "nodes_with_degree_eq_threshold": sum(1 for v in values if v == thr),
        "one_percent_of_networkx_nodes": len(str_nodes) / 100,
        "code": "scripts/analysis/kg_statistics.py: rdf_to_networkx_directed builds a networkx.DiGraph keyed by str(term) "
                "(one edge per subject-object pair; literals and IRIs with the same string are one node); hubs = nodes "
                "with total degree >= the degree at position n // 100 of the descending degree list (ties included)",
    }


# ---------------------------------------------------------------------------
# 6. Judged link absent from the graph
# ---------------------------------------------------------------------------

def item6(g: Graph, report_json: Path, links_json: Path, soundtrack_ttl: Path, kg_v11: Path, failed_media: Path,
          audio_rows: Path) -> Dict:
    import rdflib
    from pyoxigraph import NamedNode

    from scripts.v12.build_kg_v12 import sha256
    from scripts.w7.manifest import rel

    report = json.loads(report_json.read_text())
    unmatched = report["matching"]["unmatched_by_movie"]
    entry = next(e for e in (unmatched["tt0266697"] if isinstance(unmatched, dict) else
                             [x for x in unmatched if x.get("movie") == "tt0266697"]) if "VTR5AT1QwXw" in e["url"])
    gold = report["checks"]["gold"]
    unjudged = [x for x in gold["judged_links_not_in_graph"] if x["judged_correct"] is None]
    assert [x["movie"] for x in unjudged] == ["tt0796366"]
    m = NamedNode("https://www.imdb.com/title/tt0266697/")
    recs = []
    pat = re.compile(r"misunderstood|esmeralda", re.IGNORECASE)
    for r in g.objs(m, "audio"):
        name = [o.value for o in g.objs(r, "name")]
        artists = [n.value for a in g.objs(r, "byArtist") for n in (g.objs(a, "name") or [a])]
        comps = g.objs(r, "recordingOf")
        comp = [{"name": [o.value for o in g.objs(c, "name")],
                 "author": [o.value for o in g.objs(c, "author")], "composer": [o.value for o in g.objs(c, "composer")],
                 "lyricist": [o.value for o in g.objs(c, "lyricist")]} for c in comps]
        text = " ".join(name + artists + [x for c in comp for x in c["name"]])
        if pat.search(text):
            recs.append({"name": name, "byArtist": artists, "recordingOf": comp,
                         "url": [o.value for o in g.objs(r, "url")]})
    raw = json.loads(links_json.read_text())
    raw_entry = raw[entry["index"]]["soundtrack"]
    assert raw_entry["title"] == entry["title"]

    def recording_in(path: Path, fmt: str = "turtle") -> List[Dict]:
        rg = rdflib.Graph()
        rg.parse(path, format=fmt)
        sch = rdflib.Namespace(S)
        out = []
        for subj, pred, r in rg.triples((None, sch.audio, None)):
            if str(subj) != m.value or not any(pat.search(str(n)) for n in rg.objects(r, sch.name)):
                continue
            out.append({
                "name": [str(n) for n in rg.objects(r, sch.name)],
                "byArtist": [str(a) for a in rg.objects(r, sch.byArtist)],
                "byArtist_name": [str(n) for a in rg.objects(r, sch.byArtist) for n in rg.objects(a, sch.name)],
                "recordingOf": [{"name": [str(n) for n in rg.objects(c, sch.name)],
                                 "author": sorted(str(a) for a in rg.objects(c, sch.author))}
                                for c in rg.objects(r, sch.recordingOf)],
            })
        return out

    g11 = Graph(kg_v11, gz=False)
    with open(audio_rows, newline="") as fh:
        rows = [r for r in csv.reader(fh, delimiter="\t") if r and r[0] == "tt0266697"]
    return {
        "judged_links": gold["judged_links"] - len(unjudged),
        "judged_links_in_graph": gold["judged_links_in_graph"],
        "counting": "links of the soundtrack sheet with a judgement (W6): the merge report counts the 149 sheet links "
                    "including the unjudged tt0796366 \"Future Blues\" (judged_correct null, absent from the graph), so "
                    "148 judged links, 147 of them in the graph",
        "absent_judged": [x for x in gold["judged_links_not_in_graph"] if x["judged_correct"] is not None],
        "note_tt0796366": "the second absent link (tt0796366 \"Future Blues\") was never judged (results/w6/README.md)",
        "link_file_entry": {"index": entry["index"], **raw_entry, "best_match_url": entry["url"],
                            "confidence": entry["confidence"]},
        "report_reason": entry["reason"],
        "graph_recordings_of_tt0266697_matching_misunderstood_or_esmeralda": recs,
        "recordings_of_tt0266697": len(g.objs(m, "audio")),
        "imdb_soundtrack_page": {"path": rel(soundtrack_ttl),
                                 "recordings": len(re.findall(r"a schema:MusicRecording", soundtrack_ttl.read_text())),
                                 "entry": recording_in(soundtrack_ttl)},
        "v1_failed_media_side_graph": None if failed_media is None else {
            "path": "imdb4m-release-v1/kg/imdb_kg_failed_media.ttl (v1 release; outside the repository)",
            "sha256": sha256(failed_media), "entry": recording_in(failed_media)},
        "v1_1_graph": {"path": rel(kg_v11), "recordings_of_tt0266697": len(g11.objs(m, "audio")),
                       "entry": [r.value for r in g11.objs(m, "audio")
                                 if any(pat.search(n.value) for n in g11.objs(r, "name"))]},
        "audio_table_rows_of_tt0266697": len(rows),
        "audio_table_rows_with_this_url": sum(1 for r in rows if len(r) > 1 and "VTR5AT1QwXw" in r[1]),
        "cause": "The recording was removed before v1.2: the v1.1 media clean-up (kg_cleanup/reconcile.py, "
                 "_reconcile_audio) deletes a recording whose soundtrack link has no audio file on disk "
                 "(reason missing-on-disk) and moves its subgraph to the failed-media side graph. v1.2 is built "
                 "from the v1.1 graph, so the movie has 31 of the 32 recordings of its IMDb soundtrack page, the "
                 "link entry matches no recording name, and rule 6 adds no triple.",
    }


# ---------------------------------------------------------------------------

def readme(res: Dict) -> str:
    def n(x) -> str:
        return f"{x:,}"

    def pct(x) -> str:
        return f"{100 * x:.1f}%"

    i1, i2, i3, i4, i5, i6 = (res[k] for k in ("1_heldout_variants", "2_performance_roles", "3_person_videos",
                                                "4_coverage_definitions", "5_degree_statistics",
                                                "6_judged_link_absent"))
    L = ["# eval-v2 Part D: diagnostics", "",
         "Read-only queries on the release graph (`data/kg/v1.2/imdb_kg_v1.2.ttl.gz`, "
         f"{n(res['graph']['triples'])} triples, {res['graph']['seed_movies']} seed movies) and on existing outputs. "
         "Every number below is in `diagnostics.json`; `run_manifest.json` lists the inputs with their SHA-256. "
         "Generated by `python3 -m scripts.eval_v2.diagnostics`.", "",
         "## 1. Held-out variants", "",
         "Predicates removed per RotatE variant (Step 5 run manifests, `results/v12_merge/rotate/`). The removal is "
         "predicate-wide: every triple with a held-out predicate is removed, whatever its subject.", "",
         "| Variant | Removed predicates | Removed triples |", "|---|---|---:|"]
    for v, d in i1["variants"].items():
        preds = ", ".join("`schema:" + p.rsplit("/", 1)[-1] + "`" for p in d["heldout_predicates"]) or "none"
        L.append(f"| {v} | {preds} | {n(d['removed_triples'])} |")
    dc, dr, il = i1["dateCreated_on_movies"], i1["dateCreated_on_reviews"], i1["inLanguage_on_reviews"]
    L += ["",
          f"- `schema:dateCreated` is removed in no variant. It is on {dc['movies']} seed movies "
          f"({dc['in_w3_decade_pool']} in the W3 decade pool), so these movies keep a full date in the decade and "
          "all-labels variants:", ""]
    L += [f"  - {x['movie']}: dateCreated {x['dateCreated']}, datePublished {', '.join(x['datePublished'])}"
          for x in dc["list"]]
    L += ["",
          f"  It is also on {n(dr['reviews'])} review nodes (the review date, not the release date); "
          f"{dr['seed_movies_with_a_dated_review_in_w3_decade_pool']} movies of the decade pool have a dated review, "
          f"and for {dr['review_dates_in_the_release_decade']} of the {dr['reviews']} movies the review date falls in "
          "the release decade.",
          f"- `schema:inLanguage` on review nodes ({n(il['triples'])} triples) is removed in the language and "
          f"all-labels variants, together with the {n(i1['predicate_triples_by_subject_type']['inLanguage']['Movie'])} "
          f"movie triples; affected movies: {il['affected_movies']}.", "",
          "## 2. Performance roles of the title-page cast", "",
          f"{n(i2['with_role'])} of {n(i2['title_page_credits'])} title-page credits of the seed movies "
          f"({pct(i2['share_with_role'])}) have a `schema:PerformanceRole` on that movie. The other "
          f"{n(i2['without_role'])}:", "",
          "| Cause | Credits | Share of the credits without a role |", "|---|---:|---:|"]
    for c, d in i2["causes"].items():
        L.append(f"| {c} | {n(d['n'])} | {pct(d['share_of_without_role'])} |")
    fs = i2["filmography_size"]
    L += ["", "- Known For titles (the main cause), in the code: " + i2["code"] + ". The person pages list "
          f"{n(i2['known_for_titles_in_person_pages'])} Known For titles, and only "
          f"{n(i2['known_for_titles_with_a_role_in_graph'])} of them have a role (from a second filmography entry).",
          "- Roles are not dropped after parsing: no credit whose title is in the role section of the stored person "
          f"page lacks the role ({i2['credits_in_role_section_without_role']}), and every role of the graph comes from "
          f"such a section ({n(i2['credits_with_role_from_role_section'])} of {n(i2['with_role'])}); merging, pruning "
          "and deduplication remove none.",
          "- Truncated filmographies: of the stored person pages, "
          + ", ".join(f"{n(v)} have {k}" for k, v in fs["pages_by_role_entries_10_to_20"].items())
          + " role entries; the excess at exactly 15 indicates that some stored filmographies stop at 15 entries. "
          f"Of the {n(i2['causes'].get('title not in the stored filmography (no performerIn, no role)', {}).get('n', 0))} "
          f"credits whose title is not in the stored filmography, {fs['not_in_filmography_credits_on_pages_with_15_entries']} "
          f"are on pages with exactly 15 entries and {fs['not_in_filmography_credits_on_pages_with_no_entry']} on pages "
          f"with no role entry ({n(fs['pages_with_no_role_entry'])} pages have none).",
          "- The graph is not changed.", "", "Examples:", ""]
    for c, ex in i2["examples"].items():
        L.append(f"- {c}: " + "; ".join(f"{e['person_name']} ({e['person']}) in {e['movie_name']} ({e['movie']})"
                                       for e in ex))
    t = i2["titanic"]
    L += [f"- Titanic: Leonardo DiCaprio (nm0000138) and Kate Winslet (nm0000701) both have `schema:performerIn` "
          "Titanic, and Titanic is in the Known For block of "
          + ("both pages, so neither gets a role." if t["nm0000138"]["titanic_in_known_for"]
             and t["nm0000701"]["titanic_in_known_for"] else "not both pages (see diagnostics.json)."), "",
          "## 3. Person videos", "",
          f"- Distinct person videos: {n(i3['distinct_person_videos'])} ({n(i3['person_video_links'])} person-video "
          "links).",
          f"- Trailer-like names (`{i3['trailer_like_names']['regex']}`, case-insensitive): "
          f"{n(i3['trailer_like_names']['n'])} ({pct(i3['trailer_like_names']['share'])}); by word: "
          + ", ".join(f"{k} {v}" for k, v in i3["trailer_like_names"]["by_word"].items()) + ".",
          f"- Linked from more than one person: {n(i3['videos_linked_from_more_than_one_person'])}. Persons per "
          "video: " + ", ".join(f"{k}: {n(v)}" for k, v in i3["persons_per_video"].items()) + ".",
          f"- Also the `schema:trailer` of a seed movie: {i3['also_trailer_of_a_seed_movie']} (expected "
          f"{i3['expected']}); of these, {i3['overlap_trailer_like']} have a trailer-like name.", "",
          "## 4. Coverage table definitions", "",
          i4["definition"] + ".", ""]
    for lab in ("movies", "persons"):
        d = i4[lab]
        L.append(f"- {lab.capitalize()}: Avg. {d['avg_text_elements']:.2f} (published {d['published_avg']:.2f}, "
                 f"equal: {d['equals_published']}); mean per entity by holder: "
                 + ", ".join(f"{h} {v:.2f}" for h, v in d["avg_by_holder"].items()) + ".")
    L += ["", "## 5. Degree statistics", "",
          f"- Average degree: the published {i5['published_avg_in_degree']:.4f} is edges / nodes of the networkx "
          f"`DiGraph` of `scripts/analysis/kg_statistics.py`, keyed by `str(term)`, in which parallel triples between "
          f"the same subject and object are one edge ({n(i5['distinct_subject_object_pairs'])} edges from "
          f"{n(i5['triples'])} triples) and terms with the same string are one node ({n(i5['networkx_nodes_str_keyed'])} "
          f"nodes from {n(i5['rdf_terms'])} RDF terms), not {n(i5['triples'])} / {n(i5['rdf_terms'])} = "
          f"{i5['triples_over_rdf_nodes']:.3f}.",
          f"- Hubs: the {n(i5['hubs_degree_ge_threshold'])} hub nodes are the nodes with total degree at least the "
          f"degree at rank n // 100 ({i5['hub_threshold']}), so the {n(i5['nodes_with_degree_eq_threshold'])} nodes "
          f"tied at that degree are all included ({n(i5['nodes_with_degree_gt_threshold'])} have a higher degree); "
          f"1% of the {n(i5['networkx_nodes_str_keyed'])} networkx nodes would be {i5['one_percent_of_networkx_nodes']:.0f}.",
          f"- Recomputed against published: nodes {n(i5['networkx_nodes_str_keyed'])} / "
          f"{n(i5['published_directed_nodes'])}, edges {n(i5['distinct_subject_object_pairs'])} / "
          f"{n(i5['published_directed_edges'])}, hubs {n(i5['hubs_degree_ge_threshold'])} / {n(i5['published_hubs'])}, "
          f"threshold {i5['hub_threshold']} / {i5['published_hub_threshold']}.", "",
          "## 6. Judged link absent from the graph", "",
          f"{i6['judged_links']} soundtrack links are judged; {i6['judged_links_in_graph']} of them are in the graph. "
          f"The absent one is tt0266697 (Kill Bill: Vol. 1), \"{i6['link_file_entry']['title']}\", "
          f"{i6['link_file_entry']['best_match_url']} (judged correct). The second link absent from the graph, "
          "tt0796366 \"Future Blues\", was never judged.", "",
          f"- Link entry (`soundtrack_links.json`, index {i6['link_file_entry']['index']}): title "
          f"\"{i6['link_file_entry']['title']}\", performer {i6['link_file_entry']['performer']}, composer "
          f"{i6['link_file_entry']['composer']}, confidence {i6['link_file_entry']['confidence']}.",
          f"- Rule 6 (unmatched entry): \"{i6['report_reason']}\". The graph has "
          f"{i6['recordings_of_tt0266697']} recordings for the movie and none of them has this name "
          "(or contains \"Misunderstood\" or \"Esmeralda\"): the IMDb track is not in the graph at all.",
          f"- The IMDb soundtrack page of the movie (`{i6['imdb_soundtrack_page']['path']}`) has "
          f"{i6['imdb_soundtrack_page']['recordings']} recordings, including this one: `schema:MusicRecording` "
          f"\"{i6['imdb_soundtrack_page']['entry'][0]['name'][0]}\", `schema:byArtist` "
          f"<{i6['imdb_soundtrack_page']['entry'][0]['byArtist'][0]}> "
          f"({i6['imdb_soundtrack_page']['entry'][0]['byArtist_name'][0]}), `schema:recordingOf` a "
          f"`schema:MusicComposition` of the same name with {len(i6['imdb_soundtrack_page']['entry'][0]['recordingOf'][0]['author'])} "
          "`schema:author`s.",
          f"- The v1.1 graph (`{i6['v1_1_graph']['path']}`), from which v1.2 is built, already has "
          f"{i6['v1_1_graph']['recordings_of_tt0266697']} recordings for the movie, without this one."]
    if i6["v1_failed_media_side_graph"]:
        L.append(f"- The recording, with the same triples, is in the failed-media side graph of the v1 release "
                 f"({i6['v1_failed_media_side_graph']['path']}, SHA-256 "
                 f"{i6['v1_failed_media_side_graph']['sha256'][:12]}…).")
    L += [f"- The audio embedding table has {i6['audio_table_rows_of_tt0266697']} soundtrack rows for the movie, "
          f"{i6['audio_table_rows_with_this_url']} with this URL.",
          f"- Cause: {i6['cause']}", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", type=Path, default=REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz")
    ap.add_argument("--rotate-dir", type=Path, default=REPO / "results/v12_merge/rotate")
    ap.add_argument("--actors-dir", type=Path, default=REPO / "data/movies/actors")
    ap.add_argument("--w3-dir", type=Path, default=REPO / "results/w3")
    ap.add_argument("--coverage-json", type=Path, default=REPO / "results/v12_merge/stats/coverage/modality_counts_from_kg_v1.2.json")
    ap.add_argument("--stats-json", type=Path, default=REPO / "results/v12_merge/stats/kg_stats_v1.2.json")
    ap.add_argument("--links-report", type=Path, default=REPO / "results/v12_merge/soundtrack_links_report.json")
    ap.add_argument("--links-json", type=Path, default=REPO / "data/movies/tt0266697/movie_soundtrack/soundtrack_links.json")
    ap.add_argument("--soundtrack-ttl", type=Path,
                    default=REPO / "data/movies/tt0266697/movie_soundtrack/tt0266697_soundtrack.ttl")
    ap.add_argument("--kg-v11", type=Path, default=REPO / "data/kg/imdb_kg_cleaned.ttl")
    ap.add_argument("--audio-rows", type=Path, default=REPO / "data/kg/v1.2/soundtrack_audio_rows.tsv")
    ap.add_argument("--failed-media", type=Path, default=None,
                    help="imdb_kg_failed_media.ttl of the v1 release (not in the repository); optional")
    ap.add_argument("--out-dir", type=Path, default=REPO / "results/diagnostics_v2")
    args = ap.parse_args(argv)
    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    g = Graph(args.kg)
    from pyoxigraph import NamedNode

    seeds = sorted({s for s in g.subs("abstract") if isinstance(s, NamedNode) and TITLE_RE.match(s.value)},
                   key=lambda x: x.value)

    with open(args.w3_dir / "pool.csv", newline="") as fh:
        decade_pool = {r["entity_id"] for r in csv.DictReader(fh) if r["target"] == "decade"}
    timings = {}
    res = {"graph": {"triples": g.n, "seed_movies": len(seeds)}}
    for name, fn in (("1_heldout_variants", lambda: item1(g, args.rotate_dir, decade_pool)),
                     ("2_performance_roles", lambda: item2(g, args.actors_dir, seeds)),
                     ("3_person_videos", lambda: item3(g, seeds)),
                     ("4_coverage_definitions", lambda: item4(g, args.coverage_json)),
                     ("5_degree_statistics", lambda: item5(args.kg, args.stats_json)),
                     ("6_judged_link_absent", lambda: item6(g, args.links_report, args.links_json, args.soundtrack_ttl,
                                                                args.kg_v11, args.failed_media, args.audio_rows))):
        t = time.time()
        res[name] = fn()
        timings[name] = round(time.time() - t, 1)
        print(name, timings[name], "s", flush=True)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "diagnostics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str) + "\n")
    (out / "README.md").write_text(readme(json.loads(json.dumps(res, default=str))))

    import pyoxigraph
    import rdflib

    from scripts.v12.build_kg_v12 import git_commit, sha256
    from scripts.w7.manifest import rel

    inputs = [args.kg, *(args.rotate_dir / f"kg_rotate_{v}_manifest.json" for v in VARIANTS), args.w3_dir / "pool.csv",
              args.coverage_json, args.stats_json, args.links_report, args.links_json, args.soundtrack_ttl,
              args.kg_v11, args.audio_rows]
    m = {
        "task": "eval-v2 part D: diagnostics",
        "git_commit": git_commit(),
        "note": "git_commit is the parent commit; the code listed under code is committed together with these "
                "results (one commit per part). The stored person pages (data/movies/actors/*/*.ttl, 5,484 files) "
                "are read for item 2.",
        "code": {rel(p): sha256(p) for p in (Path(__file__), REPO / "scripts/analysis/modality_count_from_cleaned_kg.py")},
        "command": "python3 -m scripts.eval_v2.diagnostics " + " ".join(
            FAILED_MEDIA_LABEL if args.failed_media and a == str(args.failed_media) else a for a in (argv or sys.argv[1:])),
        "inputs": [{"path": rel(p), "sha256": sha256(p)} for p in inputs]
                  + ([{"path": FAILED_MEDIA_LABEL, "sha256": sha256(args.failed_media)}] if args.failed_media else []),
        "outputs": ["diagnostics.json", "README.md"],
        "seeds": {"global": None, "note": "deterministic; no randomness"},
        "machine": "laptop", "gpu": "none", "started": started, "runtime_seconds": round(time.time() - t0, 1),
        "timings_seconds": timings,
        "library_versions": {"python": platform.python_version(), "pyoxigraph": pyoxigraph.__version__,
                             "rdflib": rdflib.__version__},
    }
    (out / "run_manifest.json").write_text(json.dumps(m, indent=2) + "\n")
    print(json.dumps(res, indent=1, ensure_ascii=False, default=str)[:20000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
