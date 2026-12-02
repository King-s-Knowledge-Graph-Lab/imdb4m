"""Section 5 statistics, tiers and modality coverage, the gold evaluation (Table tab:gold) with its error classes, and
the judged soundtrack links that are in the graph. One rdflib parse of the graph serves all of them.

Definitions: ``scripts/analysis/kg_statistics.py`` (Table tab:kg-statistics), ``scripts/v12/kg_stats_v12.py`` (shares,
exact clustering coefficient of the undirected URI-to-URI graph), ``scripts/analysis/modality_count_from_cleaned_kg.py``
(coverage; the seed movies are the movies with ``schema:abstract``, the person tier the IMDb persons with a
``schema:description``), ``scripts/v12/qa_v12.py`` and ``QA/evaluate_qa.py`` (gold), ``scripts/analysis/w6_export.py``
(discrepancies and links in the graph).
"""
from __future__ import annotations

import contextlib
import csv
import gc
import json
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict

import networkx as nx
from rdflib import Literal, URIRef
from rdflib.namespace import RDF

from reproduce.package import GRAPH, Package

S = "http://schema.org/"
OWL_SAMEAS = URIRef("http://www.w3.org/2002/07/owl#sameAs")
PERSON_IRI = re.compile(r"^https://www\.imdb\.com/name/(nm\d+)/$")
TITLE_IRI = re.compile(r"^https://www\.imdb\.com/title/(tt\d+)/$")
MODALITIES = ("text", "images", "videos", "audio")


def load_graph(path: Path):
    from scripts.utils.kg_io import load_kg

    return load_kg(path)


def kg_statistics(g, values: Dict, log) -> None:
    from scripts.analysis import kg_statistics as ks

    with contextlib.redirect_stdout(log):
        basic = ks.compute_basic_rdf_stats(g)
        directed = ks.rdf_to_networkx_directed(g)
        degrees = ks.compute_degree_statistics(directed)
        structural = ks.compute_structural_statistics(directed, degrees)
        undirected = ks.rdf_to_networkx_undirected(g)
        components = ks.compute_connected_components(undirected, g)
        predicates = ks.compute_predicate_analysis(g)
        types = ks.compute_entity_type_analysis(g)
        density = ks.compute_graph_density_metrics(directed, undirected)
    n = basic["num_nodes"]
    total = basic["num_triples"]
    ranked = sorted(predicates["predicate_counts"].values(), reverse=True)
    per_class = {str(c).rsplit("/", 1)[-1]: k for c, k in types["type_counts"].items()}
    k = "tab:kg-statistics/"
    values.update({
        k + "triples": total, k + "nodes": n, k + "predicates": predicates["num_predicates"],
        k + "uri_nodes": basic["num_uri_nodes"], k + "literal_nodes": basic["num_literal_nodes"],
        k + "blank_nodes": basic["num_bnode_nodes"],
        k + "components": components["num_components"], k + "largest_component": components["largest_component_size"],
        k + "density": density["undirected_density"],
        k + "avg_in_degree": degrees["avg_in_degree"], k + "avg_out_degree": degrees["avg_out_degree"],
        k + "max_in_degree": degrees["max_in_degree"], k + "max_out_degree": degrees["max_out_degree"],
        k + "leaf_nodes": structural["num_leaf_nodes"], k + "source_nodes": structural["num_source_nodes"],
        k + "sink_nodes": structural["num_sink_nodes"], k + "hub_nodes": structural["num_hub_nodes"],
        k + "classes": types["num_entity_types"], k + "typed_entities": types["num_typed_entities"],
        k + "multi_typed": types["num_multi_typed"],
    })
    persons = {str(s) for s in g.subjects(RDF.type, URIRef(S + "Person")) if PERSON_IRI.match(str(s))}
    t = "text:sec5/"
    values.update({
        t + "class/PerformanceRole": per_class.get("PerformanceRole"), t + "class/Movie": per_class.get("Movie"),
        t + "class/ImageObject": per_class.get("ImageObject"), t + "class/Person": per_class.get("Person"),
        t + "imdb_persons": len(persons), t + "review_authors": per_class.get("Person", 0) - len(persons),
        t + "blank_node_share": 100 * basic["num_bnode_nodes"] / n,
        t + "top4_predicate_share": 100 * sum(ranked[:4]) / total,
        t + "bottom30_predicate_share": 100 * sum(ranked[-30:]) / total,
        t + "mean_degree": degrees["avg_total_degree"],
        t + "leaf_share": 100 * structural["num_leaf_nodes"] / n,
        t + "sink_share": 100 * structural["num_sink_nodes"] / n,
    })
    del directed, degrees, structural, components
    gc.collect()
    values[t + "clustering_coefficient"] = nx.average_clustering(undirected)
    del undirected
    gc.collect()


def tiers_and_coverage(g, pkg: Package, values: Dict) -> None:
    from scripts.analysis import modality_count_from_cleaned_kg as mc

    movies = {str(s) for s in g.subjects(RDF.type, URIRef(S + "Movie"))}
    seeds = sorted(TITLE_IRI.match(str(s)).group(1) for s in g.subjects(URIRef(S + "abstract"), None)
                   if str(s) in movies and TITLE_IRI.match(str(s)))
    seeds = sorted(set(seeds))
    persons = sorted({PERSON_IRI.match(str(s)).group(1) for s in g.subjects(RDF.type, URIRef(S + "Person"))
                      if PERSON_IRI.match(str(s))
                      and any(isinstance(o, Literal) for o in g.objects(s, URIRef(S + "description")))})
    count = lambda cls: len(set(g.subjects(RDF.type, URIRef(S + cls))))  # noqa: E731
    recordings = set(g.subjects(RDF.type, URIRef(S + "MusicRecording")))
    with_url = {r for r in recordings if (r, URIRef(S + "url"), None) in g}

    spo, ops, types = mc.build_indexes(g)
    movie_rows = []
    for tt in seeds:
        movie_rows.append(dict(zip(MODALITIES, mc.count_modalities(
            mc.entity_uri_variants("https://www.imdb.com/title/", tt), spo, ops, types,
            include_audio=True, include_inverse_actor=False))))
    person_rows = []
    for nm in persons:
        uris = mc.entity_uri_variants("https://www.imdb.com/name/", nm)
        t, i, v, _ = mc.count_modalities(uris, spo, ops, types, include_audio=False, include_inverse_actor=True)
        person_rows.append({"text": t, "images": i, "videos": v, "audio": mc.person_audio_count(uris, spo, types)})
    del spo, ops, types
    gc.collect()

    sameas = load_graph(pkg.path("kg/sameas_mappings_v1.2.ttl"))
    linked = {PERSON_IRI.match(str(s)).group(1) for s in sameas.subjects(OWL_SAMEAS, None) if PERSON_IRI.match(str(s))}
    del sameas

    k = "tab:tiers/"
    values.update({
        k + "seed/entities": len(seeds), k + "person/entities": len(persons),
        k + "person/wikidata_linked": len(set(persons) & linked), k + "context/entities": len(movies) - len(seeds),
        k + "images": count("ImageObject"), k + "videos": count("VideoObject"),
        k + "soundtrack_audio": len(recordings), k + "soundtrack_audio_with_youtube": len(with_url),
        k + "person_audio": count("AudioObject"),
    })
    for label, rows in (("movies", movie_rows), ("persons", person_rows)):
        n = len(rows)
        present = [sum(1 for m in MODALITIES if r[m] > 0) for r in rows]
        c = f"tab:multimodal_coverage/{label}/"
        for m in MODALITIES:
            values[c + f"{m}/coverage"] = 100 * sum(1 for r in rows if r[m] > 0) / n
            values[c + f"{m}/avg"] = sum(r[m] for r in rows) / n
        values[c + "all_four"] = 100 * present.count(4) / n
        values[c + "three"] = 100 * present.count(3) / n
        values[c + "two"] = 100 * present.count(2) / n
        values[c + "text_only"] = 100 * sum(1 for r, p in zip(rows, present) if p == 1 and r["text"] > 0) / n
        tier = "seed" if label == "movies" else "person"
        values[k + f"{tier}/all"] = present.count(4)
        values[k + f"{tier}/all_pct"] = 100 * present.count(4) / n


def gold(g, pkg: Package, values: Dict) -> Dict:
    from QA import evaluate_qa
    from scripts.v12.qa_v12 import qa_answers_kg

    gold_path = pkg.path("gold/QA_gold.json")
    gold_answers = json.loads(gold_path.read_text(encoding="utf-8"))
    pred = qa_answers_kg(g, sorted(gold_answers), "v1.2")
    with tempfile.TemporaryDirectory() as tmp:
        pred_path, out_csv = Path(tmp) / "qa_kg.json", Path(tmp) / "evaluation.csv"
        pred_path.write_text(json.dumps(pred, ensure_ascii=False))
        with contextlib.redirect_stdout(open(Path(tmp) / "log.txt", "w")):
            evaluate_qa.evaluate(pred_path, gold_path, out_csv, threshold=0.8)
        overall = {r["Question"]: r for r in csv.DictReader(open(out_csv, newline="", encoding="utf-8"))}["OVERALL"]
    k = "tab:gold/"
    values.update({
        k + "movies": len(gold_answers), k + "instances": int(overall["Instances"]),
        k + "em": 100 * float(overall["Exact Match Rate"]),
        k + "exact/p": 100 * float(overall["Precision (Exact)"]), k + "exact/r": 100 * float(overall["Recall (Exact)"]),
        k + "exact/f1": 100 * float(overall["F1 (Exact)"]),
        k + "fuzzy/p": 100 * float(overall["Precision (Levenshtein)"]),
        k + "fuzzy/r": 100 * float(overall["Recall (Levenshtein)"]),
        k + "fuzzy/f1": 100 * float(overall["F1 (Levenshtein)"]),
    })

    def answer_set(answers) -> set:
        return {v for v in (evaluate_qa.normalize_value(a).lower() for a in evaluate_qa.flatten_answers(answers) if a)
                if v}

    found = {}
    for tt, questions in gold_answers.items():
        for q, answers in questions.items():
            gs, ps = answer_set(answers), answer_set(pred[tt].get(q, []))
            if gs != ps:
                found[(tt, q)] = (" | ".join(sorted(gs - ps)), " | ".join(sorted(ps - gs)))
    with open(pkg.path("gold/w6/gold_error_classes.csv"), newline="", encoding="utf-8") as fh:
        shipped = {(r["movie_id"], r["question"]): r for r in csv.DictReader(fh)}
    classes = Counter()
    unclassified = 0
    for key, (gold_only, kg_only) in found.items():
        r = shipped.get(key)
        if r is not None and (r["in_gold_not_in_kg"], r["in_kg_not_in_gold"]) == (gold_only, kg_only):
            classes[r["class"]] += 1
        else:
            unclassified += 1
    e = "tab:error-classes/"
    for cls in ("missing in source", "extraction error", "release-date rule", "surface mismatch",
                "gold annotation error"):
        values[e + cls.replace(" ", "_")] = classes[cls]
    values[e + "total"] = len(found)
    values[e + "unclassified"] = unclassified
    values[e + "shipped_rows_not_reproduced"] = len(set(shipped) - set(found))
    return pred


def judged_links_in_graph(g, pkg: Package, values: Dict) -> None:
    with open(pkg.path("gold/w6/soundtrack_links_judgements.csv"), newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    movies = sorted({r["movie_id"] for r in rows})
    q = ("PREFIX schema: <http://schema.org/>\nSELECT ?m ?url WHERE { VALUES ?m { %s } "
         "?m schema:audio ?r . ?r a schema:MusicRecording ; schema:url ?url }"
         % " ".join(f"<https://www.imdb.com/title/{tt}/>" for tt in movies))
    in_graph = {(str(r["m"]).rstrip("/").rsplit("/", 1)[1], str(r["url"])) for r in g.query(q)}
    judged = [r for r in rows if r["adjudicated"] in ("Y", "N")]
    n_in = sum(1 for r in judged if (r["movie_id"], r["url"]) in in_graph)
    values["tab:audio-links/judged_in_graph"] = n_in
    values["tab:audio-links/judged_in_graph_share"] = 100 * n_in / len(judged)


def run(pkg: Package, out_dir: Path, modes: set) -> Dict:
    values: Dict = {}
    g = load_graph(pkg.path(GRAPH))
    with open(out_dir / "kg_statistics.log", "w") as log:
        kg_statistics(g, values, log)
    tiers_and_coverage(g, pkg, values)
    gold(g, pkg, values)
    judged_links_in_graph(g, pkg, values)
    return values
