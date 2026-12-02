#!/usr/bin/env python3
"""W7a-3: write ``void.ttl`` (VoID description of the v1.2 release) and check it.

The graph statistics come from ``results/v12_merge/stats/kg_stats_v1.2.json`` (``void:entities`` = URI nodes +
blank nodes, the strict-VoID convention of the v1.1 file), the linkset size from
``data/kg/v1.2/sameas_mappings_v1.2.ttl``. Dataset IRIs (decision #14): the graph = the repository URL, the
embeddings = the Zenodo version DOI of the v1.2 release (``EMBEDDINGS_DATASET``, from
``release.config.ZENODO_V12_VERSION_DOI``), the sameAs linkset = a fragment of that DOI. The graph and the linkset
are distributed in the Zenodo record, so both ``void:dataDump`` point to it. No e-mail addresses.

    python -m scripts.w7.void_ttl            # write void.ttl, then check it
    python -m scripts.w7.void_ttl --check    # check the committed void.ttl only
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import DCTERMS, OWL, RDF, XSD

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from release.config import ZENODO_V12_URL  # noqa: E402

GRAPH_DATASET = "https://github.com/King-s-Knowledge-Graph-Lab/imdb4m"
EMBEDDINGS_DATASET = ZENODO_V12_URL
SAMEAS_LINKSET = f"{ZENODO_V12_URL}#sameas-wikidata"
GRAPH_DUMP = ZENODO_V12_URL
SAMEAS_DUMP = ZENODO_V12_URL
CREATOR_ORCID = "https://orcid.org/0000-0002-2747-579X"
STATS = REPO / "results/v12_merge/stats/kg_stats_v1.2.json"
SAMEAS = REPO / "data/kg/v1.2/sameas_mappings_v1.2.ttl"
OUT = REPO / "void.ttl"
VOID = Namespace("http://rdfs.org/ns/void#")

TEMPLATE = """\
@prefix void: <http://rdfs.org/ns/void#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix dcterms: <http://purl.org/dc/terms/> .
@prefix foaf: <http://xmlns.com/foaf/0.1/> .
@prefix schema: <http://schema.org/> .

# VoID description of IMDB4M v1.2. Written by scripts/w7/void_ttl.py from the statistics of the
# graph (kg/imdb_kg_v1.2.ttl.gz in the Zenodo record); edit the script, not this file.

<{graph}> a void:Dataset ;
    foaf:homepage <{graph}> ;
    foaf:page <{graph}> ;
    dcterms:title "IMDB4M: A Large-Scale Quad-Modal Knowledge Graph of Movies" ;
    dcterms:description "A comprehensive RDF knowledge graph integrating Text, Images, Video, and Audio modalities for movies. IMDB4M harmonizes symbolic metadata of movies and actors from IMDb, combining 376 fully-annotated seed movies with {movies:,} movies in total after recursive expansion. The dataset uses Schema.org vocabulary for semantic interoperability and follows the 'Linking over Hosting' principle—storing external URIs to legitimate platforms rather than raw media files. The KG is paired with the pre-computed image, video, audio, text, and KG (RotatE) embeddings released on Zenodo through the identifier and file-name convention documented in the README (entity_id, kg_uri, source_url)." ;
    dcterms:creator <{creator}> ;
    dcterms:creator <https://www.jonnybluesman.github.io/> ;
    dcterms:creator <https://elenasimperl.eu/> ;
    dcterms:creator <https://www.albertmeronyo.org/> ;
    dcterms:contributor <https://www.kcl.ac.uk/> ;
    dcterms:contributor <https://www.liverpool.ac.uk/> ;
    dcterms:source <https://www.imdb.com/> ;
    dcterms:source <https://www.wikidata.org/> ;
    dcterms:modified "{modified}"^^xsd:date ;
    dcterms:publisher <https://www.kcl.ac.uk/> ;
    dcterms:license <https://creativecommons.org/licenses/by-nc/4.0/> ;
    dcterms:subject <https://dbpedia.org/resource/Film> ;
    dcterms:subject <https://dbpedia.org/resource/Knowledge_graph> ;
    dcterms:subject <https://dbpedia.org/resource/Linked_data> ;
    dcterms:subject <https://dbpedia.org/resource/Multimodal_learning> ;
    dcterms:subject <https://dbpedia.org/resource/Semantic_Web> ;
    dcterms:subject <https://dbpedia.org/resource/IMDb> ;
    dcterms:feature <http://www.w3.org/ns/formats/Turtle> ;
    void:dataDump <{graph_dump}> ;
    void:exampleResource <https://www.imdb.com/title/tt0120338/> ;
    void:exampleResource <https://www.imdb.com/name/nm0000138/> ;
    void:exampleResource <https://www.imdb.com/video/vi1740686617/> ;
    void:uriRegexPattern "^https://www\\\\.imdb\\\\.com/(title|name|company|video)/.*" ;
    void:vocabulary <http://schema.org/> ;
    void:vocabulary <http://www.w3.org/2002/07/owl#> ;
    void:vocabulary <http://xmlns.com/foaf/0.1/> ;
    void:vocabulary <http://purl.org/dc/terms/> ;
    void:vocabulary <http://www.w3.org/1999/02/22-rdf-syntax-ns#> ;
    void:vocabulary <http://www.w3.org/2000/01/rdf-schema#> ;
    void:vocabulary <http://www.w3.org/2001/XMLSchema#> ;
    void:triples {triples} ;
    void:entities {entities} ;
    void:distinctSubjects {distinct_subjects} ;
    void:distinctObjects {distinct_objects} ;
    void:properties {properties} ;
    void:classes {classes} ;
    void:subset <{sameas}> ;
    void:subset <{embeddings}> ;
    .

# Linkset to Wikidata
<{sameas}> a void:Linkset ;
    dcterms:title "IMDB4M to Wikidata owl:sameAs Links" ;
    dcterms:description "Entity alignments between IMDB4M entities and Wikidata: {sameas_persons:,} person mappings + {sameas_movies:,} movie mappings ({sameas_triples:,} owl:sameAs triples). Distributed in the Zenodo record as kg/sameas_mappings_v1.2.ttl (not merged into the main KG)." ;
    void:target <{graph}> ;
    void:target <https://www.wikidata.org/> ;
    void:linkPredicate owl:sameAs ;
    void:triples {sameas_triples} ;
    void:dataDump <{sameas_dump}> ;
    .

# Pre-computed embeddings (released on Zenodo)
<{embeddings}> a void:Dataset ;
    dcterms:title "IMDB4M Pre-computed Multimodal and KG Embeddings" ;
    dcterms:description "L2-normalised embedding vectors for every released modality plus knowledge-graph embeddings, linked to the KG by entity_id, kg_uri and source_url (identifier and file-name convention in the README): image (openai/clip-vit-large-patch14), video (microsoft/xclip-base-patch32), audio (laion/larger_clap_music_and_speech; movie soundtracks and, in a separate file, the audio of person videos), text (BAAI/bge-large-en-v1.5), and KG (PyKEEN RotatE, full graph and held-out-label variants). Distributed as Parquet (zstd) and HDF5 (gzip-4) with shared row order." ;
    dcterms:isPartOf <{graph}> ;
    dcterms:creator <{creator}> ;
    dcterms:creator <https://www.jonnybluesman.github.io/> ;
    dcterms:creator <https://elenasimperl.eu/> ;
    dcterms:creator <https://www.albertmeronyo.org/> ;
    dcterms:license <https://creativecommons.org/licenses/by-nc/4.0/> ;
    dcterms:modified "{modified}"^^xsd:date ;
    dcterms:format "application/vnd.apache.parquet" ;
    dcterms:format "application/x-hdf5" ;
    void:dataDump <{embeddings}> ;
    .

# Dataset Creators
<{creator}> a foaf:Person ;
    rdfs:label "Ioannis Reklos" ;
    foaf:name "Ioannis Reklos" ;
    .

<https://www.jonnybluesman.github.io/> a foaf:Person ;
    rdfs:label "Jacopo de Berardinis" ;
    foaf:name "Jacopo de Berardinis" ;
    .

<https://elenasimperl.eu/> a foaf:Person ;
    rdfs:label "Elena Simperl" ;
    foaf:name "Elena Simperl" ;
    .

<https://www.albertmeronyo.org/> a foaf:Person ;
    rdfs:label "Albert Meroño-Peñuela" ;
    foaf:name "Albert Meroño-Peñuela" ;
    .

# Affiliated Institutions
<https://www.kcl.ac.uk/> a foaf:Organization ;
    rdfs:label "King's College London" ;
    foaf:name "King's College London" ;
    .

<https://www.liverpool.ac.uk/> a foaf:Organization ;
    rdfs:label "University of Liverpool" ;
    foaf:name "University of Liverpool" ;
    .
"""


def graph_statistics(stats: dict) -> dict:
    raw = stats["kg_statistics_raw"]["basic"]
    return {
        "triples": stats["triples"],
        "entities": stats["nodes"]["num_uri_nodes"] + stats["nodes"]["num_bnode_nodes"],
        "distinct_subjects": raw["num_subjects"],
        "distinct_objects": raw["num_objects"],
        "properties": stats["predicates"]["count"],
        "classes": stats["classes"]["count"],
    }


def sameas_statistics(path: Path) -> dict:
    g = Graph().parse(path, format="turtle")
    subjects = [str(s) for s, _, _ in g.triples((None, OWL.sameAs, None))]
    return {"sameas_triples": len(g), "sameas_persons": sum("/name/" in s for s in subjects),
            "sameas_movies": sum("/title/" in s for s in subjects)}


def expected_values(stats_path: Path = STATS, sameas_path: Path = SAMEAS) -> dict:
    stats = json.loads(stats_path.read_text())
    return {**graph_statistics(stats), **sameas_statistics(sameas_path), "movies": stats["classes"]["per_class"]["Movie"]}


def render(values: dict, modified: str) -> str:
    return TEMPLATE.format(graph=GRAPH_DATASET, embeddings=EMBEDDINGS_DATASET, sameas=SAMEAS_LINKSET,
                           graph_dump=GRAPH_DUMP, sameas_dump=SAMEAS_DUMP, creator=CREATOR_ORCID, modified=modified,
                           **values)


def check(path: Path, values: dict) -> list:
    """Problems with ``path`` (empty if none): it must parse, contain no ``imdb4m.org`` (D18) and no e-mail address,
    use the #14 dataset IRIs and the creator ORCID, point every ``void:dataDump`` to the Zenodo record, and every VoID
    statistic must equal ``values``."""
    text = path.read_text(encoding="utf-8")
    problems = ["imdb4m.org found"] if "imdb4m.org" in text else []
    if "mailto:" in text or re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text):
        problems.append("e-mail address found")
    g = Graph().parse(data=text, format="turtle")
    graph, sameas, emb = URIRef(GRAPH_DATASET), URIRef(SAMEAS_LINKSET), URIRef(EMBEDDINGS_DATASET)
    for s, cls in ((graph, VOID.Dataset), (sameas, VOID.Linkset), (emb, VOID.Dataset)):
        if (s, RDF.type, cls) not in g:
            problems.append(f"{s} is not a {cls}")
    if {o for o in g.objects(graph, VOID.subset)} != {sameas, emb}:
        problems.append("graph dataset subsets are not the linkset and the embeddings")
    dumps = {o for o in g.objects(None, VOID.dataDump)}
    if dumps != {URIRef(ZENODO_V12_URL)}:
        problems.append(f"void:dataDump {sorted(dumps)} != {{{ZENODO_V12_URL}}}")
    if set(g.objects(graph, DCTERMS.creator)) & {URIRef(CREATOR_ORCID)} != {URIRef(CREATOR_ORCID)}:
        problems.append(f"{CREATOR_ORCID} is not a creator")
    expected = {
        (graph, VOID.triples): values["triples"], (graph, VOID.entities): values["entities"],
        (graph, VOID.distinctSubjects): values["distinct_subjects"],
        (graph, VOID.distinctObjects): values["distinct_objects"],
        (graph, VOID.properties): values["properties"], (graph, VOID.classes): values["classes"],
        (sameas, VOID.triples): values["sameas_triples"],
    }
    for (s, p), v in expected.items():
        found = list(g.objects(s, p))
        if found != [Literal(v, datatype=XSD.integer)]:
            problems.append(f"{s} {p}: {found} != {v}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only check --out")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--modified", default=date.today().isoformat())
    args = ap.parse_args(argv)
    values = expected_values()
    if not args.check:
        args.out.write_text(render(values, args.modified), encoding="utf-8")
    problems = check(args.out, values)
    print(json.dumps(values, indent=1))
    print("\n".join(problems) or "CHECKS: PASS")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
