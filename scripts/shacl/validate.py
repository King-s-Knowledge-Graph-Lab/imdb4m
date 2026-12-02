#!/usr/bin/env python3
"""Validate the IMDB4M v1.2 graph and Wikidata mappings against shapes/imdb4m_shapes.ttl.

The data files are only read. Nothing under data/ or any committed result is written.
``person_audio_v1.2.ttl.gz`` is a subset of the main graph and is not validated separately.

    python -m scripts.shacl.validate
    python -m scripts.shacl.validate --out results/shacl/2026-11-09
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.namespace import RDF, SH

REPO = Path(__file__).resolve().parents[2]
KG_GZ = REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz"
MAPPINGS = REPO / "data/kg/v1.2/sameas_mappings_v1.2.ttl"
SHAPES_PATH = REPO / "shapes/imdb4m_shapes.ttl"
LABELS = REPO / "results/w4_person_lift/labels/person_labels.csv"
NS = "https://github.com/King-s-Knowledge-Graph-Lab/imdb4m/shapes#"
KG_SHA256 = "63bba980903353014a9a9471b4d8dfaf878f037dd23ddfacf597ba71907c4001"
KG_TRIPLES = 1_802_289
MAPPING_TRIPLES = 4_660
SCHEMA = "http://schema.org/"

# Expected failing focus nodes. "results" means the handover's number is a result
# count (Movie-isSimilarTo-typed: 351 untyped values). Every other shape expects 0.
EXPECTED: dict[str, int | tuple[str, int]] = {
    "Movie-datePublished-min1": 151,
    "Movie-datePublished-max1": 5577,
    "Movie-name-max1": 133,
    "Movie-isSimilarTo-typed": ("results", 351),
    "SeedMovie-trailer": 3,
    "SeedMovie-contentRating": 6,
    "SeedMovie-audio": 19,
    "SeedMovie-productionBudget": 17,
    "SeedMovie-actorRole": 6,
    "PersonTier-jobTitle": 13,
    "PersonTier-image": 1232,
    "PersonTier-video": 1507,
    "PersonTier-birthDate": 1745,
    "PerformanceRole-characterName-nonempty": 6541,
    "ImageObject-caption-nonempty": 9,
    "VideoObject-description-nonempty": 637,
    "MusicRecording-url-min1": 506,
}

# Graph-level shapes have one sh:targetNode. "Focus nodes checked" is the population
# the query covers; failing nodes are the sh:value IRIs the query returns.
GRAPH_LEVEL = {
    "IdentifierShape": "identifier_nodes",
    "TypingShape": "subjects",
    "SelfLinkShape": "self_links",
    "PersonTier-exclusive": "persons",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def gpu_name() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "none"


def local_name(node) -> str:
    text = str(node)
    return text[len(NS):] if text.startswith(NS) else text


def stable_ref(data: Graph, node) -> str:
    """A label that does not depend on blank-node identifiers."""
    if isinstance(node, URIRef):
        return str(node)
    if isinstance(node, Literal):
        return node.n3()
    if isinstance(node, BNode):
        parts = []
        for pred, obj in data.predicate_objects(node):
            obj_text = "bnode" if isinstance(obj, BNode) else obj.n3()
            parts.append(f"{pred.n3()} {obj_text}")
        digest = hashlib.sha256("\n".join(sorted(parts)).encode()).hexdigest()[:16]
        return "blank:" + digest
    return str(node)


def load_data() -> Graph:
    kg_sha = sha256(KG_GZ)
    if kg_sha != KG_SHA256:
        raise SystemExit(f"graph sha256 is {kg_sha}, expected {KG_SHA256}. Not validating.")
    data = Graph()
    print("loading graph...", flush=True)
    with gzip.open(KG_GZ, "rb") as fh:
        data.parse(fh, format="turtle")
    if len(data) != KG_TRIPLES:
        raise SystemExit(f"graph has {len(data)} triples, expected {KG_TRIPLES}. Not validating.")
    before = len(data)
    data.parse(MAPPINGS, format="turtle")
    added = len(data) - before
    if added != MAPPING_TRIPLES:
        raise SystemExit(f"mappings added {added} triples, expected {MAPPING_TRIPLES}. Not validating.")
    return data


def check_person_tier(data: Graph) -> int:
    import csv as csv_mod

    def nm(iri: str) -> str:
        return iri.rstrip("/").rsplit("/", 1)[-1]

    tier, described = set(), set()
    url = URIRef(SCHEMA + "url")
    description = URIRef(SCHEMA + "description")
    person = URIRef(SCHEMA + "Person")
    for node in data.subjects(RDF.type, person):
        if (node, url, None) in data:
            tier.add(nm(str(node)))
        if (node, description, None) in data:
            described.add(nm(str(node)))
    with LABELS.open(newline="") as fh:
        labels = {row["entity_id"] for row in csv_mod.DictReader(fh)}
    if not (tier == described == labels):
        raise SystemExit(
            "Person tier check failed: "
            f"url {len(tier)}, description {len(described)}, labels {len(labels)}, "
            f"only-url {len(tier - described)}, only-description {len(described - tier)}, "
            f"only-labels {len(labels - tier)}. Not validating."
        )
    return len(tier)


def population(data: Graph) -> dict[str, int]:
    def count(query: str) -> int:
        row = next(iter(data.query(query)))
        return int(row["n"])

    prefixes = "PREFIX schema: <http://schema.org/>\n"
    print("counting populations...", flush=True)
    return {
        "identifier_nodes": count(
            prefixes
            + """
            SELECT (COUNT(DISTINCT ?iri) AS ?n) WHERE {
              {
                { ?iri ?p ?o } UNION { ?s ?p ?iri }
                FILTER(isIRI(?iri) && STRSTARTS(STR(?iri), "https://www.imdb.com/"))
              } UNION { ?m schema:countryOfOrigin ?iri }
            }
            """
        ),
        "subjects": count("SELECT (COUNT(DISTINCT ?s) AS ?n) WHERE { ?s ?p ?o }"),
        "persons": count(prefixes + "SELECT (COUNT(?s) AS ?n) WHERE { ?s a schema:Person }"),
        "self_links": count(
            prefixes
            + """
            SELECT (COUNT(DISTINCT ?s) AS ?n) WHERE {
              { ?s a schema:Movie }
              UNION { ?s a schema:Organization }
              UNION { ?s a schema:Person ; schema:url ?u }
              UNION { ?s a schema:ImageObject . FILTER(isIRI(?s) && STRSTARTS(STR(?s), "https://m.media-amazon.com/")) }
              UNION { ?s a schema:VideoObject }
            }
            """
        ),
    }


def focus_nodes(data: Graph, shapes: Graph, shape: URIRef) -> set:
    nodes: set = set()
    for cls in shapes.objects(shape, SH.targetClass):
        nodes.update(data.subjects(RDF.type, cls))
    for pred in shapes.objects(shape, SH.targetSubjectsOf):
        nodes.update(subj for subj, _obj in data.subject_objects(pred))
    nodes.update(shapes.objects(shape, SH.targetNode))
    preamble = (
        "PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>\n"
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
        "PREFIX owl: <http://www.w3.org/2002/07/owl#>\n"
    )
    for target in shapes.objects(shape, SH.target):
        select = shapes.value(target, SH.select)
        if select is None:
            continue
        for row in data.query(preamble + str(select)):
            nodes.add(row["this"])
    return nodes


def evaluated_shapes(shapes: Graph) -> list[tuple[URIRef, URIRef | None]]:
    """(shape, parent or None) for every targeted node shape and its property shapes."""
    targeted = []
    for shape in shapes.subjects(RDF.type, SH.NodeShape):
        has_target = any(
            shapes.value(shape, pred) is not None
            for pred in (SH.targetClass, SH.targetSubjectsOf, SH.targetNode, SH.target)
        )
        if has_target:
            targeted.append(shape)
    rows = []
    for shape in targeted:
        rows.append((shape, None))
        for prop in shapes.objects(shape, SH.property):
            if (prop, RDF.type, SH.PropertyShape) in shapes:
                rows.append((prop, shape))
    return rows


def severity_of(shapes: Graph, shape: URIRef) -> URIRef:
    value = shapes.value(shape, SH.severity)
    return value if isinstance(value, URIRef) else SH.Violation


def expected_for(name: str) -> tuple[str, int]:
    spec = EXPECTED.get(name, 0)
    if isinstance(spec, tuple):
        return spec
    return ("failing", spec)


def summarise(data: Graph, shapes: Graph, report: Graph, pops: dict[str, int]):
    by_shape: dict[URIRef, list] = {}
    for result in report.subjects(RDF.type, SH.ValidationResult):
        source = report.value(result, SH.sourceShape)
        by_shape.setdefault(source, []).append(result)

    rows = []
    for shape, parent in sorted(evaluated_shapes(shapes), key=lambda item: str(item[0])):
        name = local_name(shape)
        severity = severity_of(shapes, shape)
        if name in GRAPH_LEVEL:
            checked = pops[GRAPH_LEVEL[name]]
            values = []
            for result in by_shape.get(shape, []):
                node = report.value(result, SH.value) or report.value(result, SH.focusNode)
                values.append(node)
            failing_nodes = {stable_ref(data, node) for node in values if node is not None}
            examples_source = failing_nodes
        else:
            checked = len(focus_nodes(data, shapes, parent or shape))
            failing_nodes = set()
            for result in by_shape.get(shape, []):
                focus = report.value(result, SH.focusNode)
                if focus is not None:
                    failing_nodes.add(focus)
            examples_source = {stable_ref(data, node) for node in failing_nodes}
        n_results = len(by_shape.get(shape, []))
        n_failing = len(failing_nodes)
        kind, expected = expected_for(name)
        if severity == SH.Violation:
            ok = n_failing == 0 and n_results == 0
        else:
            actual = n_results if kind == "results" else n_failing
            ok = actual == expected
        rows.append(
            {
                "shape_iri": str(shape),
                "severity": "Violation" if severity == SH.Violation else "Warning",
                "focus_nodes_checked": checked,
                "focus_nodes_failing": n_failing,
                "results": n_results,
                "expected": expected,
                "match": "yes" if ok else "no",
                "examples": " ; ".join(sorted(examples_source)[:5]),
            }
        )
    return rows


def write_readme(path: Path, rows: list[dict], meta: dict) -> None:
    violations = [row for row in rows if row["severity"] == "Violation"]
    warnings = [row for row in rows if row["severity"] == "Warning"]
    v_ok = all(row["match"] == "yes" and row["focus_nodes_failing"] == 0 and row["results"] == 0 for row in violations)
    w_ok = all(row["match"] == "yes" for row in warnings)
    lines = [
        "# SHACL validation of the IMDB4M v1.2 release graph",
        "",
        f"Command: `{meta['command']}`",
        f"Code: `{meta['git_commit']}`",
        f"Started: {meta['started']}",
        f"Runtime: {meta['runtime_seconds']} s",
        f"Peak memory: {meta['peak_memory_mb']} MB",
        f"Python {meta['library_versions']['python']}, "
        f"rdflib {meta['library_versions']['rdflib']}, "
        f"pySHACL {meta['library_versions']['pyshacl']}",
        "",
        "Inputs (read only; the graph and the mappings were not modified):",
        "",
        f"- `data/kg/v1.2/imdb_kg_v1.2.ttl.gz` sha256 `{meta['kg_sha256']}` "
        f"({KG_TRIPLES:,} triples)",
        f"- `data/kg/v1.2/sameas_mappings_v1.2.ttl` sha256 `{meta['mappings_sha256']}` "
        f"({MAPPING_TRIPLES:,} triples, loaded into the same data graph)",
        f"- `shapes/imdb4m_shapes.ttl` sha256 `{meta['shapes_sha256']}`",
        "",
        "`data/kg/v1.2/person_audio_v1.2.ttl.gz` (10,827 triples) is a subset of the main graph, "
        "so it has no separate run.",
        "",
        f"Person tier check: subjects of `schema:url` among persons = subjects of `schema:description` "
        f"among persons = `results/w4_person_lift/labels/person_labels.csv` = {meta['person_tier']:,}.",
        "",
        "One pySHACL run (`inference=none`, `advanced=True`, `abort_on_first=False`, `allow_warnings=True`) "
        "over the whole shapes graph. Graph-level SPARQL shapes (Identifier, Typing, Self-link, "
        "person-tier property scope) use a single target node and one query; their focus-node count is "
        "the population that query covers.",
        "",
        "For `Movie-isSimilarTo-typed` the expected value 351 is a result count (untyped similar-title values). "
        "Every other expected value is a failing-focus-node count.",
        "",
        f"Violations: {'all pass' if v_ok else 'FAILURES — see the rows with match no'}.",
        f"Warnings: {'all match the expected counts' if w_ok else 'COUNTS DIFFER — see the rows with match no'}.",
        "",
        "No shape was corrected. No data defect was found." if v_ok and w_ok else
        "Rows with match no are listed below; the graph was not changed.",
        "",
        "| Shape | Severity | Checked | Failing | Results | Expected | Match |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{local_name(URIRef(row['shape_iri']))}` | {row['severity']} | "
            f"{row['focus_nodes_checked']} | {row['focus_nodes_failing']} | {row['results']} | "
            f"{row['expected']} | {row['match']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=None, help="output directory (default results/shacl/<today>)")
    parser.add_argument("--only", default="", help="comma-separated shape local names to run, for a grouped rerun")
    args = parser.parse_args(argv)
    started = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    t0 = time.perf_counter()
    out = args.out or (REPO / "results/shacl" / datetime.now().astimezone().date().isoformat())
    if not out.is_absolute():
        out = REPO / out

    data = load_data()
    tier = check_person_tier(data)
    shapes = Graph()
    shapes.parse(SHAPES_PATH, format="turtle")
    pops = population(data)

    from pyshacl import validate

    only = {part.strip() for part in args.only.split(",") if part.strip()}
    use_shapes = None
    if only:
        use_shapes = [URIRef(NS + name) for name in sorted(only)]
    print(f"validating {len(data):,} triples...", flush=True)
    conforms, report, _text = validate(
        data,
        shacl_graph=shapes,
        inference="none",
        advanced=True,
        abort_on_first=False,
        allow_warnings=True,
        inplace=True,
        use_shapes=use_shapes,
    )
    rows = summarise(data, shapes, report, pops)
    if only:
        rows = [row for row in rows if local_name(URIRef(row["shape_iri"])) in only or any(
            local_name(URIRef(row["shape_iri"])).startswith(name) for name in only
        )]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["shape_iri", "severity", "focus_nodes_checked", "focus_nodes_failing",
                        "results", "expected", "match", "examples"],
        )
        writer.writeheader()
        writer.writerows(rows)
    turtle = report.serialize(format="turtle")
    with gzip.open(out / "report.ttl.gz", "wt", encoding="utf-8") as fh:
        fh.write(turtle)
    runtime = round(time.perf_counter() - t0, 1)
    peak_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    command = "python -m scripts.shacl.validate" + (f" --out {args.out}" if args.out else "")
    meta = {
        "command": command,
        "git_commit": git_commit(),
        "started": started,
        "runtime_seconds": runtime,
        "peak_memory_mb": peak_mb,
        "library_versions": {
            "python": platform.python_version(),
            "rdflib": __import__("rdflib").__version__,
            "pyshacl": __import__("pyshacl").__version__,
        },
        "kg_sha256": KG_SHA256,
        "mappings_sha256": sha256(MAPPINGS),
        "shapes_sha256": sha256(SHAPES_PATH),
        "person_tier": tier,
    }
    write_readme(out / "README.md", rows, meta)
    manifest = {
        "task": "shacl-validation",
        "git_commit": meta["git_commit"],
        "command": command,
        "inputs": [
            {"path": "data/kg/v1.2/imdb_kg_v1.2.ttl.gz", "sha256": meta["kg_sha256"]},
            {"path": "data/kg/v1.2/sameas_mappings_v1.2.ttl", "sha256": meta["mappings_sha256"]},
            {"path": "shapes/imdb4m_shapes.ttl", "sha256": meta["shapes_sha256"]},
            {"path": "results/w4_person_lift/labels/person_labels.csv", "sha256": sha256(LABELS)},
        ],
        "seeds": {"global": 0},
        "machine": "laptop",
        "gpu": gpu_name(),
        "started": started,
        "runtime_seconds": runtime,
        "library_versions": meta["library_versions"],
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    bad = [row for row in rows if row["match"] == "no"]
    print(f"wrote {out}")
    print(f"conforms={conforms} shapes={len(rows)} mismatches={len(bad)} runtime={runtime}s peak={peak_mb}MB")
    for row in bad:
        print(f"  {row['severity']} {local_name(URIRef(row['shape_iri']))}: "
              f"failing={row['focus_nodes_failing']} results={row['results']} expected={row['expected']}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
