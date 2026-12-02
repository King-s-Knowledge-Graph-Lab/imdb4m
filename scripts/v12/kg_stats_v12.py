#!/usr/bin/env python3
"""Step 3 of the v1.2 merge: graph statistics with the definitions of scripts/analysis/kg_statistics.py.

Runs the unchanged kg_statistics.py functions on one KG file and adds what the handover asks for on top:
the share of the top-4 and bottom-30 predicates, a seeded version of the sampled clustering coefficient,
the exact networkx.average_clustering of the undirected URI-to-URI graph, and the number of distinct
IMDb movies, persons, videos and organisations. The full kg_statistics.py console output goes to a log file.

    python -m scripts.v12.kg_stats_v12 --kg KG/imdb_kg_cleaned.ttl --label v1.1
    python -m scripts.v12.kg_stats_v12 --kg data/kg/v1.2/imdb_kg_v1.2.ttl --label v1.2
"""
from __future__ import annotations

import argparse
import contextlib
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import rdflib
from rdflib import RDF, URIRef

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.analysis import kg_statistics as ks  # noqa: E402
from scripts.utils.imdb_iri import imdb_id_from_iri  # noqa: E402
from scripts.v12.build_kg_v12 import git_commit, sha256  # noqa: E402

SCHEMA = "http://schema.org/"
DISTINCT_ID_CLASSES = {
    "movies": ("Movie", "tt"),
    "persons": ("Person", "nm"),
    "videos": ("VideoObject", "vi"),
    "organisations": ("Organization", "co"),
}
SAMPLE_SIZE = 10000


def rel(path: Path) -> str:
    path = path.resolve()
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def short(iri: str) -> str:
    return iri.rsplit("/", 1)[-1].rsplit("#", 1)[-1]


def distinct_imdb_ids(g: rdflib.Graph) -> dict:
    out = {}
    for key, (cls, prefix) in DISTINCT_ID_CLASSES.items():
        ids, typed_iris = set(), set()
        for s in g.subjects(RDF.type, URIRef(SCHEMA + cls)):
            if not isinstance(s, URIRef):
                continue
            imdb_id = imdb_id_from_iri(str(s))
            if imdb_id and imdb_id.startswith(prefix):
                ids.add(imdb_id)
                typed_iris.add(str(s))
        out[key] = {"class": f"schema:{cls}", "distinct_ids": len(ids), "typed_iris": len(typed_iris)}
    return out


def predicate_shares(predicate_counts: dict, total: int) -> dict:
    ranked = sorted(predicate_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return {
        "top4": [{"predicate": short(p), "count": c} for p, c in ranked[:4]],
        "top4_share_pct": 100 * sum(c for _, c in ranked[:4]) / total,
        "bottom30": [{"predicate": short(p), "count": c} for p, c in ranked[-30:]],
        "bottom30_share_pct": 100 * sum(c for _, c in ranked[-30:]) / total,
        "all": [{"predicate": short(p), "iri": p, "count": c, "share_pct": 100 * c / total} for p, c in ranked],
    }


def clustering(nx_undirected: nx.Graph, seed: int) -> dict:
    nodes = sorted(nx_undirected.nodes())
    sample = random.Random(seed).sample(nodes, min(SAMPLE_SIZE, len(nodes)))
    t = time.time()
    sampled = nx.average_clustering(nx_undirected.subgraph(sample))
    t_sampled = time.time() - t
    t = time.time()
    exact = nx.average_clustering(nx_undirected)
    t_exact = time.time() - t
    return {
        "sampled": sampled,
        "sampled_definition": f"average_clustering of the subgraph induced by {SAMPLE_SIZE:,} nodes drawn with "
                              f"random.Random({seed}).sample from the sorted URI node list (kg_statistics.py draws "
                              "them unseeded)",
        "sampled_seconds": round(t_sampled, 1),
        "exact": exact,
        "exact_definition": "networkx.average_clustering over all nodes of the undirected URI-to-URI graph",
        "exact_seconds": round(t_exact, 1),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", type=Path, required=True)
    ap.add_argument("--label", required=True, help="e.g. v1.1 or v1.2; names the output files")
    ap.add_argument("--out-dir", type=Path, default=REPO / "results/v12_merge/stats")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    log_path = args.out_dir / f"kg_statistics_{args.label}.log"
    with open(log_path, "w") as log, contextlib.redirect_stdout(log):
        g = ks.load_single_ttl(args.kg)
        nx_directed = ks.rdf_to_networkx_directed(g)
        nx_undirected = ks.rdf_to_networkx_undirected(g)
        stats = {"basic": ks.compute_basic_rdf_stats(g)}
        stats["degrees"] = ks.compute_degree_statistics(nx_directed)
        stats["structural"] = ks.compute_structural_statistics(nx_directed, stats["degrees"])
        stats["components"] = ks.compute_connected_components(nx_undirected, g)
        stats["predicates"] = ks.compute_predicate_analysis(g)
        stats["entity_types"] = ks.compute_entity_type_analysis(g)
        stats["density"] = ks.compute_graph_density_metrics(nx_directed, nx_undirected)
        stats["corner_cases"] = ks.detect_corner_cases(g, nx_directed, stats["degrees"])
        ks.generate_summary_report(stats)

    total = stats["basic"]["num_triples"]
    total_degrees = stats["degrees"]["total_degrees"]
    hub_threshold = sorted(total_degrees.values(), reverse=True)[len(total_degrees) // 100]
    clus = clustering(nx_undirected, args.seed)
    for key in ("in_degrees", "out_degrees", "total_degrees"):
        stats["degrees"].pop(key)
    for key in ("leaf_nodes", "source_nodes", "sink_nodes", "hub_nodes"):
        stats["structural"].pop(key)
    stats["components"]["component_sizes"] = stats["components"]["component_sizes"][:20]
    stats["density"].pop("avg_clustering")

    result = {
        "label": args.label,
        "kg": rel(args.kg),
        "triples": total,
        "nodes": {k: stats["basic"][k] for k in ("num_nodes", "num_uri_nodes", "num_literal_nodes", "num_bnode_nodes")},
        "predicates": {"count": stats["predicates"]["num_predicates"], **predicate_shares(stats["predicates"]["predicate_counts"], total)},
        "classes": {
            "count": stats["entity_types"]["num_entity_types"],
            "typed_entities": stats["entity_types"]["num_typed_entities"],
            "multi_typed": stats["entity_types"]["num_multi_typed"],
            "per_class": {short(c): n for c, n in sorted(stats["entity_types"]["type_counts"].items(), key=lambda kv: (-kv[1], kv[0]))},
        },
        "directed_graph": {
            "nodes": stats["density"]["directed_nodes"],
            "edges": stats["density"]["directed_edges"],
            "avg_in_degree": stats["degrees"]["avg_in_degree"],
            "avg_out_degree": stats["degrees"]["avg_out_degree"],
            "mean_total_degree": stats["degrees"]["avg_total_degree"],
            "max_in_degree": stats["degrees"]["max_in_degree"],
            "max_out_degree": stats["degrees"]["max_out_degree"],
            "leaf_nodes": stats["structural"]["num_leaf_nodes"],
            "source_nodes": stats["structural"]["num_source_nodes"],
            "sink_nodes": stats["structural"]["num_sink_nodes"],
            "hub_nodes_top1pct": stats["structural"]["num_hub_nodes"],
            "hub_degree_threshold": hub_threshold,
        },
        "uri_graph": {
            "nodes": stats["density"]["undirected_nodes"],
            "edges": stats["density"]["undirected_edges"],
            "components": stats["components"]["num_components"],
            "largest_component": stats["components"]["largest_component_size"],
            "density": stats["density"]["undirected_density"],
            "clustering": clus,
        },
        "distinct_imdb_entities": distinct_imdb_ids(g),
        "kg_statistics_raw": stats,
    }
    (args.out_dir / f"kg_stats_{args.label}.json").write_text(json.dumps(result, indent=2, default=str) + "\n")

    manifest = {
        "task": f"v12-merge step 3: graph statistics ({args.label})",
        "git_commit": git_commit(),
        "command": "python -m scripts.v12.kg_stats_v12 " + " ".join(argv if argv is not None else sys.argv[1:]),
        "inputs": [{"path": rel(args.kg), "sha256": sha256(args.kg)}],
        "outputs": [rel(args.out_dir / f"kg_stats_{args.label}.json"), rel(log_path)],
        "seeds": {"clustering_sample": args.seed},
        "machine": "laptop",
        "gpu": "none",
        "started": started,
        "runtime_seconds": round(time.time() - t0, 1),
        "library_versions": {"python": platform.python_version(), "rdflib": rdflib.__version__, "networkx": nx.__version__},
    }
    (args.out_dir / f"run_manifest_kg_stats_{args.label}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("triples", "nodes", "directed_graph", "uri_graph", "distinct_imdb_entities")}, indent=1))
    print(f"top4 {result['predicates']['top4_share_pct']:.2f}%  bottom30 {result['predicates']['bottom30_share_pct']:.2f}%  "
          f"predicates {result['predicates']['count']}  classes {result['classes']['count']}  {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
