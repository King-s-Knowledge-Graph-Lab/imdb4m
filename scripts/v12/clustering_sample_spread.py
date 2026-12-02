#!/usr/bin/env python3
"""Spread of the sampled clustering coefficient of kg_statistics.py over many seeds.

kg_statistics.py estimates the clustering coefficient as average_clustering of the subgraph induced by
10,000 URI nodes drawn without a seed. This repeats that estimate for seeds 0..N-1 so a published value
can be placed in its sampling distribution.

    python -m scripts.v12.clustering_sample_spread --kg KG/imdb_kg_cleaned.ttl --label v1.1
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import networkx as nx
from rdflib import Graph, URIRef

REPO = Path(__file__).resolve().parents[2]
SAMPLE_SIZE = 10000


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--out-dir", type=Path, default=REPO / "results/v12_merge/stats")
    args = ap.parse_args(argv)

    t0 = time.time()
    g = Graph()
    g.parse(str(args.kg), format="turtle")
    und = nx.Graph()
    for s, _, o in g:
        if isinstance(s, URIRef) and isinstance(o, URIRef):
            und.add_edge(str(s), str(o))
    del g
    nodes = sorted(und.nodes())
    values = []
    for seed in range(args.seeds):
        sample = random.Random(seed).sample(nodes, min(SAMPLE_SIZE, len(nodes)))
        values.append(nx.average_clustering(und.subgraph(sample)))
    ranked = sorted(values)
    out = {
        "label": args.label,
        "kg": str(args.kg.resolve().relative_to(REPO)) if args.kg.resolve().is_relative_to(REPO) else str(args.kg),
        "uri_graph_nodes": und.number_of_nodes(),
        "uri_graph_edges": und.number_of_edges(),
        "sample_size": SAMPLE_SIZE,
        "seeds": f"0..{args.seeds - 1} (random.Random(seed).sample over the sorted node list)",
        "min": ranked[0],
        "p05": ranked[int(0.05 * len(ranked))],
        "median": statistics.median(ranked),
        "mean": statistics.fmean(ranked),
        "p95": ranked[int(0.95 * len(ranked)) - 1],
        "max": ranked[-1],
        "values": values,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    path = args.out_dir / f"clustering_sample_spread_{args.label}.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "values"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
