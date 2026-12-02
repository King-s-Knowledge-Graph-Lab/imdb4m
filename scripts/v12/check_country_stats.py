#!/usr/bin/env python3
"""Country rename, Section 3.3: compare the recomputed Step 3 statistics with those of the old graph.

Every value of results/v12_merge/stats/kg_stats_v1.2.json must equal the one at --base, except the
namespace and host counts and the clustering coefficients. The sampled coefficient draws its seeded
sample from the sorted URI node list, in which the 27 renamed IRIs move; the check draws it again from
the renamed graph with the nodes sorted under their old labels and requires the old value exactly. The
exact coefficient may differ only by floating-point summation order (relative 1e-12).

    python -m scripts.v12.check_country_stats --kg data/kg/v1.2/imdb_kg_v1.2.ttl
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import networkx as nx

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.analysis import kg_statistics as ks  # noqa: E402
from scripts.v12.build_kg_v12 import git_commit  # noqa: E402
from scripts.v12.kg_stats_v12 import SAMPLE_SIZE  # noqa: E402
from scripts.v12.rename_countries import load_mapping, update_checks  # noqa: E402

STATS = "results/v12_merge/stats/kg_stats_v1.2.json"
MAY_CHANGE = ("namespace", "host")
CLUSTERING = ("/uri_graph/clustering/sampled", "/uri_graph/clustering/exact")


def differences(old, new, path: str = "") -> list:
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for key in sorted(set(old) | set(new), key=str):
            out += differences(old.get(key, "<absent>"), new.get(key, "<absent>"), f"{path}/{key}")
        return out
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        return [d for i, (a, b) in enumerate(zip(old, new)) for d in differences(a, b, f"{path}[{i}]")]
    return [] if old == new else [{"path": path, "old": old, "new": new}]


def sampled_clustering(graph: nx.Graph, key, seed: int) -> float:
    nodes = sorted(graph.nodes(), key=key)
    return nx.average_clustering(graph.subgraph(random.Random(seed).sample(nodes, min(SAMPLE_SIZE, len(nodes)))))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", type=Path, default=REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl")
    ap.add_argument("--base", default="083536f", help="commit whose stats were computed on the old graph")
    ap.add_argument("--mapping", type=Path, default=REPO / "results/country_rename/mapping.csv")
    ap.add_argument("--checks", type=Path, default=REPO / "results/country_rename/checks.json")
    args = ap.parse_args(argv)
    t0 = time.time()

    old = json.loads(subprocess.check_output(["git", "show", f"{args.base}:{STATS}"], cwd=REPO))
    new = json.loads((REPO / STATS).read_text())
    seed = json.loads((REPO / "results/v12_merge/stats/run_manifest_kg_stats_v1.2.json").read_text())["seeds"]["clustering_sample"]
    diffs = [d for d in differences(old, new) if not d["path"].endswith("_seconds")]
    allowed = [d for d in diffs if any(word in d["path"].lower() for word in MAY_CHANGE)]
    clustering = {d["path"]: d for d in diffs if d["path"] in CLUSTERING}
    other = [d for d in diffs if d not in allowed and d["path"] not in CLUSTERING]

    new_to_old = {str(n): str(o) for o, n in load_mapping(args.mapping).items()}
    with contextlib.redirect_stdout(io.StringIO()):
        graph = ks.rdf_to_networkx_undirected(ks.load_single_ttl(args.kg))
    sampled_new_sort = sampled_clustering(graph, str, seed)
    sampled_old_sort = sampled_clustering(graph, lambda n: new_to_old.get(str(n), str(n)), seed)
    exact_old = old["uri_graph"]["clustering"]["exact"]
    exact_new = new["uri_graph"]["clustering"]["exact"]

    checks = {
        "no_other_value_changed": not other,
        "renamed_nodes_in_uri_graph": sum(1 for n in graph.nodes() if str(n) in new_to_old),
        "sampled_recomputed_equals_new_label_sort": sampled_new_sort == new["uri_graph"]["clustering"]["sampled"],
        "sampled_with_old_label_sort_equals_old_value": sampled_old_sort == old["uri_graph"]["clustering"]["sampled"],
        "exact_relative_difference": abs(exact_new - exact_old) / exact_old,
    }
    checks["exact_equal_up_to_summation_order"] = checks["exact_relative_difference"] < 1e-12
    ok = (checks["no_other_value_changed"] and checks["renamed_nodes_in_uri_graph"] == len(new_to_old)
          and checks["sampled_recomputed_equals_new_label_sort"]
          and checks["sampled_with_old_label_sort_equals_old_value"] and checks["exact_equal_up_to_summation_order"])
    update_checks(args.checks, "stats", {
        "stats": STATS,
        "base": args.base,
        "seed": seed,
        "changed": diffs,
        "namespace_or_host_changes": len(allowed),
        "other_changes": other,
        "sampled_clustering": {"new_label_sort": sampled_new_sort, "old_label_sort": sampled_old_sort},
        "checks": checks,
        "ok": ok,
        "git_commit": git_commit(),
        "runtime_seconds": round(time.time() - t0, 1),
    })
    print(json.dumps(checks, indent=2))
    print("STATS:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
