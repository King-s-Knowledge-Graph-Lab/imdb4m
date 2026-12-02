#!/usr/bin/env python3
"""Compare the triples of two Turtle files, independent of blank-node labels.

Workstation check before Step 5 of the v1.2 merge: does `data/kg/imdb_kg_cleaned.pruned.ttl` (the RotatE v1.1
training input) contain the same triples as the released `KG/imdb_kg_cleaned.ttl`?

Blank nodes are replaced by a hash of their content (outgoing predicates and objects, recursively; the KG has no
blank-node cycles), and the two files are compared as multisets of the resulting triples. Exit code 0 if they are
equal, 1 if they differ.

    python -m scripts.v12.compare_kg_triples data/kg/imdb_kg_cleaned.pruned.ttl KG/imdb_kg_cleaned.ttl \
        --out results/v12_merge/pruned_vs_released.txt
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

from rdflib import BNode, Graph


def canonical_triples(path: Path) -> Counter:
    g = Graph()
    g.parse(str(path), format="turtle")
    out_edges = defaultdict(list)
    for s, p, o in g:
        if isinstance(s, BNode):
            out_edges[s].append((p, o))
    labels: dict = {}

    def label(b: BNode, stack: frozenset = frozenset()) -> str:
        if b in labels:
            return labels[b]
        if b in stack:
            raise ValueError(f"blank-node cycle through {b}")
        parts = sorted(f"{p.n3()} {label(o, stack | {b}) if isinstance(o, BNode) else o.n3()}"
                       for p, o in out_edges.get(b, ()))
        labels[b] = "_:h" + hashlib.sha1("\n".join(parts).encode("utf-8")).hexdigest()[:20]
        return labels[b]

    sys.setrecursionlimit(10000)
    return Counter(
        f"{label(s) if isinstance(s, BNode) else s.n3()} {p.n3()} {label(o) if isinstance(o, BNode) else o.n3()}"
        for s, p, o in g
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--examples", type=int, default=20)
    args = ap.parse_args(argv)

    a, b = canonical_triples(args.a), canonical_triples(args.b)
    only_a, only_b = a - b, b - a
    pred = lambda t: t.split(" ", 2)[1]  # noqa: E731
    lines = [
        f"A: {args.a}  ({sum(a.values()):,} triples, {len(a):,} distinct after blank-node canonicalisation)",
        f"B: {args.b}  ({sum(b.values()):,} triples, {len(b):,} distinct after blank-node canonicalisation)",
        f"only in A: {sum(only_a.values()):,}",
        f"only in B: {sum(only_b.values()):,}",
        f"RESULT: {'IDENTICAL' if not only_a and not only_b else 'DIFFERENT'}",
    ]
    for name, diff in (("A", only_a), ("B", only_b)):
        if diff:
            by_pred = Counter()
            for t, n in diff.items():
                by_pred[pred(t)] += n
            lines.append(f"\nonly in {name}, by predicate:")
            lines += [f"  {n:>8,}  {p}" for p, n in by_pred.most_common()]
            lines.append(f"only in {name}, first {args.examples} (sorted):")
            lines += [f"  {t}" for t in sorted(diff)[: args.examples]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:5]))
    return 0 if not only_a and not only_b else 1


if __name__ == "__main__":
    sys.exit(main())
