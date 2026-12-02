"""Section 6 values recomputed from the human judgements in ``gold/w6/`` (definitions of
``scripts/analysis/w6_export.py`` and ``scripts/w2/listening_summary.py``) and the shape counts of
``shapes/imdb4m_shapes.ttl``. The judged links that are in the graph come from the graph step.
"""
from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

from reproduce.package import Package

CLIP_CATEGORIES = ("own_voice", "other_speech", "music_only", "no_usable_audio")
LINK_CATEGORIES = ("different track", "cover version", "fan upload", "other")
Z95 = 1.959963984540054


def read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def cohen(pairs: List[Tuple[str, str]]) -> Dict:
    n = len(pairs)
    agree = sum(a == b for a, b in pairs)
    c1, c2 = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(c1[k] * c2[k] for k in set(c1) | set(c2)) / n ** 2
    po = agree / n
    return {"n": n, "raw": agree, "kappa": (po - pe) / (1 - pe)}


def wilson(k: int, n: int, z: float = Z95) -> Tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def shape_counts(path: Path) -> Dict:
    from rdflib import Graph
    from rdflib.namespace import RDF, SH

    g = Graph().parse(path, format="turtle")
    nodes = set(g.subjects(RDF.type, SH.NodeShape))
    props = set(g.subjects(RDF.type, SH.PropertyShape))
    held = {p for s in nodes for p in g.objects(s, SH.property)} & props
    warn = sum(1 for p in held if g.value(p, SH.severity) == SH.Warning)
    return {"node_shapes": len(nodes), "property_shapes": len(held), "violation_property_shapes": len(held) - warn,
            "warning_property_shapes": warn}


def run(pkg: Package, out_dir: Path, modes: set) -> Dict:
    values: Dict = {}
    links = read_csv(pkg.path("gold/w6/soundtrack_links_judgements.csv"))
    pairs = [(r["annotator1"], r["annotator2"]) for r in links
             if r["in_agreement_sample"] == "y" and r["annotator2"] in ("Y", "N")]
    c = cohen(pairs)
    values.update({"text:sec6/links_kappa": c["kappa"], "text:sec6/links_raw_agreement": c["raw"],
                   "text:sec6/links_agreement_n": c["n"], "tab:audio-links/kappa": c["kappa"]})
    judged = [r for r in links if r["adjudicated"] in ("Y", "N")]
    correct = sum(1 for r in judged if r["adjudicated"] == "Y")
    fallback = [r for r in judged if r["fallback"] == "y"]
    with_link = sum(1 for r in links if r["url"])
    k = "tab:audio-links/"
    values.update({
        k + "tracks": len(links), k + "rows_with_link": with_link, k + "rows_with_link_share": 100 * with_link / len(links),
        k + "without_link": len(links) - with_link, k + "without_link_share": 100 * (len(links) - with_link) / len(links),
        k + "judged": len(judged),
        k + "correct": correct, k + "correct_share": 100 * correct / len(judged),
        k + "incorrect": len(judged) - correct, k + "incorrect_share": 100 * (len(judged) - correct) / len(judged),
        k + "fallback": len(fallback), k + "fallback_share": 100 * len(fallback) / len(judged),
        k + "fallback_correct": sum(1 for r in fallback if r["adjudicated"] == "Y"),
    })
    for cat in LINK_CATEGORIES:
        values[k + "category/" + cat.replace(" ", "_")] = sum(1 for r in judged if r["category"] == cat)

    clips = read_csv(pkg.path("gold/w6/person_audio_listening.csv"))
    c = cohen([(r["annotator1"], r["annotator2"]) for r in clips])
    values.update({"text:sec6/clips_kappa": c["kappa"], "text:sec6/clips_raw_agreement": c["raw"],
                   "text:sec6/clips_agreement_n": c["n"]})
    n = len(clips)
    counts = Counter(r["annotator1"] for r in clips)
    k = "tab:person-audio/"
    values[k + "total"] = n
    for cat in CLIP_CATEGORIES:
        lo, hi = wilson(counts[cat], n)
        values.update({k + f"{cat}/clips": counts[cat], k + f"{cat}/share": 100 * counts[cat] / n,
                       k + f"{cat}/ci_lo": 100 * lo, k + f"{cat}/ci_hi": 100 * hi})

    facts = read_csv(pkg.path("gold/w6/context_tier_facts.csv"))
    k = "text:sec6/context/"
    for fact in ("title", "release date", "cast role"):
        rows = [r for r in facts if r["fact_type"] == fact]
        values[k + fact.replace(" ", "_") + "/facts"] = len(rows)
        values[k + fact.replace(" ", "_") + "/correct"] = sum(1 for r in rows if r["judgement"] == "Correct")
    values[k + "movies"] = len({r["movie_id"] for r in facts})
    values[k + "not_feature_films"] = sum(1 for r in facts if r["fact_type"] == "title type"
                                          and r["judgement"] == "Incorrect")

    for name, v in shape_counts(pkg.path("shapes/imdb4m_shapes.ttl")).items():
        values[f"text:sec6/shacl/{name}"] = v
    return values
