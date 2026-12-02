"""Build ``reproduce/expected.json`` from the committed results of the experiment repository (imdb4m-exp).

    python -m reproduce.build_expected --exp <checkout of imdb4m-exp> [--out reproduce/expected.json]

Every value is read from a committed result file and printed with the precision of the paper (counts in full,
percentages of the evaluation with one decimal, and so on, see ``P`` below); the tolerance is half a unit of the
last printed digit, and 0 for counts and exact values. Values whose source is itself rounded (the result CSVs keep
four decimals) carry ``source_rounding``. No value is typed in by hand.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

from reproduce import compare
from reproduce.package import DOI, GRAPH_SHA256

R4 = 0.5e-4
NOT_REPRODUCED = [
    "The acquisition of the source pages and the media (not included in the repository); the media are not "
    "redistributed, and the package holds their embeddings.",
    "The live Wikidata queries (person labels, P364 languages, the reference populations of Section 7.4): the "
    "package and results/w5/labels/ hold the retrieved snapshots, which are used instead.",
    "The training of the RotatE KG embeddings (the package holds the trained embeddings and model states).",
    "The media embeddings (CLIP, X-CLIP, CLAP, BGE): the package holds the embeddings.",
    "The share of the person-audio sample with music present (Table tab:person-audio, 49 of 50): the package's "
    "listening sheet records the category of each clip, not the presence of music.",
    "The statistics of the paraphrased free texts (results/w10/paraphrase_stats.csv: similarity, longest shared run, ROUGE-L, length ratio, rounds): computing them needs the original IMDb texts, which are not released.",
]


class Builder:
    def __init__(self, exp: Path):
        self.exp = exp
        self.values: List[Dict] = []

    def add(self, key: str, section: str, step: str, value, kind: str, source: str, digits: int = 0,
            requires: str = "quick", source_rounding: float = 0.0) -> None:
        if value is None or value == "":
            return
        if kind == "int":
            value = int(round(float(value)))
        paper = compare.printed(value, kind, digits)
        e = {"key": key, "section": section, "step": step, "paper": paper, "value": compare.numeric(paper, kind),
             "kind": kind, "tolerance": compare.tolerance_for(paper, kind), "requires": requires, "source": source}
        if source_rounding:
            e["source_rounding"] = source_rounding
        self.values.append(e)

    def json(self, rel: str):
        return json.loads((self.exp / rel).read_text(encoding="utf-8"))

    def csv(self, rel: str) -> List[Dict[str, str]]:
        with open(self.exp / rel, newline="", encoding="utf-8") as fh:
            return list(csv.DictReader(fh))


# ---------------------------------------------------------------------------
# Section 5
# ---------------------------------------------------------------------------

def section5(b: Builder) -> None:
    src = "results/v12_merge/stats/kg_stats_v1.2.json"
    s = b.json(src)
    raw = s["kg_statistics_raw"]
    n = raw["basic"]["num_nodes"]
    a = lambda key, value, kind="int", digits=0, source=src: b.add(key, "Section 5", "graph", value, kind, source, digits)  # noqa: E731
    k = "tab:kg-statistics/"
    a(k + "triples", s["triples"]); a(k + "nodes", n); a(k + "predicates", s["predicates"]["count"])
    a(k + "uri_nodes", raw["basic"]["num_uri_nodes"]); a(k + "literal_nodes", raw["basic"]["num_literal_nodes"])
    a(k + "blank_nodes", raw["basic"]["num_bnode_nodes"])
    a(k + "components", s["uri_graph"]["components"]); a(k + "largest_component", s["uri_graph"]["largest_component"])
    a(k + "density", s["uri_graph"]["density"], "sci", 2)
    a(k + "avg_in_degree", raw["degrees"]["avg_in_degree"], "fixed", 2)
    a(k + "avg_out_degree", raw["degrees"]["avg_out_degree"], "fixed", 2)
    a(k + "max_in_degree", raw["degrees"]["max_in_degree"]); a(k + "max_out_degree", raw["degrees"]["max_out_degree"])
    st = raw["structural"]
    a(k + "leaf_nodes", st["num_leaf_nodes"]); a(k + "source_nodes", st["num_source_nodes"])
    a(k + "sink_nodes", st["num_sink_nodes"]); a(k + "hub_nodes", st["num_hub_nodes"])
    a(k + "classes", s["classes"]["count"]); a(k + "typed_entities", s["classes"]["typed_entities"])
    a(k + "multi_typed", s["classes"]["multi_typed"])
    t = "text:sec5/"
    pc = s["classes"]["per_class"]
    for c in ("PerformanceRole", "Movie", "ImageObject", "Person"):
        a(t + f"class/{c}", pc[c])
    persons = s["distinct_imdb_entities"]["persons"]["distinct_ids"]
    a(t + "imdb_persons", persons); a(t + "review_authors", pc["Person"] - persons)
    a(t + "blank_node_share", 100 * raw["basic"]["num_bnode_nodes"] / n, "fixed", 1)
    a(t + "top4_predicate_share", s["predicates"]["top4_share_pct"], "fixed", 1)
    a(t + "bottom30_predicate_share", s["predicates"]["bottom30_share_pct"], "fixed", 1)
    a(t + "mean_degree", raw["degrees"]["avg_total_degree"], "fixed", 1)
    a(t + "leaf_share", 100 * st["num_leaf_nodes"] / n, "fixed", 1)
    a(t + "sink_share", 100 * st["num_sink_nodes"] / n, "fixed", 1)
    a(t + "clustering_coefficient", s["uri_graph"]["clustering"]["exact"], "fixed", 3)

    cov_src = "results/v12_merge/stats/coverage/modality_counts_from_kg_v1.2.json"
    cov = b.json(cov_src)
    k = "tab:tiers/"
    a(k + "seed/entities", cov["movies"]["n"], source=cov_src)
    a(k + "person/entities", cov["person_tier_in_kg"], source=cov_src)
    a(k + "person/wikidata_linked", b.json("results/w4_person_lift/labels/labels_report.json")["persons_with_one_qid"],
      source="results/w4_person_lift/labels/labels_report.json")
    a(k + "context/entities", b.json("results/cq_coverage/checks.json")["context_movies"],
      source="results/cq_coverage/checks.json")
    a(k + "images", pc["ImageObject"]); a(k + "videos", pc["VideoObject"])
    a(k + "soundtrack_audio", pc["MusicRecording"]); a(k + "person_audio", pc["AudioObject"])
    links = "results/v12_merge/soundtrack_links_report.json"
    a(k + "soundtrack_audio_with_youtube", b.json(links)["checks"]["recordings_with_a_url"], source=links)

    import pandas as pd

    xlsx_src = "results/v12_merge/stats/coverage/modality_counts_from_kg_v1.2.xlsx"
    sheets = pd.read_excel(b.exp / xlsx_src, sheet_name=None)
    for label, sheet, tier in (("movies", "Movies", "seed"), ("persons", "Actors", "person")):
        df = sheets[sheet]
        mods = ["text", "images", "videos", "audio"]
        present = (df[mods] > 0).sum(axis=1)
        nn = len(df)
        c = f"tab:multimodal_coverage/{label}/"
        for m in mods:
            a(c + f"{m}/coverage", 100 * float((df[m] > 0).mean()), "fixed", 2, xlsx_src)
            a(c + f"{m}/avg", float(df[m].mean()), "fixed", 2, xlsx_src)
        a(c + "all_four", 100 * float((present == 4).mean()), "fixed", 2, xlsx_src)
        a(c + "three", 100 * float((present == 3).mean()), "fixed", 2, xlsx_src)
        a(c + "two", 100 * float((present == 2).mean()), "fixed", 2, xlsx_src)
        a(c + "text_only", 100 * float(((present == 1) & (df["text"] > 0)).mean()), "fixed", 2, xlsx_src)
        a(f"tab:tiers/{tier}/all", int((present == 4).sum()), source=xlsx_src)
        a(f"tab:tiers/{tier}/all_pct", 100 * float((present == 4).sum()) / nn, "fixed", 2, xlsx_src)


# ---------------------------------------------------------------------------
# Section 6
# ---------------------------------------------------------------------------

def section6(b: Builder) -> None:
    a = lambda key, value, step, source, kind="int", digits=0, requires="quick": b.add(  # noqa: E731
        key, "Section 6", step, value, kind, source, digits, requires)
    src = "results/cq_coverage/coverage.csv"
    rows = b.csv(src)
    checks = b.json("results/cq_coverage/checks.json")
    a("text:sec6/seed_movies", checks["seed_movies"], "cqs", "results/cq_coverage/checks.json")
    a("text:sec6/context_movies", checks["context_movies"], "cqs", "results/cq_coverage/checks.json")
    full = 0
    for r in rows:
        cq = r["cq"]
        if cq == "overall_q1_q18" or not cq.startswith("Q"):
            continue
        k = f"tab:sparql-coverage/{cq}/"
        a(k + "succ", r["seed_succ"], "cqs", src)
        a(k + "empty", r["seed_empty"], "cqs", src)
        a(k + "seed_pct", 100 * int(r["seed_succ"]) / (int(r["seed_succ"]) + int(r["seed_empty"])), "cqs", src,
          "fixed", 1)
        if cq in ("Q7", "Q22"):
            a(k + "context_pct", 100 * int(r["context_succ"]) / checks["context_movies"], "cqs", src, "fixed", 1)
        if int(cq[1:]) <= 18 and int(r["seed_empty"]) == 0:
            full += 1
    k = "tab:sparql-coverage/overall/"
    succ, empty = checks["q1_q18_seed_nonempty"], checks["q1_q18_seed_empty"]
    c = "results/cq_coverage/checks.json"
    a(k + "succ", succ, "cqs", c); a(k + "empty", empty, "cqs", c)
    a(k + "seed_pct", 100 * succ / (succ + empty), "cqs", c, "fixed", 1)
    q7 = next(r for r in rows if r["cq"] == "Q7")
    a(k + "context_pct", 100 * int(q7["context_succ"]) / checks["context_movies"], "cqs", src, "fixed", 1)
    a("text:sec6/cqs_q1_q18_answered_for_every_seed", full, "cqs", src)
    a("text:sec6/context_without_q7_or_q22", checks["context_missed_q22"], "cqs", c)
    a("text:sec6/q21_empty_without_soundtrack", checks["q21_seed_empty_without_audio"], "cqs", c)
    a("text:sec6/q21_empty_without_credit", checks["q21_seed_empty"] - checks["q21_seed_empty_without_audio"], "cqs", c)
    a("text:sec6/q22_empty_equals_seeds_without_role", checks["q22_seed_empty_equals_seeds_without_role"], "cqs", c,
      "bool")
    exp = defaultdict(int)
    for r in b.csv("cq_tests/expected_counts.csv"):
        exp[r["cq"]] += 1
    for cq, n in sorted(exp.items(), key=lambda x: int(x[0][1:])):
        a(f"cq:expected_counts/{cq}", n, "cqs", "cq_tests/expected_counts.csv")
        a(f"cq:movies/{cq}", n, "cqs", "cq_tests/expected_counts.csv")
        a(f"cq:bound_equals_unbound/{cq}", True, "cqs", "cq_tests/expected_counts.csv", "bool")

    src = "results/w10/qa/qa_summary.json"
    o = b.json(src)["overall"]
    k = "tab:gold/"
    a(k + "movies", len(b.json("QA/QA_gold.json")), "graph", "QA/QA_gold.json")
    a(k + "instances", o["Instances"], "graph", src)
    for key, col in (("em", "Exact Match Rate"), ("exact/p", "Precision (Exact)"), ("exact/r", "Recall (Exact)"),
                     ("exact/f1", "F1 (Exact)"), ("fuzzy/p", "Precision (Levenshtein)"),
                     ("fuzzy/r", "Recall (Levenshtein)"), ("fuzzy/f1", "F1 (Levenshtein)")):
        a(k + key, 100 * float(o[col]), "graph", src, "fixed", 2)

    src = "results/w6/agreement.json"
    ag = b.json(src)
    ec = ag["error_classes"]
    for cls, n in ec["classes"].items():
        a("tab:error-classes/" + cls.replace(" ", "_"), n, "graph", src)
    a("tab:error-classes/total", ec["discrepancies"], "graph", src)
    check = "check: the discrepancies equal the rows of gold/w6/gold_error_classes.csv"
    a("tab:error-classes/unclassified", 0, "graph", check)
    a("tab:error-classes/shipped_rows_not_reproduced", 0, "graph", check)

    li, aa = ag["links"]["agreement_sample"], ag["links"]["after_adjudication"]
    a("text:sec6/links_kappa", li["kappa"], "validation", src, "fixed", 2)
    a("tab:audio-links/kappa", li["kappa"], "validation", src, "fixed", 2)
    a("text:sec6/links_raw_agreement", li["raw_agreement"], "validation", src)
    a("text:sec6/links_agreement_n", li["n"], "validation", src)
    k = "tab:audio-links/"
    tracks, judged = aa["tracks"], aa["retrieved_judged"]
    with_link = aa["rows_with_link"]
    a(k + "tracks", tracks, "validation", src); a(k + "rows_with_link", with_link, "validation", src)
    a(k + "rows_with_link_share", 100 * with_link / tracks, "validation", src, "fixed", 1)
    a(k + "without_link", tracks - with_link, "validation", src)
    a(k + "without_link_share", 100 * (tracks - with_link) / tracks, "validation", src, "fixed", 1)
    a(k + "judged", judged, "validation", src)
    for name in ("correct", "incorrect", "fallback"):
        a(k + name, aa[name], "validation", src)
        a(k + name + "_share", 100 * aa[name] / judged, "validation", src, "fixed", 1)
    a(k + "fallback_correct", aa["fallback_correct"], "validation", src)
    for cat, n in aa["incorrect_categories"].items():
        a(k + "category/" + cat.replace(" ", "_"), n, "validation", src)
    diag = "results/diagnostics_v2/diagnostics.json"
    d = b.json(diag)["6_judged_link_absent"]
    a(k + "judged_in_graph", d["judged_links_in_graph"], "graph", diag)
    a(k + "judged_in_graph_share", 100 * d["judged_links_in_graph"] / d["judged_links"], "graph", diag, "fixed", 1)

    cl = ag["clips"]
    a("text:sec6/clips_kappa", cl["kappa"], "validation", src, "fixed", 2)
    a("text:sec6/clips_raw_agreement", cl["raw_agreement"], "validation", src)
    a("text:sec6/clips_agreement_n", cl["n"], "validation", src)
    ct = ag["context_tier"]
    k = "text:sec6/context/"
    a(k + "movies", ct["movies"], "validation", src)
    for fact in ("title", "release date", "cast role"):
        f = ct["per_fact_type"][fact]
        a(k + fact.replace(" ", "_") + "/facts", f["facts"], "validation", src)
        a(k + fact.replace(" ", "_") + "/correct", f["correct"], "validation", src)
    a(k + "not_feature_films", ct["per_fact_type"]["title type"]["incorrect"], "validation", src)

    src = "results/w2_person_audio/listening_summary.json"
    ls = b.json(src)
    k = "tab:person-audio/"
    a(k + "total", ls["clips"], "validation", src)
    for cat, v in ls["categories"].items():
        a(k + f"{cat}/clips", v["count"], "validation", src)
        a(k + f"{cat}/share", 100 * v["share"], "validation", src, "fixed", 1)
        a(k + f"{cat}/ci_lo", 100 * v["wilson_95"][0], "validation", src, "fixed", 1)
        a(k + f"{cat}/ci_hi", 100 * v["wilson_95"][1], "validation", src, "fixed", 1)

    from reproduce.steps.validation import shape_counts

    for name, v in shape_counts(b.exp / "shapes/imdb4m_shapes.ttl").items():
        a(f"text:sec6/shacl/{name}", v, "validation", "shapes/imdb4m_shapes.ttl")

    src = "results/shacl/2026-11-23/summary.csv"
    violations = 0
    for r in b.csv(src):
        name = r["shape_iri"].rsplit("#", 1)[1]
        k = f"tab:shacl-warnings/{name}/"
        a(k + "checked", r["focus_nodes_checked"], "shacl", src, requires="shacl")
        a(k + "failing", r["focus_nodes_failing"], "shacl", src, requires="shacl")
        a(k + "results", r["results"], "shacl", src, requires="shacl")
        if r["severity"] == "Violation":
            violations += int(r["focus_nodes_failing"])
    a("tab:shacl-warnings/violation_nodes_failing", violations, "shacl", src, requires="shacl")


# ---------------------------------------------------------------------------
# Section 7 and Appendix B
# ---------------------------------------------------------------------------

def lift(b: Builder, mode: str, folder: str, committed: str, probe_folder: str) -> None:
    """``folder``: the lift table with standardised late fusion (v3); ``probe_folder``: the linear probe (v2; the
    probe uses no similarity matrix, so W11 did not re-run it)."""
    step = f"lift_{mode}"
    p = f"tab:lift-{mode}"

    def a(key, value, source, kind="fixed", digits=1, requires="quick", rounding=R4):
        b.add(key, "Section 7", step, value, kind, source, digits, requires, rounding if kind == "fixed" else 0.0)

    pool_src = f"{committed}/pool.csv"
    a(f"{p}/pool", sum(1 for r in b.csv(pool_src) if r["target"] == "pool"), pool_src, "int")
    a(f"{p}/pool_equals_package_pool", True, pool_src, "bool")
    src = f"{folder}/lift_{mode}_v3.csv"
    half = []
    for r in b.csv(src):
        t, rid = r["target"], r["row_id"]
        if rid == "uniform":
            a(f"{p}/{t}/n", r["n"], src, "int")
            a(f"{p}/{t}/n_classes", r["n_classes"], src, "int")
        k = f"{p}/{t}/{rid}/"
        a(k + "acc", r["acc"], src); a(k + "mf1", r["mf1"], src)
        for m in ("acc", "mf1"):
            if r[f"{m}_lo"]:
                a(k + f"{m}_lo", r[f"{m}_lo"], src, requires="bootstrap")
                a(k + f"{m}_hi", r[f"{m}_hi"], src, requires="bootstrap")
                half.append((float(r[f"{m}_hi"]) - float(r[f"{m}_lo"])) / 2)
        for c in ("above_uniform_acc", "above_uniform_mf1", "above_majority_acc", "above_majority_mf1"):
            if r[c]:
                a(k + c, r[c], src, "exact", requires="bootstrap")
    a(f"{p}/max_ci_half_width", max(half), src, requires="bootstrap", rounding=1e-4)
    if mode == "persons":
        sup = "results/w4_person_lift/supplementary_kg_full.csv"
        for r in b.csv(sup):
            if r["row_id"] != "kg_full":
                continue
            k = f"{p}/{r['target']}/kg_full/"
            a(k + "acc", r["acc"], sup); a(k + "mf1", r["mf1"], sup)
            for m in ("acc", "mf1"):
                a(k + f"{m}_lo", r[f"{m}_lo"], sup, requires="bootstrap")
                a(k + f"{m}_hi", r[f"{m}_hi"], sup, requires="bootstrap")
    src = f"{folder}/lift_{mode}_v3_deltas.csv"
    for r in b.csv(src):
        k = f"{p}-deltas/{r['target']}/{r['comparison']}/{r['metric']}/"
        a(k + "delta", r["delta"], src)
        a(k + "lo", r["lo"], src, requires="bootstrap"); a(k + "hi", r["hi"], src, requires="bootstrap")
    src = f"{folder}/key_deltas.csv"
    for r in b.csv(src):
        if r["text_variant"] != "masked":
            continue
        k = f"key-deltas-{mode}/{r['target']}/{r['comparison']}/{r['metric']}/"
        a(k + "delta", r["delta"], src)
        a(k + "lo", r["lo"], src, requires="bootstrap"); a(k + "hi", r["hi"], src, requires="bootstrap")
    src = f"{probe_folder}/probe_lr.csv"
    for r in b.csv(src):
        if r["text_variant"] != "masked" or (r["setting"].startswith("subset:") and not r["paper_row"]):
            continue
        k = f"tab:probe-{mode}/{r['target']}/{r['paper_row'] or r['setting']}/"
        for m in ("acc", "mf1"):
            a(k + m, r[m], src, requires="probe")
            a(k + f"{m}_lo", r[f"{m}_lo"], src, requires="probe")
            a(k + f"{m}_hi", r[f"{m}_hi"], src, requires="probe")
        for c in ("above_uniform_acc", "above_uniform_mf1", "above_majority_acc", "above_majority_mf1"):
            a(k + c, r[c], src, "exact", requires="probe")
    src = f"{probe_folder}/probe_lr_deltas.csv"
    for r in b.csv(src):
        if r["text_variant"] != "masked":
            continue
        k = f"probe-deltas-{mode}/{r['target']}/{r['comparison']}/{r['metric']}/"
        for c in ("delta", "lo", "hi"):
            a(k + c, r[c], src, requires="probe")


RELEASED_CAPTION = "text_caption_released"


def appendix_b(b: Builder) -> None:
    src = "results/appendix_v3/metrics.json"
    m = b.json(src)
    for row, targets in m.items():
        if row == RELEASED_CAPTION:
            continue
        for target, v in targets.items():
            k = f"appx-fusion-metrics/{row}/{target}/"
            a = lambda key, value, kind="fixed", digits=1: b.add(key, "Appendix B", "appendix_b", value, kind, src, digits)  # noqa: E731
            a(k + "n", v.get("n"), "int")
            a(k + "ncc_acc", 100 * v["ncc_acc"])
            if "ncc_acc_std" in v:
                a(k + "ncc_acc_std", 100 * v["ncc_acc_std"])
            if "silhouette_cosine" in v:
                a(k + "silhouette", v["silhouette_cosine"], digits=3)
            if "ari_kmeans" in v:
                a(k + "ari", v["ari_kmeans"], digits=3)
            if row == "image":
                a(f"appx-fusion-metrics/uniform/{target}/ncc_acc", 100 * v["ncc_baseline"])


def section74(b: Builder) -> None:
    def a(key, value, source, kind="fixed", digits=1, requires="quick", rounding=0.0):
        b.add(key, "Section 7.4", "seed", value, kind, source, digits, requires, rounding)

    src = "results/w5/representativeness_tests.csv"
    pop = {r["statistic"]: r["value"] for r in b.csv("results/w5/popularity.csv")}
    a("tab:seed-representativeness/seeds", pop["n"], "results/w5/popularity.csv", "int")
    for r in b.csv(src):
        if r["reference"] not in ("context_tier", "wikidata_1980_2020") or r["seed_population"] == "seeds_w3_label":
            continue
        k = f"tab:seed-representativeness/{r['attribute']}/{r['reference']}/"
        merged = [m for m in r["chi2_merged_classes"].split(";") if m]
        a(k + "classes", int(r["df"]) + 1 + sum(len(m.split("+")) - 1 for m in merged), src, "int")
        a(k + "jsd", r["jsd"], src, digits=3, rounding=R4)
        a(k + "jsd_lo", r["jsd_lo"], src, digits=3, requires="bootstrap", rounding=R4)
        a(k + "jsd_hi", r["jsd_hi"], src, digits=3, requires="bootstrap", rounding=R4)
        a(k + "chi2", r["chi2"], src, rounding=R4)
        a(k + "df", r["df"], src, "int")
        a(k + "p", float(r["p"]), src, "sci", 1)
    src = "results/w5/representativeness.csv"
    dist = defaultdict(dict)
    for r in b.csv(src):
        dist[(r["attribute"], r["population"])][r["class"]] = float(r["count"])
    from reproduce.steps.seed import PRE_1980, SHARES

    for attribute, population, cls in SHARES:
        d = dist[(attribute, population)]
        a(f"text:sec7.4/share/{attribute}/{population}/{cls}", 100 * d[cls] / sum(d.values()), src, rounding=1e-3)
    ctx = dist[("decade_kg", "context_tier")]
    before = sum(ctx[c] for c in PRE_1980 if c in ctx)
    a("text:sec7.4/context_before_1980", before, src, "int")
    a("text:sec7.4/context_with_date", sum(ctx.values()), src, "int")
    a("text:sec7.4/context_before_1980_share", 100 * before / sum(ctx.values()), src)
    src = "results/w5/popularity.csv"
    pop = {r["statistic"]: r["value"] for r in b.csv(src)}
    a("text:sec7.4/votes/median", float(pop["median"]), src, "int")
    a("text:sec7.4/votes/q1", float(pop["q1"]), src, digits=0)
    a("text:sec7.4/votes/q3", float(pop["q3"]), src, digits=0)
    a("text:sec7.4/votes/n_above_100000", pop["n_above_100000"], src, "int")

    src = "results/w5_v3/stability_summary.csv"
    halves = {(r["target"], r["row"], r["metric"]): r for r in b.csv("results/w5_v3/stability_halves.csv")}
    for r in b.csv(src):
        t = r["target"]
        k = f"tab:seed-results/{t}/"
        best = r["best_single_full_pool"]
        a(k + "best", best, src, "exact")
        a(k + "agree", 100 * float(r["share_same_best"]), src, digits=0, rounding=0.005)
        a(k + "match", 100 * float(r["share_halves_best_equals_full"]), src, digits=0, rounding=0.005)
        a(k + "tau", r["median_tau"], src, digits=2, rounding=R4)
        a(k + "negative_tau", round(float(r["share_tau_negative"]) * int(r["splits"])), src, "int")
        h = halves[(t, best, "mf1")]
        hs = "results/w5_v3/stability_halves.csv"
        a(k + "mf1", h["mean_half"], hs, rounding=R4)
        a(k + "mf1_lo", h["p2.5"], hs, rounding=R4)
        a(k + "mf1_hi", h["p97.5"], hs, rounding=R4)
        a(k + "full_mf1", h["full"], hs, rounding=R4)


def relations(b: Builder) -> None:
    from reproduce.steps.relations import check_values, specs

    folder = "results/w11_relations"
    files = ("relations_single.csv", "relations_fused.csv", "relations_deltas.csv", "sensitivity_recordings.csv")
    rows = {f: b.csv(f"{folder}/{f}") for f in files}
    a = lambda key, value, kind, requires, source, digits=1: b.add(  # noqa: E731
        key, "Section 7", "relations", value, kind, source, digits, requires, R4 if kind == "fixed" else 0.0)
    a("relations/pool", b.json(f"{folder}/checks.json")["pool"]["n"], "int", "quick", f"{folder}/checks.json")
    for key, value, kind, requires, src in specs(*(rows[f] for f in files)):
        a(key, value, kind, requires, f"{folder}/{src}")
    for key, value in check_values(b.json(f"{folder}/checks.json")).items():
        a(key, value, "bool", "quick", f"{folder}/checks.json")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", type=Path, required=True, help="checkout of imdb4m-exp at the paper's commit")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "expected.json")
    args = ap.parse_args(argv)
    b = Builder(args.exp.resolve())
    section5(b)
    section6(b)
    lift(b, "movies", "results/w3_v3", "results/w3", "results/w3_v2")
    lift(b, "persons", "results/w4_v3", "results/w4_person_lift", "results/w4_v2")
    section74(b)
    appendix_b(b)
    relations(b)
    keys = Counter(e["key"] for e in b.values)
    dup = [k for k, n in keys.items() if n > 1]
    if dup:
        raise SystemExit(f"duplicate keys: {dup[:10]}")
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=args.exp, text=True).strip()
    meta = {"source_repository": "imdb4m-exp", "source_commit": commit, "doi": DOI, "graph_sha256": GRAPH_SHA256,
            "built_with": "python -m reproduce.build_expected --exp <imdb4m-exp>",
            "values": len(b.values),
            "by_requires": dict(Counter(e["requires"] for e in b.values)),
            "by_section": dict(Counter(e["section"] for e in b.values))}
    args.out.write_text(json.dumps({"meta": meta, "not_reproduced": NOT_REPRODUCED, "values": b.values}, indent=1,
                                   ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
