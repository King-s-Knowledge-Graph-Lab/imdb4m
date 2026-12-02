#!/usr/bin/env python3
"""W6 results (decision #37): export the human judgements of the annotation kit to ``results/w6/``.

The kit (``IMDB4M_Claude/annotation_kit/``) stays outside the repository; this script reads it and writes only
derived files:

* ``soundtrack_links_judgements.csv``: the 165 tracks of the 20 gold movies (``reports/validation/soundtrack_links.xlsx``)
  with annotator 1, the agreement sample of annotator 2, the adjudicated label and the error category;
* ``context_tier_facts.csv``: the 159 context-tier facts of task B, title types after the recheck;
* ``person_audio_listening.csv``: the 50 W2 clips with the categories of both annotators;
* ``gold_error_classes.csv``: the 20 discrepancies of the v1.2 QA answers with the gold set, classified;
* ``agreement.json``: Cohen's kappa, raw agreement, confusion matrices, per-fact precision and category counts;
* ``README.md`` and ``run_manifest.json``.

Never exported: annotator names, ``annotator2_tools/``, the MP3 clips, the LLM reasoning of the soundtrack
sheet, synopsis text. The outputs are scanned for these before the script exits. Exits 1 unless every value equals
the one stated in the paper (``EXPECTED``).

    python3 -m scripts.analysis.w6_export ../annotation_kit
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import openpyxl

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from cq_tests.cq_queries import load_store  # noqa: E402
from QA.evaluate_qa import flatten_answers, normalize_value  # noqa: E402
from scripts.v12.build_kg_v12 import git_commit, sha256  # noqa: E402
from scripts.w7.manifest import rel  # noqa: E402

PRIVATE = "_private_do_not_share"
FALLBACK_MARKER = "Returning top search result as fallback"
LINK_LABEL = {"Correct": "Y", "Incorrect": "N"}
LINK_CATEGORY = {"Different track": "different track", "Cover version": "cover version", "Fan upload": "fan upload",
                 "Other": "other"}
CLIP_LABEL = {"Own voice": "own_voice", "Other speech": "other_speech", "Music only": "music_only"}
ERROR_CLASS = {"Missing in source": "missing in source", "Extraction error": "extraction error",
               "Surface mismatch": "surface mismatch", "Gold annotation error": "gold annotation error"}
DATE_QUESTION = "When was the movie released?"
ALT_QUESTION = "What are alternate names of the movie?"
ALT_TITLES = {("tt0095327", "hotaru no haka"), ("tt7838252", "k.g.f: chapter 1")}
SOURCE_D = "annotator 1 (D_seed_gold_error_classes.xlsx)"
SOURCE_DATE = ("release-date rule: the graph keeps the xsd:gYear when the year of the full date differs "
               "(data/kg/v1.2/date_year_mismatch.tsv)")
SOURCE_ALT = "Claude, 22 Nov: alternate titles the graph holds and the gold set lacks"
# Annotator names come from IMDB4M_ANNOTATOR_NAMES (comma-separated) and are not written into the repository.
LEAK_STRINGS = (*(n.strip() for n in os.environ.get("IMDB4M_ANNOTATOR_NAMES", "").split(",") if n.strip()),
                "Reasoning:", "Concerns:", "LLM analysis", ".mp3", "C_clips", PRIVATE, "annotator2_tools")

EXPECTED = {
    "links_kappa": 0.757, "links_raw_agreement": 45, "links_n": 50,
    "links_confusion": {"YY": 33, "YN": 2, "NY": 3, "NN": 12},
    "clips_kappa": 0.712, "clips_raw_agreement": 44, "clips_n": 50,
    "links_correct": 129, "links_incorrect": 19, "links_retrieved": 148,
    "fallback": 8, "fallback_correct": 7, "links_in_graph": 146,
    "incorrect_categories": {"different track": 14, "cover version": 1, "fan upload": 0, "other": 4},
    "context_correct": {"title": [20, 20], "release date": [18, 20], "cast role": [97, 99]},
    "title_types": {"TV Series": 8, "TV Movie": 4, "no type shown": 8},
    "error_classes": {"missing in source": 5, "extraction error": 5, "release-date rule": 4,
                      "surface mismatch": 1, "gold annotation error": 5},
    "error_total": 20, "d_absent_from_v12": 5, "d_in_v12": 14,
}


def sheet(path: Path) -> list[dict]:
    ws = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    it = ws.iter_rows(values_only=True)
    header = next(it)
    return [dict(zip(header, r)) for r in it if any(v is not None for v in r)]


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def cohen(pairs: list[tuple]) -> dict:
    n = len(pairs)
    agree = sum(a == b for a, b in pairs)
    c1, c2 = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(c1[k] * c2[k] for k in set(c1) | set(c2)) / n ** 2
    po = agree / n
    return {"n": n, "raw_agreement": agree, "raw_agreement_rate": po, "kappa": (po - pe) / (1 - pe),
            "annotator1_marginals": dict(sorted(c1.items())), "annotator2_marginals": dict(sorted(c2.items()))}


def answer_set(answers) -> set:
    return {v for v in (normalize_value(a).lower() for a in flatten_answers(answers) if a) if v}


def graph_links(kg: Path, movies: list[str]) -> set:
    """``{(tt, url)}``: the ``schema:url`` of every recording of the given movies in the released graph."""
    store = load_store(kg)
    values = " ".join(f"<https://www.imdb.com/title/{tt}/>" for tt in movies)
    q = ("PREFIX schema: <http://schema.org/>\nSELECT ?m ?url WHERE { VALUES ?m { %s } "
         "?m schema:audio ?r . ?r a schema:MusicRecording ; schema:url ?url }" % values)
    return {(row["m"].value.rstrip("/").rsplit("/", 1)[1], row["url"].value) for row in store.query(q)}


def export_links(kit: Path, sheet_path: Path, kg: Path) -> tuple[list[dict], dict]:
    wb = openpyxl.load_workbook(sheet_path, read_only=True).worksheets[0]
    tracks = [r for r in list(wb.iter_rows(values_only=True))[1:] if r and r[0]]
    key = read_csv(kit / PRIVATE / "A_key.csv")
    a2 = sheet(kit / "A_audio_links_annotation.xlsx")
    adjudicated = {int(r["item"]): r for r in read_csv(kit / "A_adjudicated.csv")}
    e_rows = sheet(kit / "E_annotator1_error_categories.xlsx")

    index = {(tt, track, url): i for i, (tt, _, track, url, *_) in enumerate(tracks)}
    by_name = {(name, track, url): i for i, (_, name, track, url, *_) in enumerate(tracks)}
    assert len(index) == len(tracks) == len(by_name), "a (movie, track, url) appears twice in the soundtrack sheet"
    sample = {}
    for k, a in zip(key, a2):
        assert str(a["item"]) == k["item"] and a["track (as listed on IMDb)"] == k["track"] \
            and a["linked YouTube recording"] == k["url"], f"item {k['item']}: annotator-2 sheet and key differ"
        i = index[(k["movie_id"], k["track"], k["url"])]
        assert tracks[i][4] == k["annotator1"], f"item {k['item']}: key label differs from the soundtrack sheet"
        sample[i] = (int(k["item"]), a)
    e_category = {by_name[(r["movie"], r["track"], r["linked YouTube recording"])]: r["category"] for r in e_rows}
    assert set(e_category) == {i for i, t in enumerate(tracks) if t[4] == "N"}, \
        "E does not categorise exactly the links annotator 1 marked incorrect"

    rows, pairs, a2_categories, unavailable, unanswered = [], [], Counter(), 0, 0
    for i, (tt, name, track, url, a1, comment) in enumerate(tracks):
        a1 = a1 or ""
        a2_label, final, category = "", a1, ""
        if i in sample:
            item, a = sample[i]
            judgement = (a["judgement"] or "").strip()
            if not judgement:
                unanswered += 1
            elif judgement == "Unavailable":
                unavailable += 1
                a2_label = "unavailable"
            else:
                a2_label = LINK_LABEL[judgement]
                pairs.append((a1, a2_label))
                if a2_label == "N":
                    a2_categories[LINK_CATEGORY[a["if incorrect: category"]]] += 1
            if item in adjudicated:
                adj = adjudicated[item]
                assert (adj["annotator1"], adj["annotator2"]) == (a1, a2_label), f"item {item}: adjudication input differs"
                final = adj["final"]
                if final == "N":
                    category = LINK_CATEGORY[adj["final category"]]
            elif a2_label in ("Y", "N"):
                assert a2_label == a1, f"item {item}: disagreement without adjudication"
        if final == "N" and not category:
            category = LINK_CATEGORY[e_category[i]]
        rows.append({
            "movie_id": tt, "movie": name, "track": track, "url": url or "",
            "fallback": ("y" if FALLBACK_MARKER in str(comment or "") else "n") if url else "",
            "annotator1": a1, "in_agreement_sample": "y" if i in sample else "n", "annotator2": a2_label,
            "adjudicated": final, "category": category,
        })

    links_kappa = cohen(pairs)
    confusion = Counter(a + b for a, b in pairs)
    judged = [r for r in rows if r["adjudicated"] in ("Y", "N")]
    in_graph = graph_links(kg, sorted({r["movie_id"] for r in rows}))
    distinct_links = {(r["movie_id"], r["url"]) for r in rows if r["url"]}
    stats = {
        "agreement_sample": {
            **links_kappa, "unavailable": unavailable, "unanswered": unanswered,
            "confusion_annotator1_annotator2": {k: confusion[k] for k in ("YY", "YN", "NY", "NN")},
            "annotator2_incorrect_categories": dict(sorted(a2_categories.items())),
            "sample_design": "stratified by annotator 1: 15 of the 19 incorrect and 35 of the 129 correct links",
            "disagreements_adjudicated": len(adjudicated),
            "adjudication_outcomes": {f"{a1}{a2}->{final}": n for (a1, a2, final), n in
                                      Counter((r["annotator1"], r["annotator2"], r["final"])
                                              for r in adjudicated.values()).items()},
        },
        "after_adjudication": {
            "tracks": len(rows), "rows_with_link": sum(1 for r in rows if r["url"]),
            "rows_with_link_not_judged": sum(1 for r in rows if r["url"] and r["adjudicated"] not in ("Y", "N")),
            "retrieved_judged": len(judged),
            "correct": sum(1 for r in judged if r["adjudicated"] == "Y"),
            "incorrect": sum(1 for r in judged if r["adjudicated"] == "N"),
            "fallback": sum(1 for r in judged if r["fallback"] == "y"),
            "fallback_correct": sum(1 for r in judged if r["fallback"] == "y" and r["adjudicated"] == "Y"),
            "fallback_correct_annotator1": sum(1 for r in judged if r["fallback"] == "y" and r["annotator1"] == "Y"),
            "incorrect_categories": {c: sum(1 for r in judged if r["category"] == c) for c in LINK_CATEGORY.values()},
            "distinct_links": len(distinct_links),
            "distinct_links_in_released_graph": len(distinct_links & in_graph),
            "links_not_in_released_graph": sorted(f"{tt} {u}" for tt, u in distinct_links - in_graph),
        },
    }
    return rows, stats


def export_context(kit: Path) -> tuple[list[dict], dict]:
    facts = sheet(kit / "B_context_tier_verification.xlsx")
    recheck = {int(r["item"]): r for r in read_csv(kit / "B_title_type_recheck.csv")}
    title_items = {int(f["item"]) for f in facts if f["fact type"] == "title type"}
    assert set(recheck) == title_items, "the recheck does not cover exactly the title-type facts"
    rows, sheet_equals_recheck = [], True
    for f in facts:
        item = int(f["item"])
        judgement, correct = f["judgement"] or "", f["correct value (if incorrect)"] or ""
        before_j = before_v = ""
        if item in recheck:
            r = recheck[item]
            assert r["movie id"] == f["movie id"], f"item {item}: recheck movie differs"
            sheet_equals_recheck &= (judgement, correct) == (r["after judgement"], r["after value"])
            judgement, correct = r["after judgement"], r["after value"]
            before_j, before_v = r["before judgement"], r["before value"]
        rows.append({
            "item": item, "stratum": f["stratum"], "movie_id": f["movie id"], "imdb_page": f["IMDb page"],
            "fact_type": f["fact type"], "value_in_imdb4m": f["value asserted in IMDB4M"],
            "person_page": f["person page (for roles)"] or "", "judgement": judgement, "correct_value": correct,
            "notes": f["notes"] or "", "title_type_judgement_before_recheck": before_j,
            "title_type_value_before_recheck": before_v,
        })
    per_type = {}
    for ft in dict.fromkeys(r["fact_type"] for r in rows):
        c = Counter(r["judgement"] for r in rows if r["fact_type"] == ft)
        checked = c["Correct"] + c["Incorrect"]
        per_type[ft] = {"facts": sum(c.values()), "correct": c["Correct"], "incorrect": c["Incorrect"],
                        "not_on_page": c["Not on page"], "precision": c["Correct"] / checked if checked else None}
    title_types = Counter(r["correct_value"] if r["judgement"] == "Incorrect" else
                          ("no type shown" if r["judgement"] == "Not on page" else r["value_in_imdb4m"])
                          for r in rows if r["fact_type"] == "title type")
    stats = {"facts": len(rows), "movies": len({r["movie_id"] for r in rows}), "per_fact_type": per_type,
             "title_types_on_imdb_after_recheck": dict(title_types.most_common()),
             "title_type_asserted_in_imdb4m": dict(Counter(r["value_in_imdb4m"] for r in rows
                                                           if r["fact_type"] == "title type")),
             "sheet_title_types_equal_recheck_after": sheet_equals_recheck}
    return rows, stats


def export_clips(kit: Path) -> tuple[list[dict], dict]:
    [a1_path] = sorted((kit / PRIVATE).glob("W2_listening_*.csv"))
    a1 = read_csv(a1_path)
    a2 = sheet(kit / "C_person_audio_listening.xlsx")
    rows = []
    for x, y in zip(a1, a2, strict=True):
        assert x["sample_no"] == str(y["item"]) and x["video_iri"] == y["IMDb video page (optional, to see who speaks)"], \
            f"clip {x['sample_no']}: the two sheets list different videos"
        rows.append({"sample_no": int(x["sample_no"]), "entity_id": x["entity_id"], "video_iri": x["video_iri"],
                     "annotator1": x["category"], "annotator2": CLIP_LABEL[y["category"]]})
    assert {r["annotator1"] for r in rows} <= set(CLIP_LABEL.values())
    pairs = [(r["annotator1"], r["annotator2"]) for r in rows]
    labels = sorted(CLIP_LABEL.values())
    stats = {**cohen(pairs), "labels": labels,
             "confusion_annotator1_rows_annotator2_columns": {a: {b: pairs.count((a, b)) for b in labels} for a in labels}}
    return rows, stats, a1_path


def export_errors(kg_json: Path, gold_json: Path, kit: Path, mismatch_tsv: Path) -> tuple[list[dict], dict]:
    gold, pred = json.loads(gold_json.read_text()), json.loads(kg_json.read_text())
    d_rows = {(r["movie id"], r["question"]): r for r in sheet(kit / "D_seed_gold_error_classes.xlsx")}
    with open(mismatch_tsv, newline="", encoding="utf-8") as fh:
        mismatch = {r["movie"].rstrip("/").rsplit("/", 1)[1]: r for r in csv.DictReader(fh, delimiter="\t")}
    rows = []
    for tt in gold:
        for q in gold[tt]:
            g, p = answer_set(gold[tt][q]), answer_set(pred[tt].get(q, []))
            if g == p:
                continue
            gold_only, kg_only = " | ".join(sorted(g - p)), " | ".join(sorted(p - g))
            if (tt, q) in d_rows:
                d = d_rows[(tt, q)]
                assert (d["in gold, not in KG"] or "", d["in KG, not in gold"] or "") == (gold_only, kg_only), \
                    f"{tt} {q}: the v1.2 discrepancy differs from D"
                cls, source = ERROR_CLASS[d["class"]], SOURCE_D
            elif q == DATE_QUESTION:
                m = mismatch.get(tt)
                assert m and (gold_only, kg_only) == (m["dropped_date"], m["kept_year"]), \
                    f"{tt}: date discrepancy not explained by date_year_mismatch.tsv"
                cls, source = "release-date rule", SOURCE_DATE
            elif q == ALT_QUESTION and not gold_only and (tt, kg_only) in ALT_TITLES:
                cls, source = "gold annotation error", SOURCE_ALT
            else:
                raise SystemExit(f"unclassified discrepancy: {tt} {q}")
            rows.append({"movie_id": tt, "question": q, "in_gold_not_in_kg": gold_only, "in_kg_not_in_gold": kg_only,
                         "class": cls, "source": source})
    found = {(r["movie_id"], r["question"]) for r in rows}
    absent = [{"movie_id": tt, "question": q, "class": ERROR_CLASS[d["class"]]}
              for (tt, q), d in d_rows.items() if (tt, q) not in found]
    stats = {"discrepancies": len(rows), "instances": sum(len(v) for v in gold.values()),
             "classes": {c: sum(1 for r in rows if r["class"] == c) for c in EXPECTED["error_classes"]},
             "from_D": sum(1 for r in rows if r["source"] == SOURCE_D), "D_rows": len(d_rows),
             "D_absent_from_v12": len(absent)}
    return rows, stats, absent


def check(values: dict) -> dict:
    links, after, clips = values["links"]["agreement_sample"], values["links"]["after_adjudication"], values["clips"]
    ctx, err = values["context_tier"], values["error_classes"]
    got = {
        "links_kappa": round(links["kappa"], 3), "links_raw_agreement": links["raw_agreement"], "links_n": links["n"],
        "links_confusion": links["confusion_annotator1_annotator2"],
        "clips_kappa": round(clips["kappa"], 3), "clips_raw_agreement": clips["raw_agreement"], "clips_n": clips["n"],
        "links_correct": after["correct"], "links_incorrect": after["incorrect"],
        "links_retrieved": after["retrieved_judged"], "fallback": after["fallback"],
        "fallback_correct": after["fallback_correct"], "links_in_graph": after["distinct_links_in_released_graph"],
        "incorrect_categories": after["incorrect_categories"],
        "context_correct": {ft: [v["correct"], v["correct"] + v["incorrect"]] for ft, v in ctx["per_fact_type"].items()
                            if ft != "title type"},
        "title_types": ctx["title_types_on_imdb_after_recheck"],
        "error_classes": err["classes"], "error_total": err["discrepancies"],
        "d_absent_from_v12": err["D_absent_from_v12"], "d_in_v12": err["from_D"],
    }
    return {k: {"expected": EXPECTED[k], "got": got[k], "ok": got[k] == EXPECTED[k]} for k in EXPECTED}


README = """# W6 results: human judgements of IMDB4M v1.2 (decision #37)

Derived by `scripts/analysis/w6_export.py` from the second-annotator kit (kept outside the repository) and from
`reports/validation/soundtrack_links.xlsx`; handover `docs/handovers/HANDOVER_W7d_final_package.md`, Part 2.
Annotator 1 is the first author; annotator 2 is a second, independent annotator. Every value below is recomputed
by the script and stored in `agreement.json`.

## Files

| File | Content |
|---|---|
| `soundtrack_links_judgements.csv` | the {tracks} soundtrack tracks of the 20 gold movies: link, fallback flag, annotator 1, agreement sample, annotator 2, adjudicated label, error category |
| `context_tier_facts.csv` | the {facts} context-tier facts of 20 context movies (task B), title types after the recheck |
| `person_audio_listening.csv` | the {clips} person-audio clips of the W2 sample (seed 0) with the category of each annotator |
| `gold_error_classes.csv` | the {errors} discrepancies of the v1.2 QA answers with the gold set, classified |
| `agreement.json` | kappa, raw agreement and confusion matrices; per-fact precision; counts per category; the checks against the paper |

## Sources and mappings

- **Soundtrack links.** Rows, links and the labels of annotator 1 come from `reports/validation/soundtrack_links.xlsx`
  (column `correct (y/N)`). The comments column of that sheet (the LLM reasoning of the linking pipeline) is not
  exported; it is read only to set `fallback = y` for the {fallback} links where the LLM answer could not be
  parsed and the top search result was used. Annotator 2 judged a sample of 50 links blind
  (`A_audio_links_annotation.xlsx`); the kit's private key maps each sample item to its track. `Correct` maps to
  `Y`, `Incorrect` to `N`. Error categories: annotator 1's categories of the 19 links marked incorrect
  (`E_annotator1_error_categories.xlsx`) and, for adjudicated links, the adjudicated category
  (`A_adjudicated.csv`); labels `different track`, `cover version`, `fan upload`, `other` (an unrelated or
  unavailable video).
- **Context tier.** `B_context_tier_verification.xlsx` (annotator 2), with the title-type judgements replaced by the
  "after" columns of `B_title_type_recheck.csv`; the "before" values are kept in the last two columns.
- **Person audio.** Annotator 1: the kit's private W2 listening sheet; annotator 2: `C_person_audio_listening.xlsx`
  (same clips, same order). Annotator 2's labels map to annotator 1's: `Own voice` -> `own_voice`,
  `Other speech` -> `other_speech`, `Music only` -> `music_only`.
- **Gold error classes.** The discrepancies are recomputed from `results/v12_merge/qa/qa_kg_v1.2_kg.json` and
  `QA/QA_gold.json` with the exact matching of `QA/evaluate_qa.py` (lower-cased answer sets after
  `flatten_answers` and `normalize_value`); the two answer columns list the set differences, joined by ` | `.
  The class comes from three places: the {from_d} discrepancies that also appear in annotator 1's classification
  of the v1.1 answers (`D_seed_gold_error_classes.xlsx`) take that class; the 4 release dates take
  `release-date rule` (the gold date is the full date that `data/kg/v1.2/date_year_mismatch.tsv` drops, the graph
  keeps the year); the 2 alternate names take `gold annotation error` (Claude, 22 Nov).

## Adjudication rule

Annotator 1 judged every retrieved link; annotator 2 judged the 50-link sample. Where the two disagree on a sample
link ({disagreements} links), the link was re-examined and the adjudicated label (`A_adjudicated.csv`, with its
rationale) replaces annotator 1's; every other link keeps annotator 1's label. The kappa is computed **before**
adjudication. `adjudicated` is the final label of every judged link.

**The link sample is stratified, not proportional:** it holds 15 of the 19 links annotator 1 marked incorrect and
35 of the 129 marked correct, so it over-represents incorrect links; the kappa and raw agreement describe this
sample, not the full set.

## Results

| Quantity | Value |
|---|---|
| Links, agreement sample | kappa {lk:.3f}; raw agreement {lraw}/{ln}; YY {YY}, YN {YN}, NY {NY}, NN {NN} (annotator 1 rows) |
| Clips | kappa {ck:.3f}; raw agreement {craw}/{cn} |
| Links after adjudication | correct {correct}, incorrect {incorrect} of {retrieved} retrieved; fallback links {fallback}, of which {fallback_correct} correct; in the released graph {in_graph} |
| Incorrect-link categories | different track {cat_dt}, cover version {cat_cv}, fan upload {cat_fu}, other {cat_ot} |
| Context tier | titles {t_c}/{t_n}; release dates {r_c}/{r_n}; cast roles {c_c}/{c_n}; title types: {tv_s} TV series, {tv_m} TV movies, {tv_none} with no type shown (feature films) |
| Error classes | missing in source {e_mis}, extraction error {e_ext}, release-date rule {e_rdr}, surface mismatch {e_sur}, gold annotation error {e_gold}; total {errors} |

Notes:
- The soundtrack sheet has {rows_with_link} rows with a link; one of them (tt0796366, "Future Blues") was not judged,
  so {retrieved} links are judged. One URL is linked to two tracks of tt0266697, so the {rows_with_link} links are
  {distinct_links} distinct links; {in_graph} of these are in the released graph (the two others are unmatched IMDb
  entries, rule 6 of the merge handover: {not_in_graph}).
- All {fallback} fallback links were marked correct by annotator 1; adjudication turned one of them
  (The Father, "Cold Wind Var. 1 - Day 2") to incorrect.
- Every title type in the sample is asserted as "Movie (feature film)" in IMDB4M; the title-type row counts what
  the IMDb page shows.

## Discrepancies of D absent from v1.2

These {n_absent} discrepancies of the v1.1 answers (in `D_seed_gold_error_classes.xlsx`) no longer occur with the
v1.2 graph, where HTML entities are decoded; they are not in `gold_error_classes.csv`:

| Movie | Question | Class (annotator 1) |
|---|---|---|
{absent_rows}

## Not exported

Annotator names; annotator 2's tools and their browser profile; the MP3 clips; the LLM reasoning text of
`reports/validation/soundtrack_links.xlsx`; synopsis text; the free-text notes of the annotators other than the
two notes of task B; the kit's private files themselves. The script scans its outputs for these before exiting.
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kit", type=Path, help="the annotation kit folder")
    ap.add_argument("--soundtrack-sheet", type=Path, default=REPO / "reports/validation/soundtrack_links.xlsx")
    ap.add_argument("--kg", type=Path, default=REPO / "data/kg/v1.2/imdb_kg_v1.2.ttl.gz")
    ap.add_argument("--qa-kg", type=Path, default=REPO / "results/v12_merge/qa/qa_kg_v1.2_kg.json")
    ap.add_argument("--gold", type=Path, default=REPO / "QA/QA_gold.json")
    ap.add_argument("--date-mismatch", type=Path, default=REPO / "data/kg/v1.2/date_year_mismatch.tsv")
    ap.add_argument("--out-dir", type=Path, default=REPO / "results/w6")
    args = ap.parse_args(argv)
    t0 = time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    kit, out = args.kit.resolve(), args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    links, link_stats = export_links(kit, args.soundtrack_sheet, args.kg)
    facts, context_stats = export_context(kit)
    clips, clip_stats, a1_clips = export_clips(kit)
    errors, error_stats, absent = export_errors(args.qa_kg, args.gold, kit, args.date_mismatch)
    files = {"soundtrack_links_judgements.csv": links, "context_tier_facts.csv": facts,
             "person_audio_listening.csv": clips, "gold_error_classes.csv": errors}
    for name, rows in files.items():
        write_csv(out / name, rows)

    values = {"links": link_stats, "clips": clip_stats, "context_tier": context_stats,
              "error_classes": {**error_stats, "D_absent_from_v12_list": absent}}
    checks = check(values)
    agreement = {**values, "checks_against_paper": checks}
    (out / "agreement.json").write_text(json.dumps(agreement, indent=2, ensure_ascii=False) + "\n")

    after, sample, per = link_stats["after_adjudication"], link_stats["agreement_sample"], context_stats["per_fact_type"]
    cats, tt, ec = after["incorrect_categories"], context_stats["title_types_on_imdb_after_recheck"], error_stats["classes"]
    conf = sample["confusion_annotator1_annotator2"]
    readme = README.format(
        tracks=len(links), facts=len(facts), clips=len(clips), errors=len(errors), fallback=after["fallback"],
        from_d=error_stats["from_D"], disagreements=sample["disagreements_adjudicated"],
        lk=sample["kappa"], lraw=sample["raw_agreement"], ln=sample["n"], **conf,
        ck=clip_stats["kappa"], craw=clip_stats["raw_agreement"], cn=clip_stats["n"],
        correct=after["correct"], incorrect=after["incorrect"], retrieved=after["retrieved_judged"],
        fallback_correct=after["fallback_correct"], in_graph=after["distinct_links_in_released_graph"],
        cat_dt=cats["different track"], cat_cv=cats["cover version"], cat_fu=cats["fan upload"], cat_ot=cats["other"],
        t_c=per["title"]["correct"], t_n=per["title"]["correct"] + per["title"]["incorrect"],
        r_c=per["release date"]["correct"], r_n=per["release date"]["correct"] + per["release date"]["incorrect"],
        c_c=per["cast role"]["correct"], c_n=per["cast role"]["correct"] + per["cast role"]["incorrect"],
        tv_s=tt.get("TV Series", 0), tv_m=tt.get("TV Movie", 0), tv_none=tt.get("no type shown", 0),
        e_mis=ec["missing in source"], e_ext=ec["extraction error"], e_rdr=ec["release-date rule"],
        e_sur=ec["surface mismatch"], e_gold=ec["gold annotation error"],
        rows_with_link=after["rows_with_link"], distinct_links=after["distinct_links"],
        not_in_graph=", ".join(after["links_not_in_released_graph"]), n_absent=len(absent),
        absent_rows="\n".join(f"| {a['movie_id']} | {a['question']} | {a['class']} |" for a in absent),
    )
    (out / "README.md").write_text(readme)

    outputs = [out / n for n in (*files, "agreement.json", "README.md")]
    gold = json.loads(args.gold.read_text())
    plots = {str(v)[:60].lower() for m in gold.values() for v in flatten_answers(m.get("What is the plot of the movie?"))
             if len(str(v)) >= 60}
    leaks = {p.name: [s for s in LEAK_STRINGS if s in p.read_text(encoding="utf-8")]
             + ["synopsis text"] * any(f in p.read_text(encoding="utf-8").lower() for f in plots) for p in outputs}
    leaks = {k: v for k, v in leaks.items() if v}
    kit_inputs = [kit / PRIVATE / "A_key.csv", kit / "A_audio_links_annotation.xlsx", kit / "A_adjudicated.csv",
                  kit / "E_annotator1_error_categories.xlsx", kit / "B_context_tier_verification.xlsx",
                  kit / "B_title_type_recheck.csv", a1_clips, kit / "C_person_audio_listening.xlsx",
                  kit / "D_seed_gold_error_classes.xlsx"]
    kit_label = lambda p: "annotation_kit/" + ("private/W2_listening_annotator1.csv" if p == a1_clips else  # noqa: E731
                                               str(p.relative_to(kit)).replace(PRIVATE, "private"))
    manifest = {
        "task": "w6-results",
        "git_commit": git_commit(),
        "command": "python3 -m scripts.analysis.w6_export <annotation_kit> "
                   + " ".join((argv if argv is not None else sys.argv[1:])[1:]),
        "inputs": [{"path": kit_label(p), "sha256": sha256(p)} for p in kit_inputs]
                  + [{"path": rel(p), "sha256": sha256(p)} for p in
                     (args.soundtrack_sheet, args.kg, args.qa_kg, args.gold, args.date_mismatch)],
        "outputs": [rel(p) for p in outputs],
        "seeds": {"global": None, "note": "deterministic; no randomness"},
        "machine": "laptop",
        "gpu": "none",
        "started": started,
        "runtime_seconds": round(time.time() - t0, 1),
        "library_versions": {"python": platform.python_version(), "openpyxl": openpyxl.__version__},
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    for k, v in checks.items():
        print(f"{'ok  ' if v['ok'] else 'DIFF'} {k}: got {v['got']} expected {v['expected']}")
    if leaks:
        print("LEAKS:", leaks)
    ok = all(v["ok"] for v in checks.values()) and not leaks
    print("CHECKS:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
