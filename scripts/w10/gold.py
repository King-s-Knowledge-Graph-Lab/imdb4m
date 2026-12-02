#!/usr/bin/env python3
"""W10 Part E1: the gold standard. Its Q6 answers ("What is the plot of the movie?") are IMDb text.

    python -m scripts.w10.gold prepare     # before `paraphrase full`: the Q6 answers that are not graph originals
    python -m scripts.w10.gold map         # after `paraphrase finalize`: the mapped gold of the package
    python -m scripts.w10.gold evaluate    # after Part D1: the gold evaluation on the new graph

``prepare`` writes ``<private>/gold_extra.json`` (the Q6 answers of ``QA/QA_gold.json`` that are no original of
the graph; ``paraphrase full`` sends them with the same procedure) and the marker ``gold_prepare``; it reports
counts only.

``map`` writes ``results/w10/QA_gold_mapped.json``: ``QA/QA_gold.json`` with every Q6 answer replaced by its
paraphrase (an original kept as a fact, ``kept_shared``, stays). No other answer changes. It checks that no Q6
answer is left an original and that every other answer is unchanged. Marker ``gold_map``. The original
``QA/QA_gold.json`` stays in this repository and is never released; the package takes the mapped copy.

``evaluate`` runs the QA extractor on the new graph and ``QA/evaluate_qa.py`` against the mapped gold, as
``scripts/v12/qa_v12.py`` did for the v1.2 graph, and compares the overall EM and F1 with that run (EM 94.44,
F1 98.44): ``results/w10/qa/`` (``evaluation_results_w10.csv``, ``qa_summary.json``). The predictions hold the new
texts only; they stay in the results folder because they are of the released graph. Marker ``gold_eval``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.w10 import common as c  # noqa: E402

GOLD = REPO / "QA" / "QA_gold.json"
PLOT_Q = "What is the plot of the movie?"
EXPECTED = {"Exact Match Rate": 0.9444444444444444, "F1 (Exact)": 0.9844322344322345}
GOLD_EXTRA = "gold_extra.json"
MAPPED = c.RESULTS / "QA_gold_mapped.json"
V12_PRED = REPO / "results" / "v12_merge" / "qa" / "qa_kg_v1.2_kg.json"


def plot_answers(gold: Dict) -> Dict[str, list]:
    return {tt: list(v.get(PLOT_Q, [])) for tt, v in gold.items()}


def prepare(gold: Dict, originals: set) -> Dict:
    answers = [a for v in plot_answers(gold).values() for a in v]
    extra = sorted({a for a in answers if a not in originals and a.strip()})
    return {"answers": len(answers), "originals_of_the_graph": sum(1 for a in answers if a in originals),
            "not_in_graph": len(extra), "texts": extra}


def map_gold(gold: Dict, new_of: Dict[str, str], kept: set) -> Dict:
    """``gold`` with the Q6 answers replaced through ``new_of`` (original -> new)."""
    out = json.loads(json.dumps(gold))
    missing = []
    for tt, v in out.items():
        if PLOT_Q not in v:
            continue
        mapped = []
        for a in v[PLOT_Q]:
            if a in kept or not a.strip():
                mapped.append(a)
            elif a in new_of:
                mapped.append(new_of[a])
            else:
                missing.append(tt)
                mapped.append(a)
        v[PLOT_Q] = mapped
    if missing:
        raise SystemExit(f"{len(missing)} Q6 answers have no paraphrase (run `gold prepare` before `paraphrase full`)")
    return out


def map_checks(gold: Dict, mapped: Dict, originals: set, kept: set) -> Dict:
    other_same = all(gold[tt][q] == mapped[tt][q] for tt in gold for q in gold[tt] if q != PLOT_Q)
    left = sum(1 for v in plot_answers(mapped).values() for a in v if a in originals and a not in kept)
    changed = sum(1 for tt in gold for a, b in zip(gold[tt].get(PLOT_Q, []), mapped[tt].get(PLOT_Q, [])) if a != b)
    return {"movies": len(gold), "q6_answers_changed": changed, "q6_answers_left_original": left,
            "other_answers_unchanged": other_same, "same_movies_and_questions":
                {tt: sorted(v) for tt, v in gold.items()} == {tt: sorted(v) for tt, v in mapped.items()}}


def cmd_prepare(args, root: Path) -> int:
    from scripts.w10.scope import load_scope

    scope = load_scope(args.kg, root)
    originals = {u["text"] for u in scope.units.values()}
    rep = prepare(json.loads(args.gold.read_text(encoding="utf-8")), originals)
    c.atomic_write_json(root / GOLD_EXTRA, {"source": c.rel(args.gold), "gold_sha256": c.sha256_file(args.gold),
                                            "question": PLOT_Q, "texts": rep["texts"]})
    counts = {k: v for k, v in rep.items() if k != "texts"}
    c.write_marker("gold_prepare", {**counts, "gold_extra_sha256": c.sha256_file(root / GOLD_EXTRA)}, root)
    print(json.dumps(counts, indent=1))
    return 0


def cmd_map(args, root: Path) -> int:
    from scripts.w10.mapping import load_mapping

    m = load_mapping(root)
    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    new_of = {e["original"]: e["new"] for e in m["entries"]}
    kept = {e["original"] for key in ("kept_shared", "kept_short") for e in m.get(key, [])}
    mapped = map_gold(gold, new_of, kept)
    checks = map_checks(gold, mapped, set(new_of), kept)
    ok = (checks["q6_answers_left_original"] == 0 and checks["other_answers_unchanged"]
          and checks["same_movies_and_questions"])
    if not ok:
        raise SystemExit(f"gold mapping check failed: {checks}")
    c.atomic_write_text(args.out, json.dumps(mapped, indent=4, ensure_ascii=False) + "\n")
    summary = {"gold_original_sha256": c.sha256_file(args.gold), "gold_mapped": c.rel(args.out),
               "gold_mapped_sha256": c.sha256_file(args.out), "checks": checks,
               "mapping_sha256": c.read_marker("mapping", root)["mapping_sha256"]}
    c.atomic_write_json(c.RESULTS / "gold_map.json", summary)
    c.write_marker("gold_map", summary, root)
    print(json.dumps(summary, indent=1))
    return 0


def evaluate(kg: Path, gold_path: Path, out: Path) -> Dict:
    from scripts.utils.kg_io import load_kg
    from scripts.v12.qa_v12 import qa_answers_kg, run_evaluation

    out.mkdir(parents=True, exist_ok=True)
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    g = load_kg(kg)
    pred = qa_answers_kg(g, sorted(gold), "v1.2")
    pred_path = out / "qa_kg_w10.json"
    c.atomic_write_text(pred_path, json.dumps(pred, indent=2, ensure_ascii=False) + "\n")
    rows = run_evaluation(pred_path, gold_path, out / "evaluation_results_w10.csv", out / "evaluate_qa_w10.log")
    overall = rows["OVERALL"]
    cmp = {k: {"expected": v, "got": float(overall[k]), "equal": abs(float(overall[k]) - v) < 1e-12}
           for k, v in EXPECTED.items()}
    split = {"w10": {"split": item_counts(pred_path, gold_path), "plot_unsplit": item_counts(pred_path, gold_path, True)}}
    if V12_PRED.exists():
        split["v1.2"] = {"split": item_counts(V12_PRED, GOLD), "plot_unsplit": item_counts(V12_PRED, GOLD, True)}
    return {"overall": overall, "plot": rows.get(PLOT_Q), "against_v12": cmp, "comma_split": split,
            "passed": all(x["equal"] for x in cmp.values())}


def item_counts(pred_path: Path, gold_path: Path, plot_unsplit: bool = False) -> Dict:
    """The OVERALL counts of ``QA/evaluate_qa.py``, which splits every string answer at its commas; with
    ``plot_unsplit`` each plot answer counts as one item. The plot is a free text, so its item count follows the
    commas of the text."""
    sys.path.insert(0, str(REPO / "QA"))
    import evaluate_qa as e

    pred, gold = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (pred_path, gold_path))
    m = e.QuestionMetrics(question="OVERALL")
    plot_items = 0
    for mid, g in gold.items():
        for q, ga in g.items():
            pa = pred.get(mid, {}).get(q)
            if q == PLOT_Q and plot_unsplit:
                p_items = [pa] if isinstance(pa, str) else list(pa or [])
                g_items = [ga] if isinstance(ga, str) else list(ga or [])
            else:
                p_items, g_items = e.flatten_answers(pa), e.flatten_answers(ga)
            plot_items += len(g_items) if q == PLOT_Q else 0
            e.evaluate_answers(p_items, g_items, m)
    return {"exact_match_rate": m.exact_match_rate, "f1_exact": m.f1, "predicted_items": m.total_predicted,
            "gold_items": m.total_gold, "plot_gold_items": plot_items}


def cmd_evaluate(args, root: Path) -> int:
    graph = c.require_marker("graph", root)
    c.require_marker("gold_map", root)
    if c.sha256_file(args.kg) != graph["kg_sha256_new"]:
        raise SystemExit(f"{args.kg} is not the new graph of Part D1")
    rep = evaluate(args.kg, args.out, c.RESULTS / "qa")
    rep.update({"kg_sha256": graph["kg_sha256_new"], "gold": c.rel(args.out), "gold_sha256": c.sha256_file(args.out),
                "git_commit": c.git_commit(), "created": c.now()})
    c.atomic_write_json(c.RESULTS / "qa" / "qa_summary.json", rep)
    for k, v in rep["against_v12"].items():
        print(f"{k}: {v['got']:.4f} (v1.2 {v['expected']:.4f}) {'OK' if v['equal'] else 'DIFFERS'}")
    for run, s in rep["comma_split"].items():
        print(f"{run}: plot gold items {s['split']['plot_gold_items']}, F1 {s['split']['f1_exact']:.4f}; "
              f"each plot one item: F1 {s['plot_unsplit']['f1_exact']:.4f} "
              f"({s['plot_unsplit']['predicted_items']} predicted, {s['plot_unsplit']['gold_items']} gold items)")
    c.write_marker("gold_eval", {"passed": rep["passed"], "against_v12": rep["against_v12"]}, root)
    return 0 if rep["passed"] else 1


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("prepare", "map", "evaluate"))
    ap.add_argument("--kg", type=Path, default=c.KG)
    ap.add_argument("--gold", type=Path, default=GOLD)
    ap.add_argument("--out", type=Path, default=MAPPED, help="the mapped gold")
    args = ap.parse_args(argv)
    root = c.private_dir()
    return {"prepare": cmd_prepare, "map": cmd_map, "evaluate": cmd_evaluate}[args.command](args, root)


if __name__ == "__main__":
    sys.exit(main())
