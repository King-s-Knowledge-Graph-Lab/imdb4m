"""W10 Part B, items 6–8: the original-to-paraphrase mapping, the manual check sheet and the final statistics.

    python -m scripts.w10.paraphrase finalize --thresholds results/w10/thresholds.json

Needs the markers ``full_v2`` (and ``manual_v2`` if the full run left manual cases). Checks that the mapping is one to
one: every text has exactly one paraphrase, no two texts share one, none equals an original of the scope or an
out-of-scope literal, none is empty or equal to its original. Writes, atomically:

* ``<private>/mapping.json``: every pair (original, new), with its type, round, source and the biography header
  kept verbatim (``kept_prefix``), and the strings kept as they are: ``kept_shared`` (facts of the graph) and
  ``kept_short`` (at most three words), both policy ``keep``;
* ``<private>/manual_check_50.csv``: 50 random pairs stratified by type (seed 0), columns ``type, original,
  paraphrase, same_facts (y/n), fluent (y/n), comment``, for the reviewer (a sheet that is filled in is kept, and its
  answers are counted in the summary);
* ``results/w10/paraphrase_stats.csv`` and the statistics section of ``results/w10/README.md`` (numbers only);
* ``results/w10/mapping_summary.json``: the SHA-256 of ``mapping.json`` and the counts.

Marker: ``mapping``.
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from . import common as c
from .scope import SHARED_POLICY, SHORT_MAX_WORDS, SHORT_POLICY, Scope, load_scope
from .store import Store

MAPPING_FILE = "mapping.json"
CHECK_SHEET = "manual_check_50.csv"
CHECK_SHEET_N = 50
CHECK_SHEET_HEADER = ["type", "original", "paraphrase", "same_facts (y/n)", "fluent (y/n)", "comment"]
STATS_BEGIN = "<!-- paraphrase-stats:begin -->"
STATS_END = "<!-- paraphrase-stats:end -->"


def accepted_pairs(store: Store, scope: Scope, keys: List[str]) -> Tuple[Dict[str, Dict], List[str]]:
    out, missing = {}, []
    for k in keys:
        st = store.text(k)
        a = st.accepted
        if not a:
            missing.append(k)
            continue
        u = scope.unit(k)
        out[k] = {"key": k, "type": u["type"], "types": u["types"], "original": u["text"], "new": a["text"].strip(),
                  "kept_prefix": scope.split(k)[0], "round": a["round"], "source": a["source"],
                  "model": a.get("model"), "in_graph": u.get("in_graph", True), "check": a["check"]}
    return out, missing


def bijection_checks(pairs: Dict[str, Dict], scope: Scope) -> Dict:
    new = Counter(p["new"] for p in pairs.values())
    originals = scope.originals()
    return {
        "texts": len(pairs),
        "new_texts_distinct": len(new) == len(pairs),
        "duplicate_new_texts": sum(v - 1 for v in new.values() if v > 1),
        "new_equal_to_an_original": sum(1 for p in pairs.values() if p["new"] in originals),
        "new_equal_to_an_out_of_scope_literal": sum(1 for p in pairs.values() if p["new"] in scope.outside_strings),
        "new_equal_to_own_original": sum(1 for p in pairs.values() if p["new"] == p["original"].strip()),
        "new_empty": sum(1 for p in pairs.values() if not p["new"]),
    }


def bijection_ok(b: Dict) -> bool:
    return b["new_texts_distinct"] and not any(b[k] for k in ("duplicate_new_texts", "new_equal_to_an_original",
                                                               "new_equal_to_an_out_of_scope_literal",
                                                               "new_equal_to_own_original", "new_empty"))


def stats_rows(pairs: Dict[str, Dict], max_rounds: int) -> List[Dict]:
    rows = []
    groups = defaultdict(list)
    for p in pairs.values():
        groups[p["type"]].append(p)
    for t in [*c.PARAPHRASE_TYPES, "all"]:
        ps = list(pairs.values()) if t == "all" else groups.get(t, [])
        if not ps:
            continue
        ch = [p["check"] for p in ps]
        rounds = Counter(p["round"] for p in ps if p["source"] == "api")
        rows.append({
            "type": t, "n": len(ps),
            "cosine_median": float(np.median([x["cosine"] for x in ch])),
            "cosine_p5": float(np.percentile([x["cosine"] for x in ch], 5)),
            "longest_run_median": float(np.median([x["longest_run"] for x in ch])),
            "longest_run_max": int(max(x["longest_run"] for x in ch)),
            "rouge_l_median": float(np.median([x["rouge_l_f1"] for x in ch])),
            "length_ratio_median": float(np.median([x["length_ratio"] for x in ch])),
            **{f"accepted_round_{r}": rounds.get(r, 0) for r in range(max_rounds + 1)},
            "regenerated": sum(v for r, v in rounds.items() if r > 0),
            "manual": sum(1 for p in ps if p["source"] == "manual"),
        })
    return rows


def check_sheet(pairs: Dict[str, Dict], n: int = CHECK_SHEET_N, seed: int = 0) -> List[List[str]]:
    rng = random.Random(seed)
    by_type = defaultdict(list)
    for k, p in sorted(pairs.items()):
        if p["in_graph"]:
            by_type[p["type"]].append(p)
    types = [t for t in c.PARAPHRASE_TYPES if by_type.get(t)]
    share = {t: n // len(types) + (1 if i < n % len(types) else 0) for i, t in enumerate(types)}
    rows = []
    for t in types:
        for p in rng.sample(by_type[t], min(share[t], len(by_type[t]))):
            rows.append([t, p["original"], p["new"], "", "", ""])
    return rows


def reviewed_sheet(path: Path, pairs: Dict[str, Dict]):
    """The answers of a check sheet the reviewer has filled in (number-only), or None if there is none to keep. A reviewed
    sheet is never overwritten; each of its pairs must still be a pair of the mapping."""
    import csv

    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not any((r.get("same_facts (y/n)") or "").strip() for r in rows):
        return None
    current = {(p["original"], p["new"]) for p in pairs.values()}
    stale = sum(1 for r in rows if (r["original"], r["paraphrase"]) not in current)
    if stale:
        raise SystemExit(f"{stale} pairs of the reviewed {path.name} are no longer in the mapping")
    yes = lambda col: sum(1 for r in rows if (r.get(col) or "").strip().lower() == "y")  # noqa: E731
    return {"reviewed": True, "pairs": len(rows), "by_type": dict(Counter(r["type"] for r in rows)),
            "same_facts_yes": yes("same_facts (y/n)"), "fluent_yes": yes("fluent (y/n)"),
            "comments": sum(1 for r in rows if (r.get("comment") or "").strip())}


def update_readme(path: Path, rows: List[Dict], header: List[str]) -> None:
    def fmt(v):
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    table = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    table += ["| " + " | ".join(fmt(r[h]) for h in header) + " |" for r in rows]
    block = f"{STATS_BEGIN}\n" + "\n".join(table) + f"\n{STATS_END}"
    text = path.read_text(encoding="utf-8") if path.exists() else f"# W10\n\n{STATS_BEGIN}\n{STATS_END}\n"
    if STATS_BEGIN not in text:
        text += f"\n{STATS_BEGIN}\n{STATS_END}\n"
    text = re.sub(re.escape(STATS_BEGIN) + ".*?" + re.escape(STATS_END), lambda m: block, text, flags=re.DOTALL)
    c.atomic_write_text(path, text)


def finalize(args, root: Path) -> int:
    run = c.PARAPHRASE_RUN
    full = c.require_marker(f"full_{run}", root)
    if full.get("manual"):
        c.require_marker(f"manual_{run}", root)
    scope = load_scope(args.kg, root)
    store = Store(root, run)
    keys = scope.to_paraphrase()
    pairs, missing = accepted_pairs(store, scope, keys)
    if missing:
        raise SystemExit(f"{len(missing)} texts have no accepted paraphrase")
    b = bijection_checks(pairs, scope)
    if not bijection_ok(b):
        raise SystemExit(f"the mapping is not one to one: {b}")
    kept = [{"key": k, "type": scope.units[k]["type"], "original": scope.units[k]["text"]} for k in sorted(scope.shared)]
    short = [{"key": k, "type": scope.unit(k)["type"], "original": scope.unit(k)["text"]} for k in scope.kept_short]
    mapping = {"kg_sha256": scope.kg_sha256, "policy_shared": SHARED_POLICY, "policy_short": SHORT_POLICY,
               "short_max_words": SHORT_MAX_WORDS, "created": c.now(),
               "entries": [{kk: v for kk, v in p.items() if kk != "check"} for _, p in sorted(pairs.items())],
               "kept_shared": kept, "kept_short": short}
    mpath = root / MAPPING_FILE
    c.atomic_write_json(mpath, mapping)
    sheet = reviewed_sheet(root / CHECK_SHEET, pairs)
    if sheet is None:
        c.atomic_write_csv(root / CHECK_SHEET, CHECK_SHEET_HEADER, check_sheet(pairs))
    if getattr(args, "thresholds", None):
        from .paraphrase import load_thresholds
        from .regen import accepted_under

        th = load_thresholds(args.thresholds)
        for k, p in pairs.items():
            p["check"] = accepted_under(scope, k, store.text(k).accepted, th)
    rows = stats_rows(pairs, max(args.rounds, max(p["round"] for p in pairs.values())))
    header = list(rows[0])
    out = args.out_dir
    c.atomic_write_csv(out / "paraphrase_stats.csv", header,
                       ([round(r[h], 6) if isinstance(r[h], float) else r[h] for h in header] for r in rows))
    update_readme(out / "README.md", rows, header)
    by_type = Counter(p["type"] for p in pairs.values())
    summary = {"mapping_sha256": c.sha256_file(mpath), "mapping_path": "<private>/" + MAPPING_FILE,
               "kg_sha256": scope.kg_sha256, "texts": len(pairs), "by_type": dict(by_type),
               "in_graph": sum(1 for p in pairs.values() if p["in_graph"]),
               "gold_only": sum(1 for p in pairs.values() if not p["in_graph"]),
               "kept_shared": len(kept), "kept_shared_by_type": dict(Counter(k["type"] for k in kept)),
               "kept_short": len(short), "kept_short_by_type": dict(Counter(k["type"] for k in short)),
               "bios_with_kept_header": sum(1 for p in pairs.values() if p["kept_prefix"]),
               "manual": sum(1 for p in pairs.values() if p["source"] == "manual"), "bijection": b,
               "by_stage": dict(Counter(store.text(k).accepted.get("stage") or p["source"] for k, p in pairs.items())),
               "check_sheet": sheet or {"reviewed": False},
               "requests_submitted": store.requests_submitted()}
    c.atomic_write_json(out / "mapping_summary.json", summary)
    c.write_marker("mapping", {"mapping_sha256": summary["mapping_sha256"], "texts": len(pairs)}, root)
    import json

    print(json.dumps(summary, indent=1))
    return 0


def load_mapping(root: Path) -> Dict:
    c.require_marker("mapping", root)
    m = c.read_marker("mapping", root)
    path = root / MAPPING_FILE
    if c.sha256_file(path) != m["mapping_sha256"]:
        raise SystemExit(f"{path} differs from the one the mapping marker records")
    import json

    return json.loads(path.read_text(encoding="utf-8"))
