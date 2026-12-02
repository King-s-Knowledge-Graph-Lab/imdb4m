#!/usr/bin/env python3
"""W10 Parts E2 and E3: regenerate from the new graph everything that shows its text, and check what must not
change.

    python -m scripts.w10.regenerate <step> [<step> ...]     # or: all (every step not done yet, in this order)

Steps (each has its marker ``regen_<step>``; a done step is skipped, ``--force`` reruns it):

``refs``       the SHA-256 of the current graph in ``scripts/shacl/validate.py`` (``KG_SHA256``) and in
               ``scripts/runs/v12_embeddings.sh`` and ``v12_rotate.sh`` (``KG_GZ_SHA256``), and a line in
               ``WORKFLOW.md``; the old SHA of the earlier results stays where it documents them;
``appendix``   ``python -m scripts.w7.appendix_f_export`` on the new graph (``results/w7/appendix_f_titanic.ttl``);
               it must still have 333 triples and the same predicate counts;
``guide``      ``python -m scripts.w7.query_guide`` (``docs/query_guide.md``);
``tutorials``  the outputs of the cells of ``tutorials/*.ipynb`` that show an original text or a username
               (``release.text_needles``) are cleared; nothing else of a notebook changes;
``void``       ``python -m scripts.w7.void_ttl --check``: its statistics must be unchanged;
``cq``         ``python -m scripts.w7.cq_expected_counts`` into ``results/w10/cq/`` (it fails unless pyoxigraph and
               rdflib agree on every pair and 8,185 pairs are non-empty); the counts must be byte-identical to
               ``cq_tests/expected_counts.csv``;
``stats``      ``python -m scripts.v12.kg_stats_v12`` into ``results/w10/stats/``; every statistic must equal
               ``results/v12_merge/stats/kg_stats_v1.2.json`` (runtimes aside, floats to 1e-12), except the count of
               literals over 1,000 characters, which follows the lengths of the paraphrases and is reported;
``shacl``      (Part E3) ``python -m scripts.shacl.validate --out results/shacl/<date>_w10``; every count of
               ``summary.csv`` must equal the 2026-11-23 run.

Results: ``results/w10/regenerate.json`` (one entry per step).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.w10 import common as c  # noqa: E402

STEPS = ("refs", "appendix", "guide", "tutorials", "void", "cq", "stats", "shacl")
APPENDIX = REPO / "results/w7/appendix_f_titanic.ttl"
APPENDIX_CSV = REPO / "results/w7/appendix_f_titanic_predicates.csv"
APPENDIX_TRIPLES = 333
CQ_EXPECTED = REPO / "cq_tests/expected_counts.csv"
STATS_V12 = REPO / "results/v12_merge/stats/kg_stats_v1.2.json"
FLOAT_RTOL = 1e-12
TEXT_LENGTH_STATS = {"kg_statistics_raw.corner_cases.long_literals"}   # literals over 1,000 characters
SHACL_BASE = REPO / "results/shacl/2026-11-23/summary.csv"
SHACL_COLUMNS = ("severity", "focus_nodes_checked", "focus_nodes_failing", "results", "expected", "match")
STATS_IGNORE = {"label", "kg", "kg_path", "kg_sha256", "runtime_seconds", "started", "git_commit", "command"}
REF_FILES = {
    "scripts/shacl/validate.py": r'(KG_SHA256 = ")([0-9a-f]{64})(")',
    "scripts/runs/v12_embeddings.sh": r"(KG_GZ_SHA256=)([0-9a-f]{64})()",
    "scripts/runs/v12_rotate.sh": r"(KG_GZ_SHA256=)([0-9a-f]{64})()",
}
WORKFLOW_LINE = ("Since W10 (text substitution, `docs/handovers/HANDOVER_W10_text_substitution.md`) the v1.2 graph "
                 "has SHA-256 `{short}…`: its free texts are paraphrases and its review authors are pseudonymised; "
                 "every structure and count is that of `133b6366…` ([`results/w10/README.md`](results/w10/README.md)).")


def py(*args: str, check: bool = False, env: Optional[Dict[str, str]] = None) -> subprocess.CompletedProcess:
    import os

    print("$ " + " ".join(f"{k}={v}" for k, v in (env or {}).items()) + " python " + " ".join(args), flush=True)
    return subprocess.run([sys.executable, *args], cwd=REPO, check=check, env={**os.environ, **(env or {})})


def step_refs(new_sha: str, old_sha: str) -> Dict:
    out = {}
    for rel_path, rx in REF_FILES.items():
        p = REPO / rel_path
        text = p.read_text(encoding="utf-8")
        found = re.findall(rx, text)
        if len(found) != 1 or found[0][1] not in (old_sha, new_sha):
            raise SystemExit(f"{rel_path}: expected one reference to {old_sha[:8]}, found {found}")
        c.atomic_write_text(p, re.sub(rx, lambda m: m.group(1) + new_sha + m.group(3), text))
        out[rel_path] = {"old": found[0][1], "new": new_sha}
    wf = REPO / "WORKFLOW.md"
    lines = wf.read_text(encoding="utf-8").splitlines(keepends=True)
    line = WORKFLOW_LINE.format(short=new_sha[:8]) + "\n"
    if line not in lines:
        i = next(i for i, x in enumerate(lines) if old_sha[:8] in x and "country rename" in x)
        lines[i + 1:i + 1] = ["\n", line] if lines[i + 1].strip() else [line]
        c.atomic_write_text(wf, "".join(lines))
    out["WORKFLOW.md"] = {"line_added": True}
    return {"ok": True, "files": out}


def predicate_counts(path: Path) -> Dict[str, str]:
    rows = [r for r in csv.reader(l for l in path.read_text(encoding="utf-8").splitlines() if not l.startswith("#"))]
    return {r[0]: r[1] for r in rows[1:]}


def step_appendix(kg: Path) -> Dict:
    before = predicate_counts(APPENDIX_CSV)
    py("-m", "scripts.w7.appendix_f_export", "--kg", str(kg), "--out-dir", str(APPENDIX.parent), check=True)
    after = predicate_counts(APPENDIX_CSV)
    return {"ok": after == before and after.get("total") == str(APPENDIX_TRIPLES), "triples": after.get("total"),
            "predicate_counts_unchanged": after == before, "sha256": c.sha256_file(APPENDIX)}


def step_guide() -> Dict:
    before = (REPO / "docs/query_guide.md").read_text(encoding="utf-8").splitlines()
    py("-m", "scripts.w7.query_guide", check=True)
    after = (REPO / "docs/query_guide.md").read_text(encoding="utf-8").splitlines()
    changed = sum(1 for a, b in zip(before, after) if a != b) + abs(len(before) - len(after))
    return {"ok": True, "lines_changed": changed, "lines": len(after)}


def clear_text_outputs(nb: Dict, needles: Dict) -> List[int]:
    """Clear the outputs of every code cell whose outputs hold a needle; return the cell indices."""
    frags = needles["fragments"]
    names = [re.compile(r"(?<!\w)" + re.escape(u) + r"(?!\w)") for u in needles["usernames"]]
    cleared = []
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code" or not cell.get("outputs"):
            continue
        plain = "\n".join(_output_texts(cell["outputs"]))
        if any(f in plain for f in frags) or any(rx.search(plain) for rx in names):
            cell["outputs"] = []
            cell["execution_count"] = None
            cleared.append(i)
    return cleared


def _output_texts(outputs: List[Dict]) -> List[str]:
    out = []
    for o in outputs:
        if "text" in o:
            out.append("".join(o["text"]) if isinstance(o["text"], list) else str(o["text"]))
        for mime, v in (o.get("data") or {}).items():
            if mime.startswith("text/") or mime == "application/json":
                out.append("".join(v) if isinstance(v, list) else json.dumps(v, ensure_ascii=False))
    return out


def step_tutorials(needles: Dict) -> Dict:
    out = {}
    for p in sorted((REPO / "tutorials").glob("*.ipynb")):
        raw = p.read_text(encoding="utf-8")
        nb = json.loads(raw)
        cleared = clear_text_outputs(nb, needles)
        if cleared:
            indent = 1 if raw.startswith("{\n \"") else 2
            c.atomic_write_text(p, json.dumps(nb, indent=indent, ensure_ascii=False) + "\n")
        out[p.name] = {"cells_cleared": cleared}
    return {"ok": True, "notebooks": out}


def step_void() -> Dict:
    r = py("-m", "scripts.w7.void_ttl", "--check")
    return {"ok": r.returncode == 0, "exit_code": r.returncode}


def step_cq(kg: Path) -> Dict:
    out_dir = c.RESULTS / "cq"
    out = out_dir / "expected_counts.csv"
    r = py("-m", "scripts.w7.cq_expected_counts", "--kg", str(kg), "--out", str(out), "--results-dir", str(out_dir))
    same = out.exists() and out.read_bytes() == CQ_EXPECTED.read_bytes()
    return {"ok": r.returncode == 0 and same, "exit_code": r.returncode, "byte_identical": same,
            "sha256": c.sha256_file(out) if out.exists() else None}


def flatten(d, prefix=""):
    if isinstance(d, dict):
        for k, v in d.items():
            if k in STATS_IGNORE:
                continue
            yield from flatten(v, f"{prefix}{k}.")
    else:
        yield prefix.rstrip("."), d


def step_stats(kg: Path, plain_sha256: str) -> Dict:
    """``kg_stats_v12`` reads plain Turtle, as in the v1.2 run (``results/v12_merge/stats/run_manifest.json``)."""
    out_dir = c.RESULTS / "stats"
    plain = kg.with_suffix("") if kg.suffix == ".gz" else kg
    if c.sha256_file(plain) != plain_sha256:
        raise SystemExit(f"{plain} is not the plain Turtle of the new graph (marker 'graph')")
    py("-m", "scripts.v12.kg_stats_v12", "--kg", str(plain), "--label", "w10", "--out-dir", str(out_dir),
       check=True, env={"PYTHONHASHSEED": "0"})
    new = dict(flatten(json.loads((out_dir / "kg_stats_w10.json").read_text())))
    old = dict(flatten(json.loads(STATS_V12.read_text())))
    return compare_stats(old, new)


def same_value(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= FLOAT_RTOL * max(abs(a), abs(b))
    return a == b


def compare_stats(old: Dict, new: Dict) -> Dict:
    """Every statistic must be equal, except runtimes (``*_seconds``, not compared), floats within ``FLOAT_RTOL``
    (summation order), and the statistics of text length (``TEXT_LENGTH_STATS``), which follow the paraphrases and
    are reported."""
    keys = sorted(set(old) | set(new))
    timing = [k for k in keys if k.endswith("_seconds")]
    diff, text_length = {}, {}
    for k in keys:
        if k in timing or same_value(old.get(k), new.get(k)):
            continue
        (text_length if k in TEXT_LENGTH_STATS else diff)[k] = {"v1.2": old.get(k), "w10": new.get(k)}
    return {"ok": not diff, "compared": len(keys) - len(timing), "timings_not_compared": len(timing),
            "float_rtol": FLOAT_RTOL, "differences": diff, "text_length_statistics": text_length}


def shacl_rows(path: Path) -> Dict[str, Dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["shape_iri"]: {k: r[k] for k in SHACL_COLUMNS} for r in csv.DictReader(fh)}


def step_shacl() -> Dict:
    out = REPO / "results/shacl" / f"{date.today().isoformat()}_w10"
    py("-m", "scripts.shacl.validate", "--out", str(out.relative_to(REPO)), check=True)
    new, old = shacl_rows(out / "summary.csv"), shacl_rows(SHACL_BASE)
    diff = {s: {"2026-11-23": old.get(s), "w10": new.get(s)} for s in sorted(set(old) | set(new))
            if old.get(s) != new.get(s)}
    return {"ok": not diff, "out": c.rel(out), "shapes": len(new), "differences": diff}


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=(*STEPS, "all"))
    ap.add_argument("--kg", type=Path, default=c.KG)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    root = c.private_dir()
    graph = c.require_marker("graph", root)
    kg = args.kg.resolve()
    if c.sha256_file(kg) != graph["kg_sha256_new"]:
        raise SystemExit(f"{kg} is not the new graph of Part D1")
    steps = STEPS if "all" in args.steps else [s for s in STEPS if s in args.steps]
    report_path = c.RESULTS / "regenerate.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    needles = None
    failed = []
    for step in steps:
        if c.read_marker(f"regen_{step}", root) and not args.force:
            print(f"[{step}] done (marker); skipped")
            continue
        if step in ("tutorials",) and needles is None:
            from release.text_needles import load_needles

            needles = load_needles(root)
            if not needles:
                raise SystemExit("no W10 needles in the private folder")
        if step != "refs" and not c.read_marker("regen_refs", root):
            raise SystemExit("run the step refs first (the SHACL run checks the graph's SHA-256)")
        res = {"refs": lambda: step_refs(graph["kg_sha256_new"], graph["kg_sha256_old"]),
               "appendix": lambda: step_appendix(kg), "guide": step_guide,
               "tutorials": lambda: step_tutorials(needles), "void": step_void, "cq": lambda: step_cq(kg),
               "stats": lambda: step_stats(kg, graph["plain_sha256_new"]), "shacl": step_shacl}[step]()
        res["created"] = c.now()
        report[step] = res
        c.atomic_write_json(report_path, report)
        print(f"[{step}] {'OK' if res['ok'] else 'FAILED'}")
        if res["ok"]:
            c.write_marker(f"regen_{step}", {"result": {k: v for k, v in res.items() if k != "differences"}}, root)
        else:
            failed.append(step)
    if failed:
        print("failed: " + ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
