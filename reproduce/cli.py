"""Reproduce the numbers of the IMDB4M paper from the Zenodo package.

    python -m reproduce --package <dir> [--quick] [--shacl] [--out <dir>] [--download]

``<dir>`` is the folder of the downloaded package, with the flat Zenodo file names or with the folder layout restored
by ``restore_layout.py``. Every file is checked against the package's ``MANIFEST.sha256`` before it is read. Each step
runs in its own process (CPU only, seed 0) and writes its values to ``<out>/steps/<step>.json``; the values are then
compared with ``reproduce/expected.json`` and written to ``<out>/report.md`` and ``<out>/report.json``. The exit code
is 0 only if every value that was checked passes.

``--quick`` skips the bootstrap intervals, the linear probe and the SHACL validation; ``--shacl`` adds the SHACL
validation (about 30 minutes and 6 GB of memory). ``--download`` fetches missing package files from Zenodo; it is the
only network access and is off by default.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from reproduce import compare
from reproduce.package import DOI, GRAPH_SHA256, REPO, Package, PackageError

EXPECTED = Path(__file__).resolve().parent / "expected.json"
ZENODO_RECORD = DOI.rsplit(".", 1)[1]
STEPS = {
    "graph": ("reproduce.steps.graph", "run"),
    "cqs": ("reproduce.steps.cqs", "run"),
    "validation": ("reproduce.steps.validation", "run"),
    "lift_movies": ("reproduce.steps.lift", "run_movies"),
    "lift_persons": ("reproduce.steps.lift", "run_persons"),
    "appendix_b": ("reproduce.steps.appendix_b", "run"),
    "seed": ("reproduce.steps.seed", "run"),
    "relations": ("reproduce.steps.relations", "run"),
    "shacl": ("reproduce.steps.shacl", "run"),
}
SECTION_ORDER = ("Section 5", "Section 6", "Section 7", "Section 7.4", "Appendix B")


def jsonable(v):
    import numpy as np

    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def run_step(name: str, package: Path, out: Path, modes: set) -> int:
    """Body of the child process of one step."""
    t0 = time.time()
    path = out / "steps" / f"{name}.json"
    module, fn = STEPS[name]
    pkg = Package(package, cache=out / "sha256_cache.json")
    pkg.check_graph()
    result: Dict = {"step": name, "modes": sorted(modes)}
    try:
        values = getattr(importlib.import_module(module), fn)(pkg, out, modes)
        result["values"] = {k: jsonable(v) for k, v in values.items()}
        result["error"] = None
    except Exception:
        result["values"] = {}
        result["error"] = traceback.format_exc()
    result["runtime_seconds"] = round(time.time() - t0, 1)
    path.write_text(json.dumps(result, indent=1, default=str) + "\n")
    return 0 if result["error"] is None else 1


def download(package: Path) -> None:
    """Fetch the files of the Zenodo record that are missing from ``package`` (public download, no credentials)."""
    import urllib.request

    package.mkdir(parents=True, exist_ok=True)
    base = f"https://zenodo.org/records/{ZENODO_RECORD}/files/"
    if not (package / "MANIFEST.sha256").is_file():
        urllib.request.urlretrieve(base + "MANIFEST.sha256?download=1", package / "MANIFEST.sha256")
    if not (package / "restore_layout.py").is_file():
        urllib.request.urlretrieve(base + "restore_layout.py?download=1", package / "restore_layout.py")
    pkg = Package(package)
    for e in pkg.entries.values():
        if pkg.rl.locate(package, e) is None:
            print(f"downloading {e.flat} ({e.size:,} bytes)", flush=True)
            urllib.request.urlretrieve(base + e.flat + "?download=1", package / e.flat)


def fmt_seconds(s: float) -> str:
    return f"{s:.0f} s ({s / 60:.1f} min)"


def write_reports(out: Path, rows: List[Dict], meta: Dict) -> None:
    s = compare.summary(rows)
    (out / "report.json").write_text(json.dumps({"meta": meta, "summary": s, "values": rows}, indent=1,
                                                default=str) + "\n")
    lines = ["# IMDB4M: reproduction report", "",
             f"- Package: `{meta['package_name']}` ({meta['layout']} layout), graph SHA-256 `{meta['graph_sha256']}`",
             f"- Mode: {meta['mode']}; started {meta['started']}; runtime {fmt_seconds(meta['runtime_seconds'])}",
             f"- Checked {s['checked']}: {s['pass']} passed, {s['fail']} failed, {s['missing']} missing; "
             f"{s['skipped']} skipped (not run in this mode)",
             f"- Result: **{'PASS' if s['fail'] == 0 and s['missing'] == 0 else 'FAIL'}**", "",
             "| Step | Runtime | Status |", "|---|---:|---|"]
    for name, st in meta["steps"].items():
        lines.append(f"| {name} | {fmt_seconds(st['runtime_seconds'])} | {'error' if st['error'] else 'ok'} |")
    for name, st in meta["steps"].items():
        if st["error"]:
            lines += ["", f"Error in step `{name}`:", "", "```", st["error"].strip(), "```"]
    failures = [r for r in rows if r["status"] in ("fail", "missing")]
    if failures:
        lines += ["", "## Values that differ", "", "| Key | Paper | Reproduced | Tolerance | Status |",
                  "|---|---:|---:|---:|---|"]
        lines += [f"| `{r['key']}` | {r['paper']} | {compare.fmt_reproduced(r) or ''} | {r['tolerance']:g} | "
                  f"{r['status']} |" for r in failures]
    sections = sorted({r["section"] for r in rows},
                      key=lambda x: (SECTION_ORDER.index(x) if x in SECTION_ORDER else len(SECTION_ORDER), x))
    for section in sections:
        rs = [r for r in rows if r["section"] == section]
        ss = compare.summary(rs)
        lines += ["", f"## {section}", "",
                  f"{ss['checked']} checked, {ss['pass']} passed, {ss['fail']} failed, {ss['missing']} missing, "
                  f"{ss['skipped']} skipped.", "",
                  "| Key | Paper | Reproduced | Tolerance | Status |", "|---|---:|---:|---:|---|"]
        for r in rs:
            lines.append(f"| `{r['key']}` | {r['paper']} | {compare.fmt_reproduced(r) or ''} | "
                         f"{r['tolerance'] + r.get('source_rounding', 0.0):g} | {r['status']} |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m reproduce", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", type=Path, required=True, help="folder of the Zenodo package (flat or restored)")
    ap.add_argument("--quick", action="store_true", help="skip the bootstrap intervals, the probe and SHACL")
    ap.add_argument("--shacl", action="store_true", help="also run the SHACL validation")
    ap.add_argument("--out", type=Path, default=Path("reproduce_out"), help="output folder (default reproduce_out)")
    ap.add_argument("--download", action="store_true", help="download missing package files from Zenodo")
    ap.add_argument("--steps", default="", help="comma-separated subset of the steps (default: all)")
    ap.add_argument("--step", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--modes", default="", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    out = args.out.resolve()
    if args.step:
        return run_step(args.step, args.package, out, set(args.modes.split(",")))

    if args.download:
        download(args.package)
    try:
        pkg = Package(args.package, cache=None)
        pkg.check_graph()
    except PackageError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    modes = {"quick"} if args.quick else {"quick", "bootstrap", "probe"}
    if args.shacl:
        modes.add("shacl")
    steps = [s for s in STEPS if s != "shacl" or args.shacl]
    if args.steps:
        wanted = [s.strip() for s in args.steps.split(",") if s.strip()]
        unknown = set(wanted) - set(STEPS)
        if unknown:
            print(f"error: unknown steps {sorted(unknown)}", file=sys.stderr)
            return 2
        steps = [s for s in steps if s in wanted]
    (out / "steps").mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t0 = time.time()
    env = dict(os.environ, PYTHONHASHSEED="0", CUDA_VISIBLE_DEVICES="", TQDM_DISABLE="1")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO), env.get("PYTHONPATH", "")) if p)
    reproduced: Dict = {}
    step_meta: Dict = {}
    for name in steps:
        print(f"[{datetime.now().strftime('%H:%M:%S')}] {name} ...", flush=True)
        ts = time.time()
        rc = subprocess.call([sys.executable, "-m", "reproduce.cli", "--step", name, "--package",
                              str(args.package.resolve()), "--out", str(out), "--modes", ",".join(sorted(modes))],
                             cwd=REPO, env=env)
        path = out / "steps" / f"{name}.json"
        if path.is_file():
            res = json.loads(path.read_text())
        else:
            res = {"values": {}, "error": f"the step process exited with code {rc} without writing {path.name}",
                   "runtime_seconds": round(time.time() - ts, 1)}
        reproduced.update(res["values"])
        step_meta[name] = {"runtime_seconds": res["runtime_seconds"], "error": res["error"], "values": len(res["values"])}
        print(f"    {len(res['values'])} values, {fmt_seconds(res['runtime_seconds'])}"
              + (" ERROR" if res["error"] else ""), flush=True)

    expected = json.loads(EXPECTED.read_text())
    ran = set(modes)
    entries = expected["values"]
    if args.steps:
        entries = [e for e in entries if e["step"] in steps]
    rows = compare.compare_all(entries, reproduced, ran)
    import numpy
    import rdflib
    import sklearn

    meta = {"package_name": args.package.resolve().name, "layout": pkg.layout, "graph_sha256": GRAPH_SHA256,
            "doi": DOI, "mode": ("quick" if args.quick else "full") + (" + SHACL" if args.shacl else ""),
            "started": started, "runtime_seconds": round(time.time() - t0, 1), "steps": step_meta,
            "expected_from": expected["meta"],
            "versions": {"python": platform.python_version(), "numpy": numpy.__version__,
                         "scikit-learn": sklearn.__version__, "rdflib": rdflib.__version__},
            "not_reproduced": expected.get("not_reproduced", [])}
    write_reports(out, rows, meta)
    s = compare.summary(rows)
    print(f"checked {s['checked']}: {s['pass']} passed, {s['fail']} failed, {s['missing']} missing; "
          f"{s['skipped']} skipped; {fmt_seconds(meta['runtime_seconds'])}. Report: {out / 'report.md'}")
    return 0 if s["fail"] == 0 and s["missing"] == 0 and not any(m["error"] for m in step_meta.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
