#!/usr/bin/env python3
"""W10 Part F: the package and its reproduction. Never uploads anything.

    python -m scripts.w10.package build --embeddings ../imdb4m_code/embeddings_output/v1.2
    python -m scripts.w10.package checks
    python -m scripts.w10.package reproduce --public ../imdb4m_public

``build`` (marker ``package``) needs every marker of Parts B–E (``rotate``, ``text_audit``, ``gold_map``,
``gold_eval``, ``regen_*``). It runs ``release.make_bundle.run_v12`` into ``release/v1.2/`` and
``release/v1.2_flat/`` with two files replaced: ``gold/QA_gold.json`` is the mapped gold
(``results/w10/QA_gold_mapped.json``) and ``shapes/summary.csv`` and ``shapes/README.md`` come from the SHACL run
on the new graph (Part E3). The exclusion check of ``make_bundle`` includes the W10 needles. Report:
``results/w10/package_report.json``.

``checks`` (marker ``package_checks``): the checks of Section 5 of the W7c handover, as in ``results/w7c/README.md``:
the exclusion check on both layouts (in ``build``); ``sha256sum -c --strict MANIFEST.sha256`` in the flat layout;
``restore_layout.py --check`` in the flat layout (run as a script and with ``-m``), which must leave no subfolder;
``cp -al`` of the flat layout, ``restore_layout.py`` and ``--check``; from the restored layout the CQ suite
(8,273 passed), the lift-table cell notebook (77.5568 / 62.9119) and ``void_ttl --check`` with the VoID parse; and
the list of the files that differ from the previous package (``--previous``, by ``MANIFEST.sha256``), with their
SHA-256s. Report: ``results/w10/package_checks.json``.

``reproduce`` (marker ``reproduce``): in the public tree, sets the graph SHA-256 of ``reproduce/`` and the
"not reproduced" entry of the paraphrase statistics (``scripts.w10.public_tree.edit_reproduce``), rebuilds
``reproduce/expected.json`` from ``--exp`` (main), and runs ``python -m reproduce --quick`` and the full run on the
restored package (the full run with ``--shacl``, so that every value of ``expected.json`` is checked). Reports:
``results/w10/reproduce/``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.w10 import common as c  # noqa: E402

NEEDED = ("graph", "rotate", "text_audit", "gold_map", "gold_eval", "regen_refs", "regen_appendix", "regen_guide",
          "regen_tutorials", "regen_void", "regen_cq", "regen_stats", "regen_shacl")
PREVIOUS = REPO.parent / "imdb4m_w7c" / "release" / "v1.2"
CQ_PASSED = 8273
LIFT_CELL = ("77.5568", "62.9119")
REPRO_OUT = REPO.parent / "w10_reproduce_out"


def repo_files(shacl_dir: Path) -> Dict[str, Path]:
    from release import make_bundle as mb

    files = dict(mb.V12_REPO_FILES)
    files["gold/QA_gold.json"] = c.RESULTS / "QA_gold_mapped.json"
    files["shapes/summary.csv"] = shacl_dir / "summary.csv"
    files["shapes/README.md"] = shacl_dir / "README.md"
    return files


def cmd_build(args, root: Path) -> int:
    import logging

    from release import config as cfg
    from release import make_bundle as mb

    missing = [m for m in NEEDED if not c.read_marker(m, root)]
    if missing:
        raise SystemExit("missing markers: " + ", ".join(missing))
    graph = c.read_marker("graph", root)
    if c.sha256_file(c.KG) != graph["kg_sha256_new"]:
        raise SystemExit("data/kg/v1.2/imdb_kg_v1.2.ttl.gz is not the new graph")
    gm = c.read_marker("gold_map", root)
    if c.sha256_file(c.RESULTS / "QA_gold_mapped.json") != gm["gold_mapped_sha256"]:
        raise SystemExit("results/w10/QA_gold_mapped.json differs from the one the gold_map marker records")
    shacl_dir = REPO / c.read_marker("regen_shacl", root)["result"]["out"]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    report = mb.run_v12(args.package_dir.resolve(), args.embeddings.resolve(), link=True,
                        report_path=c.RESULTS / "package_report.json", flat_dir=args.flat_dir.resolve(),
                        metadata_path=cfg.V12_ZENODO_METADATA, repo_files=repo_files(shacl_dir))
    if report["graph_sha256"] != graph["kg_sha256_new"]:
        raise SystemExit("the package holds another graph")
    c.write_marker("package", {k: report[k] for k in ("files", "bytes", "graph_sha256", "manifest_sha256")}, root)
    print(json.dumps({k: report[k] for k in ("files", "bytes", "graph_sha256")}, indent=1))
    return 0


def sh(cmd: List[str], cwd: Path, env: Optional[Dict] = None, timeout: Optional[int] = None) -> Dict:
    print("$ " + " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env={**os.environ, **(env or {})},
                       timeout=timeout)
    return {"cmd": " ".join(cmd), "exit": p.returncode, "tail": (p.stdout + p.stderr)[-3000:]}


def manifest_entries(package: Path) -> Dict[str, Dict]:
    """``package``: a package folder or a saved copy of its ``MANIFEST.sha256``."""
    path = package if package.is_file() else package / "MANIFEST.sha256"
    lines = path.read_text(encoding="utf-8").splitlines()
    out, pending = {}, None
    for line in lines:
        if line.startswith("#> "):
            size, path = line[3:].split("  ", 1)
            pending = (path, int(size))
        elif line and not line.startswith("#") and pending:
            out[pending[0]] = {"bytes": pending[1], "sha256": line.split("  ", 1)[0]}
            pending = None
    return out


def changed_files(new: Path, old: Path) -> Dict:
    n, o = manifest_entries(new), manifest_entries(old)
    return {"changed": {p: {"old": o[p]["sha256"], "new": n[p]["sha256"]} for p in sorted(n) if p in o
                        and n[p]["sha256"] != o[p]["sha256"]},
            "added": sorted(set(n) - set(o)), "removed": sorted(set(o) - set(n)), "unchanged": sum(
                1 for p in n if p in o and n[p]["sha256"] == o[p]["sha256"])}


def cmd_checks(args, root: Path) -> int:
    c.require_marker("package", root)
    pkg, flat = args.package_dir.resolve(), args.flat_dir.resolve()
    restore = pkg.with_name(pkg.name + "_restore_check")
    res: Dict = {}
    res["sha256sum"] = sh(["sha256sum", "-c", "--strict", "MANIFEST.sha256"], flat)
    res["sha256sum"]["ok_lines"] = res["sha256sum"]["tail"].count(": OK")
    res["flat_check"] = sh([sys.executable, "restore_layout.py", "--check"], flat)
    res["flat_check_m"] = sh([sys.executable, "-m", "restore_layout", "--check"], flat)
    if restore.exists():
        shutil.rmtree(restore)
    res["cp_al"] = sh(["cp", "-al", str(flat), str(restore)], REPO)
    res["restore"] = sh([sys.executable, "restore_layout.py"], restore)
    res["restore_check"] = sh([sys.executable, "restore_layout.py", "--check"], restore)
    res["cq"] = sh([sys.executable, "-m", "pytest", "cq", "-q", "-p", "no:cacheprovider"], restore,
                   env={"IMDB4M_KG": "kg/imdb_kg_v1.2.ttl.gz"})
    m = re.search(r"(\d+) passed", res["cq"]["tail"])
    res["cq"]["passed"] = int(m.group(1)) if m else 0
    res["lift_cell"] = sh([sys.executable, "-m", "scripts.w7.run_lift_cell_notebook", "--no-manifest"], REPO,
                          env={"IMDB4M_PACKAGE": str(restore)})
    res["lift_cell"]["values_found"] = all(v in res["lift_cell"]["tail"] for v in LIFT_CELL)
    res["void"] = sh([sys.executable, "-m", "scripts.w7.void_ttl", "--check", "--out",
                      str(restore / "kg" / "void.ttl")], REPO)
    from rdflib import Graph, URIRef
    from rdflib.namespace import RDF, VOID

    from release import config as cfg

    gv = Graph().parse(restore / "kg" / "void.ttl", format="turtle")
    res["void"]["triples"] = len(gv)
    res["void"]["dataset_typed"] = (URIRef("https://doi.org/" + cfg.ZENODO_V12_VERSION_DOI), RDF.type,
                                    VOID.Dataset) in gv
    res["changed_files"] = changed_files(pkg, args.previous.resolve()) if args.previous.exists() else None
    res["flat_subfolders"] = sorted(p.name for p in flat.iterdir() if p.is_dir())
    ok = (res["sha256sum"]["exit"] == 0 and res["flat_check"]["exit"] == 0 and res["flat_check_m"]["exit"] == 0
          and not res["flat_subfolders"] and res["restore"]["exit"] == 0 and res["restore_check"]["exit"] == 0
          and res["cq"]["exit"] == 0 and res["cq"]["passed"] == CQ_PASSED and res["lift_cell"]["exit"] == 0
          and res["lift_cell"]["values_found"] and res["void"]["exit"] == 0 and res["void"]["dataset_typed"])
    res["ok"] = ok
    res["created"] = c.now()
    c.atomic_write_json(c.RESULTS / "package_checks.json", res)
    for k in ("sha256sum", "flat_check", "flat_check_m", "restore", "restore_check", "cq", "lift_cell", "void"):
        print(f"{k}: exit {res[k]['exit']}")
    print(f"subfolders in the flat layout: {res['flat_subfolders'] or 'none'}")
    print(f"cq passed {res['cq']['passed']} (expected {CQ_PASSED}); lift cell values {res['lift_cell']['values_found']}")
    if ok:
        c.write_marker("package_checks", {"ok": True, "changed_files": len((res["changed_files"] or {}).get(
            "changed", {}))}, root)
    return 0 if ok else 1


def cmd_reproduce(args, root: Path) -> int:
    from scripts.w10.public_tree import edit_reproduce

    c.require_marker("package_checks", root)
    graph = c.read_marker("graph", root)
    public = args.public.resolve()
    restore = args.package_dir.resolve().with_name(args.package_dir.name + "_restore_check")
    edits = edit_reproduce(public, graph["kg_sha256_new"])
    res: Dict = {"edits": edits}
    res["build_expected"] = sh([sys.executable, "-m", "reproduce.build_expected", "--exp", str(args.exp.resolve())], public)
    out_dir = c.RESULTS / "reproduce"
    for mode, extra in (("quick", ["--quick"]), ("full", ["--shacl"])):
        o = REPRO_OUT / mode
        res[mode] = sh([sys.executable, "-m", "reproduce", "--package", str(restore), "--out", str(o), *extra], public)
        for name in ("report.json", "report.md"):
            if (o / name).exists():
                out_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(o / name, out_dir / f"{mode}_{name}")
    ok = all(res[k]["exit"] == 0 for k in ("build_expected", "quick", "full"))
    res["ok"] = ok
    res["created"] = c.now()
    c.atomic_write_json(out_dir / "reproduce_runs.json", res)
    print({k: res[k]["exit"] for k in ("build_expected", "quick", "full")})
    if ok:
        c.write_marker("reproduce", {"ok": True}, root)
    return 0 if ok else 1


def main(argv: Optional[list] = None) -> int:
    from release import config as cfg

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("build", "checks", "reproduce"))
    ap.add_argument("--embeddings", type=Path, default=REPO.parent / "imdb4m_code" / "embeddings_output" / "v1.2")
    ap.add_argument("--package-dir", type=Path, default=cfg.V12_PACKAGE_DIR)
    ap.add_argument("--flat-dir", type=Path, default=cfg.V12_FLAT_DIR)
    ap.add_argument("--previous", type=Path, default=PREVIOUS,
                    help="the previous package (folder layout) or a saved copy of its MANIFEST.sha256")
    ap.add_argument("--public", type=Path, default=REPO.parent / "imdb4m_public")
    ap.add_argument("--exp", type=Path, default=REPO, help="the repository reproduce/expected.json is built from (main)")
    args = ap.parse_args(argv)
    root = c.private_dir()
    return {"build": cmd_build, "checks": cmd_checks, "reproduce": cmd_reproduce}[args.command](args, root)


if __name__ == "__main__":
    sys.exit(main())
