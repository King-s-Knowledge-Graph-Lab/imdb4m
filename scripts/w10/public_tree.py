#!/usr/bin/env python3
"""W10 Part G: W9 continues. Update the public tree ``../imdb4m_public`` from this branch; nothing is committed
or pushed (the handover: stop before the commit).

    python -m scripts.w10.public_tree update [--public ../imdb4m_public]    # marker public_update
    python -m scripts.w10.public_tree check  [--public ../imdb4m_public]    # marker public_check

``update``:

* every file that W10 changed (``git diff --name-only <base> HEAD``, base ``8ca0ffa``) and that the public tree
  has is brought over with a three-way merge (``git merge-file``: the public copy, the base version, the new
  version), so the public edits of W9 (relative paths, the curated README) stay. A conflict is reported and the
  public file is left as it is;
* the files W10 added are copied if they are public (``PUBLIC_NEW``: the paraphrasing and pseudonymisation code
  and prompt, the needles, the tests, and the numbers-only results of ``results/w10/``); every other changed file
  is listed as not public;
* ``LICENSE`` becomes the MIT licence of the code; the licence section of ``README.md`` becomes the paragraph of
  the handover, and the badge names MIT;
* ``reproduce/``: the graph SHA-256, the "not reproduced" entry of the paraphrase statistics, the test's SHA prefix
  (``edit_reproduce``; ``reproduce/expected.json`` is rebuilt by ``scripts.w10.package reproduce``);
* ``release/public_check.py`` gets the W10 needles (``release.text_needles.tree_hits``).

``check`` reruns the W9 checks on the tree: ``python -m release.public_check`` with the synopses, the
soundtrack-link sheet and the W10 needles (the annotator names come from ``IMDB4M_ANNOTATOR_NAMES``), the secret
grep of W9 Section 2, and ``pytest``. Results: ``results/w10/public_tree.json`` (counts and file names only).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.w10 import common as c  # noqa: E402

BASE = "8ca0ffa"
PUBLIC = REPO.parent / "imdb4m_public"
OLD_SHA = c.INPUT_SHA256
PUBLIC_NEW = (
    re.compile(r"^scripts/w10/[^/]+\.py$"),
    re.compile(r"^release/text_needles\.py$"),
    re.compile(r"^tests/(test_w10_[^/]+|_w10_fake|test_no_annotator_names)\.py$"),
    re.compile(r"^results/w10/(README\.md|paraphrase_stats\.csv|mapping_summary\.json|pseudonyms_summary\.json|"
               r"inventory\.json|inventory_predicates\.csv|thresholds\.json|graph_checks\.json|rotate_checks\.json|"
               r"gold_map\.json|regenerate\.json|qa/qa_summary\.json|pilot/pilot_distributions\.csv|"
               r"pilot/pilot_failure_rates\.csv|pilot/proposed_thresholds\.json)$"),
)
AUTHORS = "Ioannis Reklos, Jacopo de Berardinis, Elena Simperl, Albert Meroño-Peñuela"
MIT = f"""MIT License

Copyright (c) 2026 {AUTHORS}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
LICENCE_PARAGRAPH = (
    "**Licence.** The content of the graph belongs to IMDb and is shared for non-commercial research; its free "
    "texts are paraphrases generated for IMDB4M, and the review authors are pseudonymised. The embeddings, trained "
    "models, annotations and gold standard of the Zenodo record are released under CC BY-NC 4.0, as they are "
    "derived from IMDb content. The code of IMDB4M (this repository and the scripts in the Zenodo record) is "
    "released under the MIT licence (`LICENSE`). Images, videos and recordings are referenced by URL and remain "
    "the property of their owners. To request the removal of an entity, a text or a link, open an issue."
)
OLD_BADGE = "[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey)](LICENSE)"
NEW_BADGE = "[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)"
NOT_REPRODUCED_PY = (
    '    "The statistics of the paraphrased free texts (results/w10/paraphrase_stats.csv: similarity, longest shared '
    'run, ROUGE-L, length ratio, rounds): computing them needs the original IMDb texts, which are not released.",\n'
)
NOT_REPRODUCED_MD = (
    "- The statistics of the paraphrased free texts (`results/w10/paraphrase_stats.csv`: similarity, longest shared\n"
    "  run, ROUGE-L, length ratio, rounds). Computing them needs the original IMDb texts, which are not released.\n"
)
GOLD_SOURCE_OLD = ('    src = "results/v12_merge/qa/qa_summary.json"\n'
                   '    o = b.json(src)["qa_overall"]["v1.2_kg"]\n')
GOLD_SOURCE_NEW = ('    src = "results/w10/qa/qa_summary.json"\n'
                   '    o = b.json(src)["overall"]\n')
HOOK_ANCHOR = "    allowed: Dict[str, List[Dict]] = {}\n"
HOOK = (
    "    from release.text_needles import tree_hits\n\n"
    "    w10_hits, w10_info = tree_hits(root, text_files, ex._rg())\n"
    "    hits.update(w10_hits)\n"
)
RETURN_ANCHOR = '"allowed_needle_definitions": allowed, "passed": not any(hits.values())}'
RETURN_NEW = '"allowed_needle_definitions": allowed, "w10_text_needles": w10_info,\n            "passed": not any(hits.values())}'
MISSING_ANCHOR = "(ex.ANNOTATOR_NAMES_ENV, ex.annotator_names())) if not v]"
MISSING_NEW = ("(ex.ANNOTATOR_NAMES_ENV, ex.annotator_names()),\n"
               "                              (\"IMDB4M_TEXT_SUBSTITUTION_DIR\", report[\"w10_text_needles\"])) if not v]")
DOC_ANCHOR = "- structured files with a ``synopsis`` or ``text`` field.\n"
DOC_NEW = ("- the W10 needles (``release.text_needles``, from the private W10 folder): fragments of the original texts and\n"
           "  the usernames of the review authors (whole tokens), reported by a SHA-256 prefix;\n")
PUBLIC_GOLD = "QA/QA_gold.json"
MAPPED_GOLD = c.RESULTS / "QA_gold_mapped.json"
SECRET_DEFINITIONS = ("scripts/w10/public_tree.py",)   # defines SECRET_PATTERNS
SECRET_PATTERNS = (r"AIza", r"ghp_", r"github_pat_", r"sk-ant-", r"\bsk-[A-Za-z0-9]{20,}", r"BEGIN .*PRIVATE KEY",
                   r"@gmail", r"@kcl\.ac\.uk", r"/home/", r"imdb4m\.org")


def git(*args: str, cwd: Path = REPO) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True)


def git_show(rev: str, path: str) -> Optional[bytes]:
    p = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=REPO, capture_output=True)
    return p.stdout if p.returncode == 0 else None


def merge3(public: Path, base: bytes, new: bytes) -> Dict:
    cur = public.read_bytes()
    if cur == new:
        return {"action": "already up to date"}
    if cur == base:
        c.atomic_write_bytes(public, new)
        return {"action": "copied (public copy equal to the base)"}
    with tempfile.TemporaryDirectory(prefix="imdb4m_w10_merge_") as tmp:
        b, n, cu = Path(tmp) / "base", Path(tmp) / "new", Path(tmp) / "cur"
        b.write_bytes(base)
        n.write_bytes(new)
        cu.write_bytes(cur)
        p = subprocess.run(["git", "merge-file", "-p", str(cu), str(b), str(n)], capture_output=True)
    if p.returncode != 0:
        return {"action": "conflict: left unchanged", "conflicts": p.returncode}
    c.atomic_write_bytes(public, p.stdout)
    return {"action": "merged (three-way)"}


def replace_once(path: Path, old: str, new: str, already: Optional[str] = None) -> str:
    text = path.read_text(encoding="utf-8")
    if (already or new) in text:
        return "already done"
    if text.count(old) != 1:
        raise SystemExit(f"{path}: expected one occurrence of {old[:60]!r}, found {text.count(old)}")
    c.atomic_write_text(path, text.replace(old, new))
    return "edited"


def edit_reproduce(public: Path, new_sha: str) -> Dict:
    out = {}
    for rel_path in ("reproduce/package.py", "reproduce/README.md"):
        p = public / rel_path
        text = p.read_text(encoding="utf-8")
        if new_sha in text and OLD_SHA not in text:
            out[rel_path] = "already done"
            continue
        if OLD_SHA not in text:
            raise SystemExit(f"{p}: neither the old nor the new graph SHA-256")
        c.atomic_write_text(p, text.replace(OLD_SHA, new_sha))
        out[rel_path] = "graph SHA-256"
    out["tests/test_reproduce_compare.py"] = replace_once(
        public / "tests/test_reproduce_compare.py", f'startswith("{OLD_SHA[:8]}")', f'startswith("{new_sha[:8]}")')
    be = public / "reproduce/build_expected.py"
    out["reproduce/build_expected.py (gold table)"] = replace_once(be, GOLD_SOURCE_OLD, GOLD_SOURCE_NEW)
    text = be.read_text(encoding="utf-8")
    if NOT_REPRODUCED_PY not in text:
        m = re.search(r"NOT_REPRODUCED = \[\n(.*?)\n\]\n", text, flags=re.DOTALL)
        if not m:
            raise SystemExit(f"{be}: NOT_REPRODUCED not found")
        text = text[:m.end() - 2] + NOT_REPRODUCED_PY + text[m.end() - 2:]
        c.atomic_write_text(be, text)
        out["reproduce/build_expected.py"] = "not reproduced: paraphrase statistics"
    rd = public / "reproduce/README.md"
    text = rd.read_text(encoding="utf-8")
    if NOT_REPRODUCED_MD not in text:
        i = text.index("## What is not reproduced")
        j = text.find("\n## ", i + 1)
        j = len(text) if j < 0 else j
        block = text[i:j].rstrip("\n") + "\n" + NOT_REPRODUCED_MD
        c.atomic_write_text(rd, text[:i] + block + ("\n" + text[j:].lstrip("\n") if j < len(text) else ""))
        out["reproduce/README.md (not reproduced)"] = "added"
    return out


def edit_readme(public: Path) -> Dict:
    p = public / "README.md"
    text = p.read_text(encoding="utf-8")
    res = {}
    if OLD_BADGE in text:
        text = text.replace(OLD_BADGE, NEW_BADGE)
        res["badge"] = "MIT"
    m = re.search(r"(## \d+\. Licence\n\n)(.*?)(\n## |\Z)", text, flags=re.DOTALL)
    if not m:
        raise SystemExit(f"{p}: no licence section")
    if m.group(2).strip() != LICENCE_PARAGRAPH:
        text = text[:m.start(2)] + LICENCE_PARAGRAPH + "\n" + text[m.end(2):]
        res["licence_section"] = "replaced"
    c.atomic_write_text(p, text)
    return res


def edit_public_check(public: Path) -> Dict:
    p = public / "release/public_check.py"
    return {"hook": replace_once(p, HOOK_ANCHOR, HOOK + HOOK_ANCHOR, already=HOOK),
            "report": replace_once(p, RETURN_ANCHOR, RETURN_NEW),
            "missing": replace_once(p, MISSING_ANCHOR, MISSING_NEW),
            "docstring": replace_once(p, DOC_ANCHOR, DOC_ANCHOR + DOC_NEW, already=DOC_NEW)}


def sync(public: Path, base: str) -> Dict:
    changed = [f for f in git("diff", "--name-only", base, "HEAD").splitlines() if f]
    res: Dict[str, Dict] = {"merged": {}, "added": [], "not_public": [], "deleted": []}
    for f in changed:
        new = git_show("HEAD", f)
        old = git_show(base, f)
        dst = public / f
        if new is None:
            res["deleted"].append(f)
            continue
        if old is not None and dst.exists():
            res["merged"][f] = merge3(dst, old, new)
        elif old is None and any(rx.match(f) for rx in PUBLIC_NEW):
            dst.parent.mkdir(parents=True, exist_ok=True)
            c.atomic_write_bytes(dst, new)
            res["added"].append(f)
        else:
            res["not_public"].append(f)
    return res


def copy_mapped_gold(public: Path) -> str:
    """The public gold is the mapped gold of the package (Part E1); the original stays in this repository."""
    dst = public / PUBLIC_GOLD
    if not dst.parent.exists():
        return "no QA/ in the public tree"
    new = MAPPED_GOLD.read_bytes()
    if dst.exists() and dst.read_bytes() == new:
        return "already the mapped gold"
    c.atomic_write_bytes(dst, new)
    return "replaced by results/w10/QA_gold_mapped.json"


def cmd_update(args, root: Path) -> int:
    public = args.public.resolve()
    if (public / ".git").exists() and git("status", "--porcelain", cwd=public).strip():
        print("note: the public tree has uncommitted changes")
    graph = c.require_marker("graph", root)
    res = {"base": args.base, "head": c.git_commit(), "sync": sync(public, args.base)}
    lic = public / "LICENSE"
    if lic.read_text(encoding="utf-8") != MIT:
        c.atomic_write_text(lic, MIT)
        res["LICENSE"] = "MIT"
    res["README.md"] = edit_readme(public)
    res["reproduce"] = edit_reproduce(public, graph["kg_sha256_new"])
    res["release/public_check.py"] = edit_public_check(public)
    res["QA/QA_gold.json"] = copy_mapped_gold(public)
    conflicts = sorted(f for f, v in res["sync"]["merged"].items() if v["action"].startswith("conflict"))
    res["conflicts"] = conflicts
    res["created"] = c.now()
    report = c.RESULTS / "public_tree.json"
    c.atomic_write_json(report, {"update": res})
    for k in ("merged", "added", "not_public", "deleted"):
        v = res["sync"][k]
        print(f"{k}: {len(v)}")
    print("conflicts: " + (", ".join(conflicts) or "none"))
    c.write_marker("public_update", {"conflicts": conflicts}, root)
    return 1 if conflicts else 0


def run_public_check(cmd: List[str], report: Path, cwd: Path) -> Dict:
    """Run release.public_check. The report of an earlier run is deleted first: the check passes only if this run
    exits 0 and writes a report that says passed."""
    report.unlink(missing_ok=True)
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    res: Dict = {"exit": p.returncode, "passed": False}
    if p.returncode != 0:
        print(f"release.public_check exited {p.returncode}:", *(p.stdout + p.stderr).strip().splitlines()[-5:],
              sep="\n", file=sys.stderr)
    if not report.exists():
        res["error"] = "release.public_check wrote no report"
        return res
    rep = json.loads(report.read_text())
    res.update({"passed": bool(rep["passed"]) and p.returncode == 0, "files": rep["files"], "bytes": rep["bytes"],
                "hits": {k: len(v) for k, v in rep["hits"].items()}, "scans_not_run": rep.get("scans_not_run"),
                "w10": rep.get("w10_text_needles") and {
                    k: v for k, v in rep["w10_text_needles"].items() if k != "username_hits_reviewed"}})
    return res


def cmd_check(args, root: Path) -> int:
    import os

    c.require_marker("public_update", root)
    c.marker_path("public_check", root).unlink(missing_ok=True)
    public = args.public.resolve()
    res: Dict = {}
    report_path = c.private_dir() / "public_check_report.json"
    cmd = [sys.executable, "-m", "release.public_check", str(public), "--report", str(report_path)]
    if args.synopses.exists():
        cmd += ["--synopses", str(args.synopses)]
    if args.sheet.exists():
        cmd += ["--soundtrack-sheet", str(args.sheet)]
    res["public_check"] = run_public_check(cmd, report_path, public)
    files = [str(f) for f in sorted(public.rglob("*")) if f.is_file() and ".git" not in f.parts
             and "__pycache__" not in f.parts and ".pytest_cache" not in f.parts]
    secret, definitions = {}, {}
    for pat in SECRET_PATTERNS:
        q = subprocess.run(["rg", "-l", "--no-ignore", "--hidden", "-e", pat, *files], capture_output=True, text=True)
        found = sorted(os.path.relpath(f, public) for f in q.stdout.split())
        secret[pat] = [f for f in found if f not in SECRET_DEFINITIONS]
        definitions[pat] = [f for f in found if f in SECRET_DEFINITIONS]
    res["secret_grep"] = secret
    res["secret_grep_in_the_pattern_definitions"] = definitions
    t = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=public,
                       capture_output=True, text=True)
    tail = (t.stdout + t.stderr).strip().splitlines()[-1:] or [""]
    res["pytest"] = {"exit": t.returncode, "summary": tail[0]}
    res["created"] = c.now()
    report = c.RESULTS / "public_tree.json"
    full = json.loads(report.read_text()) if report.exists() else {}
    full["check"] = res
    c.atomic_write_json(report, full)
    print(json.dumps(res, indent=1))
    ok = res["public_check"]["passed"] and t.returncode == 0
    if ok:
        c.write_marker("public_check", {"ok": True}, root)
    print("stop here: the public tree is not committed (Part G)")
    return 0 if ok else 1


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("update", "check"))
    ap.add_argument("--public", type=Path, default=PUBLIC)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--synopses", type=Path, default=REPO / "data/text/synopses/synopsis.json")
    ap.add_argument("--sheet", type=Path, default=REPO / "reports/validation/soundtrack_links.xlsx")
    args = ap.parse_args(argv)
    root = c.private_dir()
    return {"update": cmd_update, "check": cmd_check}[args.command](args, root)


if __name__ == "__main__":
    sys.exit(main())
