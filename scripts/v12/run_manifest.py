#!/usr/bin/env python3
"""Write a run_manifest.json (git commit, inputs with SHA-256, outputs, seeds, runtime, machine, GPU).

Used by the workstation run scripts in scripts/runs/. Runtimes are taken from the kg_rotate / embedding manifests
in --outputs-dir when they record `wall_clock_seconds`.

    python -m scripts.v12.run_manifest --task "..." --out results/.../run_manifest.json \
        --command "scripts/runs/v12_rotate.sh full" --inputs a b --outputs-dir embeddings_output/v1.2/kg --seed 0
"""
from __future__ import annotations

import argparse
import json
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.v12.build_kg_v12 import git_commit, sha256  # noqa: E402


def gpu_name() -> str:
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    except Exception:
        return "none"


def rel(path: Path) -> str:
    path = path.resolve()
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--command", required=True)
    ap.add_argument("--inputs", nargs="*", type=Path, default=[])
    ap.add_argument("--outputs-dir", type=Path, action="append", default=[])
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)

    outputs, runtimes = [], {}
    for d in args.outputs_dir:
        for p in sorted(x for x in d.rglob("*") if x.is_file()):
            outputs.append({"path": rel(p), "bytes": p.stat().st_size, "sha256": sha256(p)})
            if p.suffix == ".json" and p.name.endswith("_manifest.json"):
                try:
                    m = json.loads(p.read_text())
                except ValueError:
                    continue
                if isinstance(m, dict) and "wall_clock_seconds" in m:
                    runtimes[m.get("variant", p.stem)] = m["wall_clock_seconds"]
    manifest = {
        "task": args.task,
        "git_commit": git_commit(),
        "command": args.command,
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": [{"path": rel(p), "sha256": sha256(p)} for p in args.inputs],
        "outputs": outputs,
        "seeds": {"global": args.seed},
        "runtime_seconds": runtimes,
        "runtime_seconds_total": round(sum(runtimes.values()), 1),
        "machine": socket.gethostname(),
        "gpu": gpu_name(),
        "python": platform.python_version(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
