"""``results/w7/run_manifest.json``: one entry per W7 script under ``runs`` (each script replaces its own entry)."""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Sequence

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.v12.build_kg_v12 import git_commit, sha256  # noqa: E402

MANIFEST = REPO / "results/w7/run_manifest.json"


def rel(path: Path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def write_entry(name: str, command: str, inputs: Sequence[Path], outputs: Sequence[Path], started: float,
                runtime: float, library_versions: Dict[str, str], manifest_path: Optional[Path] = None,
                task: str = "w7-reuse", **extra) -> None:
    path = manifest_path or MANIFEST
    manifest = json.loads(path.read_text()) if path.exists() else {"task": task, "runs": {}}
    manifest["runs"][name] = {
        "git_commit": git_commit(),
        "command": command,
        "inputs": [{"path": rel(p), "sha256": sha256(p)} for p in inputs],
        "outputs": [rel(p) for p in outputs],
        "seeds": {"global": None, "note": "deterministic; no randomness"},
        "machine": "laptop",
        "gpu": "none",
        "started": datetime.fromtimestamp(started, timezone.utc).isoformat(timespec="seconds"),
        "runtime_seconds": round(runtime, 1),
        "library_versions": {"python": platform.python_version(), **library_versions},
        **extra,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")
