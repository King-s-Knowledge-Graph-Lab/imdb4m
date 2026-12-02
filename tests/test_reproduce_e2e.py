"""End to end: ``python -m reproduce --package $IMDB4M_PACKAGE --quick`` reproduces every quick value of the paper.

Skipped unless ``IMDB4M_PACKAGE`` names the downloaded package (flat or restored layout). The reports are written
to ``IMDB4M_REPRODUCE_OUT`` if set, otherwise to a temporary folder. The run takes about 20 minutes.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PACKAGE = os.environ.get("IMDB4M_PACKAGE")


@pytest.mark.skipif(not PACKAGE or not Path(PACKAGE).is_dir(), reason="set IMDB4M_PACKAGE to the package folder")
def test_quick_reproduction(tmp_path):
    out = Path(os.environ.get("IMDB4M_REPRODUCE_OUT") or tmp_path / "reproduce_out")
    proc = subprocess.run([sys.executable, "-m", "reproduce", "--package", PACKAGE, "--quick", "--out", str(out)],
                          cwd=REPO)
    report = json.loads((out / "report.json").read_text())
    s = report["summary"]
    assert s["checked"] > 0
    assert s["fail"] == 0 and s["missing"] == 0, f"see {out / 'report.md'}"
    assert not any(m["error"] for m in report["meta"]["steps"].values())
    assert proc.returncode == 0
