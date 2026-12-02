"""W6 export (``scripts/analysis/w6_export.py``): kappa, and the committed ``results/w6/`` against the paper."""
import json
from pathlib import Path

import pytest

from scripts.analysis.w6_export import EXPECTED, LEAK_STRINGS, cohen
from _support import requires_files

W6 = Path(__file__).resolve().parents[1] / "results/w6"


def test_cohen_matches_the_link_confusion_matrix():
    pairs = [("Y", "Y")] * 33 + [("Y", "N")] * 2 + [("N", "Y")] * 3 + [("N", "N")] * 12
    k = cohen(pairs)
    assert k["raw_agreement"] == 45 and k["n"] == 50
    assert k["kappa"] == pytest.approx(0.7572815533980584)


def test_cohen_perfect_agreement():
    assert cohen([("a", "a"), ("b", "b")])["kappa"] == 1.0


@requires_files("results/w6")
def test_committed_results_pass_every_check():
    agreement = json.loads((W6 / "agreement.json").read_text())
    checks = agreement["checks_against_paper"]
    assert set(checks) == set(EXPECTED)
    assert all(v["ok"] for v in checks.values()), {k: v for k, v in checks.items() if not v["ok"]}


@requires_files("results/w6")
def test_committed_results_contain_no_excluded_strings():
    for path in W6.iterdir():
        text = path.read_text(encoding="utf-8")
        assert not [s for s in LEAK_STRINGS if s in text], path.name
