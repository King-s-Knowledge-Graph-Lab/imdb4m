from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def requires_files(*paths: str):
    """Skip a test whose inputs (raw data, committed results of the experiment repository) are not in this
    checkout; the public repository ships the code and the reproduction, not the build outputs."""
    missing = [p for p in paths if not (REPO / p).exists()]
    return pytest.mark.skipif(bool(missing), reason=f"needs {', '.join(missing)} (not in the public repository)")
