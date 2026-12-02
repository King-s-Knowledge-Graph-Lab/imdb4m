import pytest

from scripts.w7 import query_guide


@pytest.mark.skipif(not query_guide.KG.exists(), reason="graph not present")
def test_committed_guide_has_the_real_outputs():
    pytest.importorskip("pyoxigraph")
    assert query_guide.OUT.read_text(encoding="utf-8") == query_guide.render()
