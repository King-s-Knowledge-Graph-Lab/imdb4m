"""The path rules of release.public_check: data/ stays forbidden except the seed lists."""
from __future__ import annotations

import re

import pytest

from release import public_check as pc


def forbidden(path: str) -> bool:
    return any(re.search(rx, path) for rx in pc.FORBIDDEN_PATHS)


@pytest.mark.parametrize("path", ["data/seeds/sampled_movies.csv",
                                  "data/seeds/Movie, Release date between 1980-01-01 and 1990-12-31.csv"])
def test_seed_lists_are_allowed(path):
    assert not forbidden(path)


@pytest.mark.parametrize("path", ["data/kg/v1.2/imdb_kg_v1.2.ttl", "data/text/synopses/synopsis.json",
                                  "data/seeds/notes.txt", "data/seeds/sub/x.csv", "data/movies/tt1/a.csv",
                                  "x/data/seeds.csv"])
def test_other_data_paths_stay_forbidden(path):
    assert forbidden(path)
