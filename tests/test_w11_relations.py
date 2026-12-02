import numpy as np
import pytest

from scripts.w11 import relation_retrieval as rr

TTL = """@prefix s: <http://schema.org/> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix t: <https://www.imdb.com/title/> .
@prefix n: <https://www.imdb.com/name/> .
@prefix wd: <http://www.wikidata.org/entity/> .

<https://www.imdb.com/title/tt1/> a s:Movie ;
    s:director n:nm1 ; s:actor n:nm5, _:role1 ; s:genre "Drama", "Comedy" ;
    s:keywords "Space,  Love , war" ; s:countryOfOrigin wd:Q30 ;
    s:datePublished "1999-05-01"^^xsd:date, "2001-01-01"^^xsd:date ;
    s:isSimilarTo <https://www.imdb.com/title/tt2/>, <https://www.imdb.com/title/tt9/>,
                  <https://www.imdb.com/title/tt1/> ;
    s:audio [ s:byArtist n:nm7 ; s:url <https://youtu.be/a> ;
              s:recordingOf [ s:composer n:nm8 ] ] .
<https://www.imdb.com/title/tt2/> a s:Movie ;
    s:director n:nm1, n:nm2 ; s:actor _:role2 ; s:genre "Drama", "Comedy" ;
    s:keywords "love, Heist" ; s:countryOfOrigin wd:Q30 ;
    s:datePublished "1995-02-02"^^xsd:date ;
    s:audio [ s:byArtist n:nm7 ; s:url <https://youtu.be/a> ] .
<https://www.imdb.com/title/tt3/> a s:Movie ;
    s:director n:nm2 ; s:actor n:nm5 ; s:genre "Horror" ;
    s:keywords "war" ; s:countryOfOrigin wd:Q145 ;
    s:datePublished "2010-03-03"^^xsd:date ;
    s:isSimilarTo <https://www.imdb.com/title/tt1/> ;
    s:audio [ s:recordingOf [ s:composer n:nm8 ] ] .
<https://www.imdb.com/title/tt4/> a s:Movie ; s:genre "Horror" ; s:datePublished "2012"^^xsd:gYear .
_:role1 s:actor n:nm6 .
_:role2 s:actor n:nm6 .
"""
POOL = ["tt1", "tt2", "tt3", "tt4"]


@pytest.fixture(scope="module")
def objs(tmp_path_factory):
    p = tmp_path_factory.mktemp("kg") / "kg.ttl"
    p.write_text(TTL)
    store = rr.load_store(p)
    o, urls = rr.relation_objects(store, POOL)
    return o, urls


def G(objs, rel):
    return rr.relevance(rel, objs[0][rel], POOL)


def test_iri_relations_share_objects_symmetrically(objs):
    d = G(objs, "director")
    assert d.tolist() == [[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
    assert np.array_equal(d, d.T)


def test_actor_uses_iri_objects_not_role_blank_nodes(objs):
    a = G(objs, "actor")
    assert objs[0]["actor"] == {"tt1": {"https://www.imdb.com/name/nm5"}, "tt3": {"https://www.imdb.com/name/nm5"}}
    assert a[0, 2] == 1 and a[0, 1] == 0


def test_literals_and_gain_counts_shared_objects(objs):
    g = G(objs, "genre")
    assert g[0, 1] == 2 and g[2, 3] == 1 and g[0, 2] == 0


def test_keywords_split_trimmed_lowercased(objs):
    assert objs[0]["keywords"]["tt1"] == {"space", "love", "war"}
    k = G(objs, "keywords")
    assert k[0, 1] == 1 and k[0, 2] == 1 and k[1, 2] == 0


def test_country_is_the_wikidata_iri(objs):
    assert objs[0]["countryOfOrigin"]["tt3"] == {"http://www.wikidata.org/entity/Q145"}
    assert G(objs, "countryOfOrigin")[0, 1] == 1


def test_decade_uses_the_first_sorted_date(objs):
    dec = objs[0]["datePublished"]
    assert dec == {"tt1": {"1990s"}, "tt2": {"1990s"}, "tt3": {"2010s"}, "tt4": {"2010s"}}


def test_is_similar_to_is_directed_within_the_pool_without_self(objs):
    s = G(objs, "isSimilarTo")
    assert s.tolist() == [[0, 1, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]]


def test_soundtrack_paths(objs):
    assert G(objs, "audio/byArtist")[0, 1] == 1
    assert G(objs, "audio/recordingOf/composer")[0, 2] == 1
    assert G(objs, "audio/producer").sum() == 0
    assert objs[1] == {"tt1": {"https://youtu.be/a"}, "tt2": {"https://youtu.be/a"}}


def test_average_precision_and_ndcg_by_hand():
    G4 = np.array([[0, 2, 0, 1], [2, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]])
    score = np.array([[9, 1, 3, 2], [0, 9, 1, 0.5], [0, 0, 0, 0], [0, 0, 0, 9]], dtype=float)
    order = rr.rank_order(score)
    assert order[:, -1].tolist() == [0, 1, 2, 3]
    assert order[0].tolist() == [2, 3, 1, 0]
    ap, nd = rr.per_query(order, G4)
    assert ap[0] == pytest.approx((1 / 2 + 2 / 3) / 2)
    assert ap[1] == pytest.approx(1 / 3)
    assert np.isnan(ap[2]) and np.isnan(nd[2])
    disc = 1 / np.log2(np.arange(2, 5))
    assert nd[0] == pytest.approx((1 * disc[1] + 2 * disc[2]) / (2 * disc[0] + 1 * disc[1]))


def test_ties_keep_the_pool_order():
    order = rr.rank_order(np.zeros((4, 4)))
    assert order[1].tolist() == [0, 2, 3, 1]


def test_excluded_pairs_are_neither_relevant_nor_ranked_first():
    G4 = np.array([[0, 1, 1, 0], [1, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
    score = np.array([[0, 9, 1, 5], [9, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=float)
    ex = np.zeros((4, 4), dtype=bool)
    ex[0, 1] = ex[1, 0] = True
    ap, _ = rr.per_query(rr.rank_order(score, ex), G4, ex)
    assert ap[0] == pytest.approx(1 / 2)
    assert np.isnan(ap[1])


def test_single_modality_ap_is_invariant_to_standardisation():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 6))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    S = X @ X.T
    Gm = (rng.random((40, 40)) < 0.2).astype(int)
    Gm = np.triu(Gm, 1) + np.triu(Gm, 1).T
    a = rr.per_query(rr.rank_order(S), Gm)
    b = rr.per_query(rr.rank_order(rr.ep.standardise_similarity(S)), Gm)
    assert np.array_equal(a[0], b[0], equal_nan=True) and np.array_equal(a[1], b[1], equal_nan=True)


def test_grid_and_subset_grids():
    grid = rr.weight_grid()
    idx = rr.subset_grid_index(grid)
    assert len(grid) == 35 and len(idx[rr.FULL]) == 35
    assert len(idx["T"]) == 1 and grid[idx["T"][0]].tolist() == [1, 0, 0, 0]
    sub = grid[idx["T+I"]][:, :2]
    assert np.array_equal(sub, rr.ep._simplex_weight_grid(2, 0.25))


def test_learned_cv_ties_go_to_the_first_grid_point_and_single_subsets_are_fixed():
    grid = rr.weight_grid()
    idx = rr.subset_grid_index(grid)
    ap = np.full((len(grid), 20), 0.5)
    lc = rr.learned_cv(ap, ap, grid, idx)
    first = grid[idx[rr.FULL][0]]
    assert all(w["weights"] == dict(zip(rr.LETTERS, first)) for w in lc["weights"][rr.FULL])
    assert len(lc["weights"][rr.FULL]) == rr.CV_FOLDS * rr.CV_REPEATS
    rng = np.random.default_rng(1)
    ap = rng.random((len(grid), 30))
    lc = rr.learned_cv(ap, ap, grid, idx)
    assert np.allclose(lc["ap"]["A"], ap[idx["A"][0]])


def test_sixteen_relations():
    assert len(rr.RELATIONS) == 16 and len(set(r for r, _ in rr.RELATIONS)) == 16
    assert len(rr.SUBSETS) == 15
