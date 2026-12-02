"""Tests for the canonical IMDb IRI helpers (v1.2 Step 1)."""

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import XSD

from scripts.utils.imdb_iri import (
    canonical_if_imdb,
    canonical_imdb_iri,
    clean_graph_literals,
    clean_literal,
    imdb_id_from_iri,
    plot_summary_page_iri,
)

BATMAN = "https://www.imdb.com/title/tt0096895/"


@pytest.mark.parametrize(
    "url",
    [
        "/title/tt0096895",
        "/title/tt0096895/",
        "/title/tt0096895/?ref_=nv_sr_srsg_0",
        "/title/tt0096895?ref_=fn_al_tt_1",
        "https://www.imdb.com/title/tt0096895",
        "https://www.imdb.com/title/tt0096895/",
        "https://www.imdb.com/title/tt0096895/?ref_=tt_sims_tt_t_1",
        "https://www.imdb.com/title/tt0096895?ref_=x#synopsis",
        "http://imdb.com/title/tt0096895",
        "https://m.imdb.com/title/tt0096895/",
        "tt0096895",
        " https://www.imdb.com/title/tt0096895 ",
    ],
)
def test_title_variants(url):
    assert canonical_imdb_iri(url) == BATMAN


@pytest.mark.parametrize(
    "url, expected",
    [
        ("/name/nm0000107", "https://www.imdb.com/name/nm0000107/"),
        ("https://www.imdb.com/name/nm0000107/?ref_=tt_cl_t_1", "https://www.imdb.com/name/nm0000107/"),
        ("nm0000107", "https://www.imdb.com/name/nm0000107/"),
        ("https://www.imdb.com/video/vi100645401", "https://www.imdb.com/video/vi100645401/"),
        ("/video/imdb/vi100645401/imdb/embed", "https://www.imdb.com/video/vi100645401/"),
        ("/company/co0002663/?ref_=tt_dt_co", "https://www.imdb.com/company/co0002663/"),
        ("https://www.imdb.com/company/co0002663", "https://www.imdb.com/company/co0002663/"),
    ],
)
def test_other_kinds(url, expected):
    assert canonical_imdb_iri(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "https://www.imdb.com/title/tt0096895/mediaviewer/rm3401886465/",
        "https://www.imdb.com/title/tt0096895/ratings/",
        "https://www.imdb.com/search/title/?country_of_origin=US",
        "https://www.imdb.com/title/tt0096895/plotsummary/",
        "https://www.imdb.com/title/nm0000107/",
        "https://example.org/title/tt0096895/",
        "",
    ],
)
def test_rejects_non_entity_urls(url):
    with pytest.raises(ValueError):
        canonical_imdb_iri(url)
    assert canonical_if_imdb(url) == url


def test_canonical_is_idempotent():
    assert canonical_imdb_iri(canonical_imdb_iri("/title/tt0096895")) == BATMAN


def test_imdb_id_from_iri():
    assert imdb_id_from_iri("https://www.imdb.com/name/nm0000107") == "nm0000107"
    assert imdb_id_from_iri("https://www.imdb.com/title/tt0096895/mediaviewer/rm1/") is None


@pytest.mark.parametrize(
    "arg",
    [
        "tt0096895",
        BATMAN,
        "https://www.imdb.com/title/tt0096895",
        "https://www.imdb.com/title/tt0096895/plotsummary/?ref_=tt_stry_pl#synopsis".split("plotsummary")[0],
    ],
)
def test_plot_summary_page_iri(arg):
    assert plot_summary_page_iri(arg) == "https://www.imdb.com/title/tt0096895/plotsummary/"


def test_plot_summary_page_iri_rejects_person():
    with pytest.raises(ValueError):
        plot_summary_page_iri("nm0000107")


def test_clean_literal():
    assert clean_literal(Literal("Shin&apos;ichi Chiba")) == Literal("Shin'ichi Chiba")
    assert clean_literal(Literal("  Ki-taek&apos;s family \n")) == Literal("Ki-taek's family")
    assert clean_literal(Literal(" x ", datatype=XSD.string)) == Literal("x", datatype=XSD.string)
    # language-tagged and typed literals keep their whitespace, tag and datatype
    tagged = clean_literal(Literal(" caf&eacute; ", lang="fr"))
    assert str(tagged) == " café " and tagged.language == "fr"
    typed = clean_literal(Literal("1989-06-23", datatype=XSD.date))
    assert typed.datatype == XSD.date
    plain = Literal("unchanged")
    assert clean_literal(plain) is plain


def test_clean_graph_literals():
    g = Graph()
    s, p = URIRef(BATMAN), URIRef("http://schema.org/name")
    g.add((s, p, Literal(" Tom &amp; Jerry ")))
    clean_graph_literals(g)
    assert set(g.objects(s, p)) == {Literal("Tom & Jerry")}
