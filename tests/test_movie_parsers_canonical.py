"""The movie parsers mint canonical IMDb IRIs, link the plot-summary page, and clean literals."""

import json
import re

import pytest
from rdflib import Literal, URIRef
from rdflib.namespace import RDF

from scripts.parsing import parse_imdb_movie, parse_titanic

SCHEMA = "http://schema.org/"
MOVIE = URIRef("https://www.imdb.com/title/tt0096895/")
PAGE = URIRef("https://www.imdb.com/title/tt0096895/plotsummary/")

JSON_LD = {
    "@type": "Movie",
    "url": "/title/tt0096895/",
    "name": "Batman",
    "description": "  The Dark Knight&apos;s war on crime. ",
    "datePublished": "1989-06-23",
    "director": [{"@type": "Person", "url": "/name/nm0000318/", "name": "Tim Burton"}],
    "actor": [
        {"@type": "Person", "url": "https://www.imdb.com/name/nm0000197/?ref_=tt_cl", "name": "Jack Nicholson"},
        {"@type": "Person", "url": "/name/nm0000474", "name": "Kim Basinger"},
    ],
    "creator": [{"@type": "Organization", "url": "/company/co0002663/?ref_=tt_dt_co"}],
    "trailer": {"embedUrl": "/video/imdb/vi100645401/imdb/embed", "name": "Trailer", "description": "Trailer &amp; more"},
}

HTML = f"""<html><head>
<script type="application/ld+json">{json.dumps(JSON_LD)}</script>
</head><body>
<section data-testid="MoreLikeThis"><a href="/title/tt0078346/?ref_=tt_sims_tt_i_1">Superman</a></section>
<section data-testid="Photos">
  <a href="/title/tt0096895/mediaviewer/rm3401886465/?ref_=tt_ph"><img src="https://m.media-amazon.com/images/M/a.jpg" alt="Jack Nicholson and Danny Nucci"></a>
</section>
</body></html>"""

ENTITY_SLASHLESS = re.compile(r"^https://www\.imdb\.com/(title|name|video|company)/(tt|nm|vi|co)\d+$")


@pytest.fixture(params=[parse_imdb_movie, parse_titanic], ids=["parse_imdb_movie", "parse_titanic"])
def graph(request, tmp_path):
    path = tmp_path / "tt0096895.html"
    path.write_text(HTML, encoding="utf-8")
    return request.param.parse_imdb_html(path)


def test_no_slashless_entity_iris(graph):
    nodes = {n for t in graph for n in t if isinstance(n, URIRef)}
    assert not [n for n in nodes if ENTITY_SLASHLESS.match(str(n))]
    assert (MOVIE, RDF.type, URIRef(SCHEMA + "Movie")) in graph
    assert (MOVIE, URIRef(SCHEMA + "director"), URIRef("https://www.imdb.com/name/nm0000318/")) in graph
    assert (MOVIE, URIRef(SCHEMA + "actor"), URIRef("https://www.imdb.com/name/nm0000474/")) in graph
    assert (MOVIE, URIRef(SCHEMA + "trailer"), URIRef("https://www.imdb.com/video/vi100645401/")) in graph
    assert (MOVIE, URIRef(SCHEMA + "productionCompany"), URIRef("https://www.imdb.com/company/co0002663/")) in graph
    assert (MOVIE, URIRef(SCHEMA + "isSimilarTo"), URIRef("https://www.imdb.com/title/tt0078346/")) in graph


def test_plot_summary_link(graph):
    assert list(graph.objects(MOVIE, URIRef(SCHEMA + "subjectOf"))) == [PAGE]
    assert (PAGE, RDF.type, URIRef(SCHEMA + "WebPage")) in graph
    assert not [o for o in graph.objects(MOVIE, URIRef(SCHEMA + "description")) if isinstance(o, URIRef)]


def test_literals_unescaped_and_stripped(graph):
    assert list(graph.objects(MOVIE, URIRef(SCHEMA + "abstract"))) == [Literal("The Dark Knight's war on crime.")]
    trailer = URIRef("https://www.imdb.com/video/vi100645401/")
    assert list(graph.objects(trailer, URIRef(SCHEMA + "description"))) == [Literal("Trailer & more")]


def test_no_danny_nucci_special_case(graph):
    image = URIRef("https://www.imdb.com/title/tt0096895/mediaviewer/rm3401886465/")
    main_entities = set(graph.objects(image, URIRef(SCHEMA + "mainEntity")))
    assert main_entities == {URIRef("https://www.imdb.com/name/nm0000197/")}
    assert (URIRef("https://www.imdb.com/name/nm0634240/"), None, None) not in graph
