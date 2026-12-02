"""Canonical IMDb entity IRIs and literal clean-up shared by the parsers and the v1.2 tools.

IMDb's canonical form of an entity page ends with a slash, e.g.
``https://www.imdb.com/title/tt0096895/``. Every IRI of a title, person, video or
company is minted through :func:`canonical_imdb_iri` so that each IMDb ID maps
to exactly one node.
"""

from __future__ import annotations

import html
import re
from typing import Optional

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import XSD

IMDB_BASE = "https://www.imdb.com"

_KIND_PREFIX = {"title": "tt", "name": "nm", "video": "vi", "company": "co"}

# Absolute (http/https, with or without www/m) or relative IMDb entity URL. Sub-pages
# (mediaviewer, ratings, plotsummary, ...) do not match. Video embed URLs may carry
# extra "imdb/" segments (/video/imdb/vi123/imdb/embed).
_ENTITY_RE = re.compile(
    r"^(?:https?://(?:www\.|m\.)?imdb\.com)?/(title|name|video|company)/(?:imdb/)?((tt|nm|vi|co)\d+)"
    r"(?:/imdb/embed)?/?(?:[?#].*)?$",
    re.IGNORECASE,
)

# v1.1 form of an entity IRI without the trailing slash (Step 2, rule 1).
SLASHLESS_ENTITY_IRI_RE = re.compile(
    r"^https://www\.imdb\.com/(title|name|video|company)/(tt|nm|vi|co)\d+$"
)

_ID_RE = re.compile(r"^(tt|nm|vi|co)\d+$")


def canonical_imdb_iri(url: str) -> str:
    """Return ``https://www.imdb.com/{title|name|video|company}/{id}/`` for an IMDb entity URL.

    Accepts absolute or relative URLs, with or without a trailing slash, query string
    (``?ref_=…``) or fragment, and a bare ID (``tt0096895``). Raises ``ValueError`` if the
    URL is not an IMDb title, name, video or company URL.
    """
    s = str(url).strip()
    if _ID_RE.match(s):
        kind = {v: k for k, v in _KIND_PREFIX.items()}[s[:2]]
        return f"{IMDB_BASE}/{kind}/{s}/"
    m = _ENTITY_RE.match(s)
    if not m:
        raise ValueError(f"not an IMDb entity URL: {url!r}")
    kind, entity_id, prefix = m.group(1).lower(), m.group(2).lower(), m.group(3).lower()
    if _KIND_PREFIX[kind] != prefix:
        raise ValueError(f"IMDb ID {entity_id!r} does not match path segment {kind!r}: {url!r}")
    return f"{IMDB_BASE}/{kind}/{entity_id}/"


def canonical_imdb_uriref(url: str) -> URIRef:
    return URIRef(canonical_imdb_iri(url))


def canonical_if_imdb(url: str) -> str:
    """Canonicalise ``url`` if it is an IMDb entity URL; return it unchanged otherwise."""
    try:
        return canonical_imdb_iri(url)
    except ValueError:
        return url


def imdb_id_from_iri(url: str) -> Optional[str]:
    """Return the IMDb ID (``tt…``, ``nm…``, ``vi…``, ``co…``) of an entity URL, else None."""
    try:
        return canonical_imdb_iri(url).rstrip("/").rsplit("/", 1)[1]
    except ValueError:
        return None


def is_canonical_imdb_iri(url: str) -> bool:
    try:
        return canonical_imdb_iri(url) == str(url)
    except ValueError:
        return False


def plot_summary_page_iri(tt_id: str) -> str:
    """IRI of a movie's IMDb plot-summary page: ``https://www.imdb.com/title/ttX/plotsummary/``.

    ``tt_id`` may be a bare ID or any IMDb title URL.
    """
    iri = canonical_imdb_iri(tt_id)
    if "/title/" not in iri:
        raise ValueError(f"not an IMDb title: {tt_id!r}")
    return f"{iri}plotsummary/"


def _is_plain_string(lit: Literal) -> bool:
    return lit.language is None and lit.datatype in (None, XSD.string)


def clean_literal(lit: Literal) -> Literal:
    """HTML-unescape a literal and strip surrounding whitespace from plain strings.

    The datatype and language tag are kept.
    """
    text = str(lit)
    new = html.unescape(text)
    if _is_plain_string(lit):
        new = new.strip()
    if new == text:
        return lit
    return Literal(new, lang=lit.language, datatype=lit.datatype)


def clean_graph_literals(g: Graph) -> Graph:
    """Apply :func:`clean_literal` to every literal object of ``g`` in place."""
    changes = []
    for s, p, o in g:
        if isinstance(o, Literal):
            new = clean_literal(o)
            if new is not o:
                changes.append((s, p, o, new))
    for s, p, o, new in changes:
        g.remove((s, p, o))
        g.add((s, p, new))
    return g
