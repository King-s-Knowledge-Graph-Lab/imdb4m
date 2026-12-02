"""Wikidata helpers shared by the W3 and W4 label snapshots.

``sameas_qids`` reads the IMDb -> Wikidata ``owl:sameAs`` file of the KG; ``sparql_values_batches`` runs one
SELECT query per batch of at most 200 QIDs (injected as ``VALUES ?item { ... }``) against the public endpoint,
with a descriptive User-Agent and a polite retry on HTTP 429 (honouring ``Retry-After``) and 503.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

ENDPOINT = "https://query.wikidata.org/sparql"
USER_AGENT = ("IMDB4M-research/1.2 (IMDB4M v1.2 label snapshot; "
              "https://github.com/King-s-Knowledge-Graph-Lab/imdb4m) python-urllib")
GENERIC_USER_AGENT = ("IMDB4M-research/1.2 (aggregate statistics; "
                      "https://github.com/King-s-Knowledge-Graph-Lab/imdb4m) python-urllib")
MAX_BATCH = 200

_IMDB_RE = re.compile(r"^https://www\.imdb\.com/(title|name)/((?:tt|nm)\d+)/$")
_QID_RE = re.compile(r"^http://www\.wikidata\.org/entity/(Q\d+)$")


def sameas_qids(path: Path, kind: str) -> Dict[str, List[str]]:
    """Return ``imdb_id -> sorted QIDs`` for the ``title`` or ``name`` subjects of the sameAs file."""
    from rdflib import Graph
    from rdflib.namespace import OWL

    g = Graph()
    g.parse(str(path), format="turtle")
    out: Dict[str, set] = defaultdict(set)
    for s, o in g.subject_objects(OWL.sameAs):
        m, q = _IMDB_RE.match(str(s)), _QID_RE.match(str(o))
        if m and q and m.group(1) == kind:
            out[m.group(2)].add(q.group(1))
    return {k: sorted(v, key=qid_key) for k, v in sorted(out.items())}


def qid_key(qid: str) -> int:
    return int(qid[1:])


def values_query(template: str, qids: Sequence[str]) -> str:
    return template.replace("%VALUES%", " ".join(f"wd:{q}" for q in qids))


def _post(query: str, user_agent: str, timeout: float) -> dict:
    data = urllib.parse.urlencode({"query": query, "format": "json"}).encode()
    req = urllib.request.Request(ENDPOINT, data=data, headers={
        "User-Agent": user_agent, "Accept": "application/sparql-results+json",
        "Content-Type": "application/x-www-form-urlencoded"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def sparql_query(query: str, user_agent: str = USER_AGENT, max_retries: int = 6, timeout: float = 120.0,
                 post: Optional[Callable[[str, str, float], dict]] = None,
                 log: Callable[[str], None] = print) -> dict:
    """Run one SELECT query; retry on HTTP 429 (honouring ``Retry-After``) and 503. Other errors are raised."""
    post = post or _post
    for attempt in range(max_retries + 1):
        try:
            return post(query, user_agent, timeout)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or attempt == max_retries:
                raise
            retry_after = e.headers.get("Retry-After") if e.headers else None
            wait = float(retry_after) if retry_after and retry_after.isdigit() else 5.0 * 2 ** attempt
            log(f"HTTP {e.code}; waiting {wait:.0f} s before retry {attempt + 1}/{max_retries}")
            time.sleep(wait)
    raise AssertionError("unreachable")


def sparql_values_batches(template: str, qids: Sequence[str], batch_size: int = MAX_BATCH,
                          user_agent: str = USER_AGENT, max_retries: int = 6, pause: float = 1.0,
                          timeout: float = 120.0, post: Optional[Callable[[str, str, float], dict]] = None,
                          log: Callable[[str], None] = print) -> dict:
    """Run ``template`` (with a ``%VALUES%`` placeholder) for ``qids`` in batches; return the merged result.

    The result is ``{"head": ..., "results": {"bindings": [...]}, "batches": [{"qids": [...], "bindings": n}]}``.
    """
    if not 1 <= batch_size <= MAX_BATCH:
        raise ValueError(f"batch_size must be in 1..{MAX_BATCH}")
    head, bindings, batches = None, [], []
    qids = list(qids)
    for start in range(0, len(qids), batch_size):
        batch = qids[start:start + batch_size]
        res = sparql_query(values_query(template, batch), user_agent=user_agent, max_retries=max_retries,
                           timeout=timeout, post=post, log=log)
        head = head or res["head"]
        bindings += res["results"]["bindings"]
        batches.append({"qids": batch, "bindings": len(res["results"]["bindings"])})
        log(f"batch {len(batches)}: {len(batch)} QIDs, {len(res['results']['bindings'])} bindings")
        if start + batch_size < len(qids):
            time.sleep(pause)
    return {"head": head, "results": {"bindings": bindings}, "batches": batches}


def binding_value(b: dict, var: str) -> Optional[str]:
    v = b.get(var)
    return None if v is None else v["value"]


def entity_qid(iri: Optional[str]) -> Optional[str]:
    if iri is None:
        return None
    m = _QID_RE.match(iri)
    return m.group(1) if m else None
