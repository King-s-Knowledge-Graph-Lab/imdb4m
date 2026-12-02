"""Deterministic Turtle writer for large graphs.

Subjects are written in sorted order, predicates and objects sorted, ``rdf:type`` first
as ``a``. A blank node referenced exactly once as an object is nested inline
(``[ … ]``); other blank nodes get a label derived from their content, so the output
is byte-identical across runs for the same set of triples.
"""

from __future__ import annotations

import gzip
import hashlib
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from rdflib import BNode, Literal, URIRef
from rdflib.namespace import RDF, NamespaceManager
from rdflib import Graph

Triple = Tuple[object, URIRef, object]

_PN_LOCAL = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")


class TurtleWriter:
    def __init__(self, prefixes: Dict[str, str]):
        self.prefixes = dict(prefixes)
        nm_graph = Graph(bind_namespaces="none")
        self.nsm = NamespaceManager(nm_graph, bind_namespaces="none")
        for p, ns in self.prefixes.items():
            self.nsm.bind(p, ns, override=True, replace=True)
        self._pred_cache: Dict[URIRef, str] = {}

    def _iri(self, iri: URIRef, allow_prefixed: bool) -> str:
        if allow_prefixed:
            cached = self._pred_cache.get(iri)
            if cached is not None:
                return cached
            s = str(iri)
            for p, ns in self.prefixes.items():
                if s.startswith(ns) and _PN_LOCAL.match(s[len(ns):]):
                    out = f"{p}:{s[len(ns):]}"
                    self._pred_cache[iri] = out
                    return out
            out = iri.n3()
            self._pred_cache[iri] = out
            return out
        return iri.n3()

    def _literal(self, lit: Literal) -> str:
        return lit.n3(self.nsm)

    def write(self, triples: Iterable[Triple], path: Path, header: str = "") -> int:
        spo: Dict[object, Dict[URIRef, List[object]]] = defaultdict(lambda: defaultdict(list))
        refcount: Dict[BNode, int] = defaultdict(int)
        n = 0
        for s, p, o in triples:
            spo[s][p].append(o)
            if isinstance(o, BNode):
                refcount[o] += 1
            n += 1

        inline = {b for b, c in refcount.items() if c == 1}
        bnode_subjects = [s for s in spo if isinstance(s, BNode)]
        labelled = [b for b in bnode_subjects if b not in inline]
        # objects-only bnodes (no outgoing triples) referenced more than once also need labels
        labelled += [b for b, c in refcount.items() if c > 1 and b not in spo]

        rendered: Dict[BNode, str] = {}
        visiting: set = set()

        def render_object(o, depth: int) -> str:
            if isinstance(o, URIRef):
                return self._iri(o, allow_prefixed=False)
            if isinstance(o, Literal):
                return self._literal(o)
            if isinstance(o, BNode):
                if o in inline:
                    return render_inline(o, depth)
                return labels[o]
            raise TypeError(o)

        def render_pred_obj(preds: Dict[URIRef, List[object]], depth: int) -> List[str]:
            ind = "    " * (depth + 1)
            lines = []
            keys = sorted(preds, key=lambda p: (p != RDF.type, str(p)))
            for p in keys:
                pname = "a" if p == RDF.type else self._iri(p, allow_prefixed=True)
                objs = sorted(render_object(o, depth + 1) for o in preds[p])
                lines.append(f"{ind}{pname} " + (",\n" + ind + "    ").join(objs))
            return lines

        def render_inline(b: BNode, depth: int) -> str:
            if b in rendered:
                return rendered[b]
            if b in visiting:
                raise ValueError(f"blank-node cycle through {b}")
            visiting.add(b)
            preds = spo.get(b)
            if not preds:
                out = "[]"
            else:
                body = " ;\n".join(render_pred_obj(preds, depth))
                out = "[\n" + body + "\n" + "    " * depth + "]"
            visiting.discard(b)
            rendered[b] = out
            return out

        # Content-based labels for blank nodes that cannot be nested.
        labels: Dict[BNode, str] = {}
        if labelled:
            sigs = []
            for b in labelled:
                preds = spo.get(b, {})
                sig = "|".join(
                    sorted(
                        f"{p}={o.n3() if not isinstance(o, BNode) else ('B' if o not in inline else render_inline(o, 0))}"
                        for p, objs in preds.items() for o in objs
                    )
                )
                sigs.append((hashlib.sha1(sig.encode("utf-8")).hexdigest()[:16], b))
            sigs.sort(key=lambda x: x[0])
            seen: Dict[str, int] = defaultdict(int)
            for h, b in sigs:
                k = seen[h]
                seen[h] += 1
                labels[b] = f"_:b{h}" + (f"_{k}" if k else "")
            rendered.clear()

        with open(path, "w", encoding="utf-8") as fh:
            if header:
                fh.write(header)
            for p, ns in self.prefixes.items():
                fh.write(f"@prefix {p}: <{ns}> .\n")
            fh.write("\n")
            uri_subjects = sorted((s for s in spo if isinstance(s, URIRef)), key=str)
            for s in uri_subjects:
                body = " ;\n".join(render_pred_obj(spo[s], 0))
                fh.write(f"{s.n3()}\n{body} .\n\n")
            for b in sorted(labelled, key=lambda x: labels[x]):
                if b not in spo:
                    continue
                body = " ;\n".join(render_pred_obj(spo[b], 0))
                fh.write(f"{labels[b]}\n{body} .\n\n")
        return n


def write_turtle_gz(triples: Iterable[Triple], path: Path, prefixes: Dict[str, str], header: str = "") -> int:
    """Write ``triples`` as Turtle.

    For a ``.gz`` path the plain Turtle is written next to it (``path`` without ``.gz``)
    and then compressed with a gzip header without name or mtime, so the compressed
    file is byte-identical across runs.
    """
    path = Path(path)
    if str(path).endswith(".gz"):
        tmp = path.with_suffix("")
        n = TurtleWriter(prefixes).write(triples, tmp, header=header)
        with open(tmp, "rb") as src, open(path, "wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as gz:
                while True:
                    chunk = src.read(1 << 20)
                    if not chunk:
                        break
                    gz.write(chunk)
        return n
    return TurtleWriter(prefixes).write(triples, path, header=header)
