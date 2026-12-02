"""Section 6 (``--shacl``): the SHACL validation of the graph with its sameAs mappings against
``shapes/imdb4m_shapes.ttl`` (Table tab:shacl-warnings and zero violations), with ``scripts/shacl/validate.py`` run on
the package's files. About 30 minutes and 6 GB of memory.
"""
from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Dict

from rdflib import Graph, URIRef

from reproduce.package import GRAPH, Package


def run(pkg: Package, out_dir: Path, modes: set) -> Dict:
    from pyshacl import validate

    from scripts.shacl import validate as v

    v.KG_GZ = pkg.path(GRAPH)
    v.MAPPINGS = pkg.path("kg/sameas_mappings_v1.2.ttl")
    v.SHAPES_PATH = pkg.path("shapes/imdb4m_shapes.ttl")
    v.LABELS = pkg.path("evaluation/persons/labels/person_labels.csv")
    with open(out_dir / "shacl.log", "w") as log, contextlib.redirect_stdout(log):
        data = v.load_data()
        tier = v.check_person_tier(data)
        shapes = Graph().parse(v.SHAPES_PATH, format="turtle")
        pops = v.population(data)
        conforms, report, _ = validate(data, shacl_graph=shapes, inference="none", advanced=True,
                                       abort_on_first=False, allow_warnings=True, inplace=True)
        rows = v.summarise(data, shapes, report, pops)
    values: Dict = {"tab:shacl-warnings/person_tier": tier, "tab:shacl-warnings/conforms": bool(conforms)}
    violations = 0
    for r in rows:
        name = v.local_name(URIRef(r["shape_iri"]))
        k = f"tab:shacl-warnings/{name}/"
        values[k + "checked"] = int(r["focus_nodes_checked"])
        values[k + "failing"] = int(r["focus_nodes_failing"])
        values[k + "results"] = int(r["results"])
        if r["severity"] == "Violation":
            violations += int(r["focus_nodes_failing"])
    values["tab:shacl-warnings/violation_nodes_failing"] = violations
    return values
