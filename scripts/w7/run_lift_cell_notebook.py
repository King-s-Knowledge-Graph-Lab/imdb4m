#!/usr/bin/env python3
"""W7a-4: execute ``tutorials/03_reproduce_lift_table_cell.ipynb`` and keep only the final comparison output.

    IMDB4M_PACKAGE=/path/to/zenodo/package python -m scripts.w7.run_lift_cell_notebook

Exits 1 if the notebook fails (its last cell asserts the match with ``results/w3_v3/lift_movies_v3.csv``).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.w7.manifest import write_entry  # noqa: E402

NOTEBOOK = REPO / "tutorials/03_reproduce_lift_table_cell.ipynb"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-manifest", action="store_true")
    ap.add_argument("--note", default="", help="recorded in the manifest (e.g. how the package folder was made)")
    args = ap.parse_args(argv)
    package = Path(os.environ.get("IMDB4M_PACKAGE", REPO / "release/v1.2")).resolve()
    nb = nbformat.read(NOTEBOOK, as_version=4)
    t0 = time.time()
    try:
        NotebookClient(nb, timeout=600, kernel_name="python3",
                       resources={"metadata": {"path": str(NOTEBOOK.parent)}}).execute()
    except CellExecutionError as e:
        print(e)
        return 1
    runtime = time.time() - t0
    code = [c for c in nb.cells if c.cell_type == "code"]
    final = "".join(o["text"] for o in code[-1].outputs if o.get("output_type") == "stream" and o["name"] == "stdout")
    for c in code:
        c.execution_count = None
        c.outputs = []
    code[-1].outputs = [nbformat.v4.new_output("stream", name="stdout", text=final)]
    nbformat.write(nb, NOTEBOOK)
    print(final, end="")
    print(f"executed in {runtime:.1f} s")
    if not args.no_manifest:
        import nbclient

        write_entry("lift_cell_notebook", "IMDB4M_PACKAGE=<package> python -m scripts.w7.run_lift_cell_notebook",
                    [package / "kg/imdb_kg_v1.2.ttl.gz", package / "embeddings/image/image_embeddings.parquet",
                     package / "evaluation/movies/pool.csv", REPO / "results/w3_v3/lift_movies_v3.csv"],
                    [NOTEBOOK], t0, runtime, {"nbclient": nbclient.__version__},
                    package=str(package), note=args.note, final_output=final.splitlines())
    return 0


if __name__ == "__main__":
    sys.exit(main())
