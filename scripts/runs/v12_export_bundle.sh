#!/usr/bin/env bash
# Merge handover Section 8b, item 6 (workstation, after scripts/runs/v12_rotate.sh full): write the RotatE bundle
# to a USB drive for the laptop, once.
#
#   bash scripts/runs/v12_export_bundle.sh /media/<user>/<drive>
#
# Copies the bundle files of embeddings_output/v1.2/kg/ (about 20 GB; list in scripts/v12/kg_bundle.py) to
# <usb_dir>/imdb4m_v12_kg_bundle/, checks each file against results/v12_merge/rotate/run_manifest.json (written by
# v12_rotate.sh), re-reads every copy from the drive, and writes results/v12_merge/rotate/bundle_manifest.json
# (path, bytes, SHA-256). Not in the bundle: kg/embeddings.h5 (the laptop rebuilds it from the Parquet tables) and
# best-loss-model.pt (the vectors come from trained_model_state_dict.pt). No file exceeds about 1.3 GB, so any
# file system works (FAT32 included). Then commit results/v12_merge/rotate/ and push; the laptop verifies its copy
# against the manifest in git (scripts/runs/v12_import_bundle.sh).
set -euo pipefail

USB="${1:-}"
[ -n "$USB" ] && [ -d "$USB" ] || { echo "usage: $0 <usb_dir> (an existing, mounted folder)" >&2; exit 2; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

OUT=embeddings_output/v1.2/kg
RESULTS=results/v12_merge/rotate
PY="${PYTHON:-python3}"

[ -f "$RESULTS/run_manifest.json" ] || { echo "missing $RESULTS/run_manifest.json: run scripts/runs/v12_rotate.sh full first" >&2; exit 1; }
"$PY" -m scripts.v12.kg_bundle export --kg-dir "$OUT" --dest "$USB/imdb4m_v12_kg_bundle" \
    --manifest-out "$RESULTS/bundle_manifest.json" --run-manifest "$RESULTS/run_manifest.json"
sync
echo "done: git add $RESULTS && git commit -m 'v12 step 5: RotatE bundle manifest' && git push origin main; then eject the drive"
