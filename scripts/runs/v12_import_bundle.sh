#!/usr/bin/env bash
# Merge handover Section 8b, item 7 (laptop): import the RotatE bundle written by scripts/runs/v12_export_bundle.sh.
#
#   git pull origin main      # brings results/v12_merge/rotate/bundle_manifest.json from the workstation
#   bash scripts/runs/v12_import_bundle.sh /media/<user>/<drive>
#
# 1. Reads the bundle manifest from git (HEAD), not from the drive, and stops if the working copy differs from it.
# 2. Stops on a missing file, an extra file or a size mismatch in <usb_dir>/imdb4m_v12_kg_bundle/.
# 3. Copies the bundle to embeddings_output/v1.2/kg.import/, checks every SHA-256 there, then moves it to
#    embeddings_output/v1.2/kg/ (which must not exist yet).
# 4. Rebuilds embeddings_output/v1.2/kg/embeddings.h5 from the Parquet tables (embeddings/kg_storage.py writers) and
#    checks that every group has the same rows and bit-identical vectors as its table
#    (report: results/v12_merge/rotate/bundle_import.json).
# Then run scripts/runs/v12_embeddings.sh full.
set -euo pipefail

USB="${1:-}"
[ -n "$USB" ] && [ -d "$USB" ] || { echo "usage: $0 <usb_dir> (the mounted drive)" >&2; exit 2; }
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

BUNDLE="$USB/imdb4m_v12_kg_bundle"
[ "$(basename "$USB")" = imdb4m_v12_kg_bundle ] && BUNDLE="$USB"
KG_DIR="${KG_DIR:-embeddings_output/v1.2/kg}"
STAGING="$KG_DIR.import"
MANIFEST=results/v12_merge/rotate/bundle_manifest.json
REPORT="${REPORT:-results/v12_merge/rotate/bundle_import.json}"
PY="${PYTHON:-python3}"

echo "== bundle manifest from git"
git cat-file -e "HEAD:$MANIFEST" 2>/dev/null \
  || { echo "$MANIFEST is not committed at HEAD: git pull origin main (the workstation commits it)" >&2; exit 1; }
git diff --quiet HEAD -- "$MANIFEST" \
  || { echo "$MANIFEST differs from git: restore it (git checkout -- $MANIFEST)" >&2; exit 1; }
TMP_MANIFEST="$(mktemp)"
trap 'rm -f "$TMP_MANIFEST"' EXIT
git show "HEAD:$MANIFEST" > "$TMP_MANIFEST"
echo "manifest from commit $(git log -1 --format=%h -- "$MANIFEST")"

echo "== files on the drive ($BUNDLE)"
"$PY" -m scripts.v12.kg_bundle check-set --dir "$BUNDLE" --manifest "$TMP_MANIFEST"

echo "== destination and free space"
[ ! -e "$KG_DIR" ] || { echo "$KG_DIR exists: move it aside (e.g. to embeddings_output/v1.2_run1/kg) and rerun" >&2; exit 1; }
if [ -e "$STAGING" ]; then
  echo "removing $STAGING left by an interrupted import"
  rm -rf "$STAGING"
fi
mkdir -p "$STAGING"
"$PY" - "$TMP_MANIFEST" "$STAGING" <<'EOF' || { echo "not enough free space for the import" >&2; rm -rf "$STAGING"; exit 1; }
import json, shutil, sys
m = json.load(open(sys.argv[1]))
parquet = sum(f["bytes"] for f in m["files"] if f["path"].endswith(".parquet"))
need = int((m["total_bytes"] + 1.4 * parquet) * 1.05)  # the bundle, plus embeddings.h5 (13 GB in the first run)
free = shutil.disk_usage(sys.argv[2]).free
print(f"need about {need / 1e9:.1f} GB (bundle {m['total_bytes'] / 1e9:.1f} GB + embeddings.h5); free {free / 1e9:.1f} GB")
sys.exit(0 if free >= need else 1)
EOF

echo "== copy to $STAGING"
"$PY" -m scripts.v12.kg_bundle copy --src "$BUNDLE" --dest "$STAGING" --manifest "$TMP_MANIFEST"

echo "== SHA-256 of the copies"
"$PY" -m scripts.v12.kg_bundle verify --dir "$STAGING" --manifest "$TMP_MANIFEST" \
  || { echo "the copy in $STAGING does not match the manifest; nothing was moved to $KG_DIR" >&2; exit 1; }
mv "$STAGING" "$KG_DIR"

echo "== rebuild $KG_DIR/embeddings.h5 from the Parquet tables"
"$PY" -m scripts.v12.kg_bundle rebuild-h5 --kg-dir "$KG_DIR" --manifest "$TMP_MANIFEST" --report "$REPORT"
echo "done: bundle verified, embeddings.h5 rebuilt; next: bash scripts/runs/v12_embeddings.sh full"
