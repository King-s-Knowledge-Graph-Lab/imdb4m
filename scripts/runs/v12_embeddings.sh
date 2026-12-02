#!/usr/bin/env bash
# Step 6 of the v1.2 merge: align the image/video/audio tables, re-embed text, export the analysis inputs.
#
#   scripts/runs/v12_embeddings.sh smoke    # media alignment, text scan (no vectors)
#   scripts/runs/v12_embeddings.sh parity   # laptop (GPU): media alignment and text only, compared with the first
#                                           # run's analysis inputs (e977872); writes results/v12_merge/parity/
#   scripts/runs/v12_embeddings.sh full     # laptop (GPU): everything, after scripts/runs/v12_import_bundle.sh
#
# SRC is the directory with the v1.1 Zenodo embedding files (default embeddings_output; read only). Each file is
# checked against the SHA-256 recorded by the first run (e977872); the script stops on a mismatch. Media alignment
# needs {image,video,audio}_embeddings.parquet. The v1.1 analysis export (seed_movie_embeddings_v11.parquet) does not
# change between runs: when the committed file is in git and unmodified it is reused, and SRC needs nothing else.
# V11_EXPORT=1 rebuilds it, which also needs text_embeddings.parquet, kg_embeddings.parquet and the four held-out
# RotatE tables kg_heldout_{genre,rating,decade,language}_embeddings.parquet.
# TEXT_BATCH (default 32, as on the RTX 3090) is the BGE batch size; BGE-large in fp16 peaks at about 1 GB at 32
# windows of 512 tokens, so it fits the 8 GB RTX A2000.
# The synopsis text (data/text/synopses/synopsis.json) is private: it is read in memory by the text
# scanner and never written to an output (the checks verify that the tables hold no text).
set -euo pipefail

MODE="${1:-}"
DEVICE="${DEVICE:-cuda}"
TEXT_BATCH="${TEXT_BATCH:-32}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

KG_GZ=data/kg/v1.2/imdb_kg_v1.2.ttl.gz
KG=data/kg/v1.2/imdb_kg_v1.2.ttl
KG_GZ_SHA256=63bba980903353014a9a9471b4d8dfaf878f037dd23ddfacf597ba71907c4001
KG_V11=data/kg/imdb_kg_cleaned.ttl
IRI_MAP=data/kg/v1.2/iri_map.tsv
SYNOPSIS=data/text/synopses/synopsis.json
SRC="${SRC:-embeddings_output}"
RESULTS=results/v12_merge/embeddings
INPUTS=results/v12_merge/analysis_inputs
V11_TABLE=$INPUTS/seed_movie_embeddings_v11.parquet
PARITY_REF=e977872
PY="${PYTHON:-python3}"

# v1.1 Zenodo files (10.5281/zenodo.20057840) as recorded in the first run's run manifests (e977872).
declare -A V11_SHA256=(
  [image_embeddings.parquet]=1ad16408c913d5ad337a8af1a17cb0524c480c161e1236f353279b0f6b9dc407
  [video_embeddings.parquet]=e476527b04fe049d57d8ec7dbf6900a25cc9661f4f6c2f9e3022ff9be14fe012
  [audio_embeddings.parquet]=de6a616eebed265d5cdd83eb0d1cbcdcc8ca38f3a3627466b812292a57b54fc8
  [text_embeddings.parquet]=73170f77cafb0a0bff339a33fa844000fde8d42ffa889ba83f3b5b1214d53845
  [kg_embeddings.parquet]=7d46c1062193cdfa1e5aa61c63abc315478d82258a3c72cef22783ce2c7b4394
)

case "$MODE" in
  smoke) OUT=embeddings_output/v1.2_smoke ;;
  parity) OUT=embeddings_output/v1.2_parity; RESULTS=results/v12_merge/parity ;;
  full) OUT=embeddings_output/v1.2 ;;
  *) echo "usage: $0 smoke|parity|full" >&2; exit 2 ;;
esac

# The v1.1 export runs when asked for (V11_EXPORT=1) or when the committed table is missing or modified.
V11_EXPORT="${V11_EXPORT:-0}"
[ "$MODE" != parity ] || V11_EXPORT=0
if [ "$MODE" != parity ] && [ "$V11_EXPORT" != 1 ]; then
  if ! git cat-file -e "HEAD:$V11_TABLE" 2>/dev/null || ! git diff --quiet HEAD -- "$V11_TABLE"; then
    echo "$V11_TABLE is not committed or differs from git: the v1.1 export runs"
    V11_EXPORT=1
  fi
fi

echo "== v1.2 KG"
echo "$KG_GZ_SHA256  $KG_GZ" | sha256sum -c -
if [ ! -f "$KG" ] || [ "$KG" -ot "$KG_GZ" ]; then
  gunzip -kc "$KG_GZ" > "$KG.tmp" && mv "$KG.tmp" "$KG"
fi

echo "== v1.1 inputs in $SRC (SHA-256 as in the first run, $PARITY_REF)"
v11_files=(image_embeddings.parquet video_embeddings.parquet audio_embeddings.parquet)
if [ "$V11_EXPORT" = 1 ]; then
  v11_files+=(text_embeddings.parquet kg_embeddings.parquet)
  for h in genre rating decade language; do
    f="$SRC/kg_heldout_${h}_embeddings.parquet"
    [ -f "$f" ] || { echo "missing v1.1 embedding file $f (set SRC; needed by the v1.1 export)" >&2; exit 1; }
  done
fi
for name in "${v11_files[@]}"; do
  f="$SRC/$name"
  [ -f "$f" ] || { echo "missing v1.1 embedding file $f (set SRC)" >&2; exit 1; }
  echo "${V11_SHA256[$name]}  $f" | sha256sum -c - \
    || { echo "$f differs from the v1.1 file of the first run: stop and report" >&2; exit 1; }
done
mkdir -p "$RESULTS" "$OUT"

if [ "$MODE" = full ]; then
  for v in full genre rating decade language all_labels person_labels; do
    [ -f "$OUT/kg/kg_rotate_${v}_manifest.json" ] || {
      echo "missing $OUT/kg/kg_rotate_${v}_manifest.json: run scripts/runs/v12_import_bundle.sh first" >&2; exit 1; }
  done
fi

echo "== image, video, audio: rewrite kg_uri with $IRI_MAP"
"$PY" -m scripts.v12.align_media_embeddings --src-dir "$SRC" --iri-map "$IRI_MAP" --out-dir "$OUT" --kg "$KG"

if [ "$MODE" = smoke ]; then
  echo "== text: scan only (no vectors)"
  "$PY" -m embeddings.embed_all --modality text --kg "$KG" --synopsis "$SYNOPSIS" \
      --output-dir "$OUT/text" --progress-file "$OUT/text/embed_progress.json" --scan-only
  "$PY" -m scripts.v12.check_embeddings_v12 --dir "$OUT" --out-dir "$RESULTS" --synopsis "$SYNOPSIS" --smoke
  if [ "$V11_EXPORT" = 1 ]; then
    echo "== v1.1 analysis-input export (validation only, written to $OUT/analysis_inputs_v11)"
    "$PY" -m scripts.v12.export_analysis_inputs --version v1.1 --kg "$KG_V11" --embed-dir "$SRC" \
        --out-dir "$OUT/analysis_inputs_v11" > "$OUT/analysis_inputs_v11.log" 2>&1
    "$PY" - "$OUT/analysis_inputs_v11/export_report_v11.json" <<'EOF'
import json, sys
r = json.load(open(sys.argv[1]))["movie_table"]
print("v1.1 seed-movie table:", r["rows"], "rows; non-null", r["non_null"], "; text_avg check", r["text_avg_check"])
EOF
  else
    echo "== v1.1 analysis-input export: reusing the committed $V11_TABLE"
  fi
  exit 0
fi

echo "== text: BGE on abstract, synopsis, reviewBody, caption, bio (device $DEVICE, batch $TEXT_BATCH)"
"$PY" -m embeddings.embed_all --modality text --kg "$KG" --synopsis "$SYNOPSIS" \
    --output-dir "$OUT/text" --progress-file "$OUT/text/embed_progress.json" \
    --device "$DEVICE" --text-batch "$TEXT_BATCH" --text-local-files-only 2>&1 | tee "$RESULTS/text_log.txt"

echo "== checks"
"$PY" -m scripts.v12.check_embeddings_v12 --dir "$OUT" --out-dir "$RESULTS" --synopsis "$SYNOPSIS"
cp "$OUT/alignment_report.json" "$OUT/text/text_sources.json" "$OUT/text/text_windows.json" "$RESULTS"/
[ ! -f "$OUT/text/embed_failures.json" ] || cp "$OUT/text/embed_failures.json" "$RESULTS"/

if [ "$MODE" = parity ]; then
  echo "== parity with the first run's analysis inputs ($PARITY_REF)"
  REF_DIR="$(mktemp -d)"
  trap 'rm -rf "$REF_DIR"' EXIT
  for f in seed_movie_embeddings.parquet person_embeddings.parquet run_manifest.json; do
    git show "$PARITY_REF:$INPUTS/$f" > "$REF_DIR/$f"
  done
  set +e
  "$PY" -m scripts.v12.check_parity --dir "$OUT" --kg "$KG" --reference-dir "$REF_DIR" --reference-commit "$PARITY_REF" \
      --out "$RESULTS/parity_report.json"
  rc=$?
  set -e
  "$PY" -m scripts.v12.run_manifest --task "v12-merge step 6: laptop parity with the first run" \
      --out "$RESULTS/run_manifest.json" --command "TEXT_BATCH=$TEXT_BATCH scripts/runs/v12_embeddings.sh parity" \
      --inputs "$KG_GZ" "$KG" "$IRI_MAP" "$SYNOPSIS" "$SRC"/{image,video,audio}_embeddings.parquet \
      --outputs-dir "$OUT" --seed 0
  [ "$rc" = 0 ] || { echo "parity check failed: see $RESULTS/parity_report.json; stop" >&2; exit "$rc"; }
  echo "done: commit $RESULTS and push"
  exit 0
fi

echo "== analysis inputs"
mkdir -p "$INPUTS"
"$PY" -m scripts.v12.export_analysis_inputs --version v1.2 --kg "$KG" --embed-dir "$OUT" --out-dir "$INPUTS"
v11_inputs=()
if [ "$V11_EXPORT" = 1 ]; then
  "$PY" -m scripts.v12.export_analysis_inputs --version v1.1 --kg "$KG_V11" --embed-dir "$SRC" --out-dir "$INPUTS"
  v11_inputs=("$SRC"/{text,kg}_embeddings.parquet "$SRC"/kg_heldout_{genre,rating,decade,language}_embeddings.parquet)
else
  echo "v1.1 export: reusing the committed $V11_TABLE ($(git log -1 --format=%h -- "$V11_TABLE"))"
fi

echo "== manifests"
"$PY" -m scripts.v12.embeddings_manifest --dir "$OUT" --out results/v12_merge/embeddings_manifest.json
"$PY" -m scripts.v12.run_manifest --task "v12-merge step 6: embedding alignment and text re-embedding" \
    --out "$RESULTS/run_manifest.json" --command "TEXT_BATCH=$TEXT_BATCH scripts/runs/v12_embeddings.sh full" \
    --inputs "$KG_GZ" "$KG" "$IRI_MAP" "$SYNOPSIS" "$SRC"/{image,video,audio}_embeddings.parquet \
    --outputs-dir "$OUT" --seed 0
"$PY" -m scripts.v12.run_manifest --task "v12-merge step 6: analysis inputs (W3, W4, W5)" \
    --out "$INPUTS/run_manifest.json" --command "V11_EXPORT=$V11_EXPORT scripts/runs/v12_embeddings.sh full" \
    --inputs "$KG_GZ" "$KG_V11" "$SRC"/{image,video,audio}_embeddings.parquet "${v11_inputs[@]}" \
    --outputs-dir "$INPUTS" --seed 0

echo "== v1.1 embedding namespace outside the changelog (D18)"
{ git grep -n "imdb4m[.]org" -- . ':!CHANGELOG.md' ':!docs/handovers' \
    ':!results/v12_merge/embeddings/step6_preparation.md' ':!results/v12_merge/embeddings/namespace_grep.txt' || true; } | tee "$RESULTS/namespace_grep.txt"
echo "done: commit $RESULTS, $INPUTS and results/v12_merge/embeddings_manifest.json, and push"
