#!/usr/bin/env bash
# W2 Steps 1, 2 and 4.1: inventory, audio extraction, listening sheet (docs/handovers/HANDOVER_W2_person_audio.md).
# Runs on the workstation (CPU only; the person videos are only there).
#
#   MEDIA_DIR=/path/to/media SRC=/path/to/v1.1/embeddings bash scripts/runs/w2_extract.sh
#
# The workstation must have:
#   - MEDIA_DIR (default: output): the media folder with one folder per person, <MEDIA_DIR>/nm*/videos/vi<id>_*.mp4
#     (3,977 files expected), and no nm*/audio/ folder yet (this script creates them).
#   - SRC (default: embeddings_output): the v1.1 Zenodo tables video_embeddings.parquet, image_embeddings.parquet
#     and text_embeddings.parquet (read only).
#   - data/kg/v1.2/imdb_kg_v1.2.ttl.gz (in git).
#   - ffmpeg and ffprobe on PATH; python3 with numpy, pyarrow and rdflib.
#   - Free space on the file system of MEDIA_DIR for the WAVs: 48 kHz mono 16-bit = 96 kB/s = 345.6 MB per hour,
#     about 42 GB for 120 h, about 46 GB counting shared videos once per person. The script computes the exact
#     need from the inventory and stops if less than that plus 10% (and at least MIN_FREE_GB) is free.
#
# Outputs: results/w2_person_audio/{inventory.json,inventory_files.csv,extraction_rows.csv,extraction_report.json,
# listening_sheet.csv,run_manifest_*.json}; WAVs in <MEDIA_DIR>/nm*/audio/ (never committed).
# COPY_CLIPS=1 also copies the 50 sampled clips to listening_clips/ (git-ignored) for the listening check.
# RESUME=1 continues an interrupted extraction (re-uses the WAVs this script already wrote).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

MEDIA_DIR="${MEDIA_DIR:-output}"
SRC="${SRC:-embeddings_output}"
KG_GZ="${KG_GZ:-data/kg/v1.2/imdb_kg_v1.2.ttl.gz}"
RESULTS="${RESULTS:-results/w2_person_audio}"
WORKERS="${WORKERS:-8}"
MIN_FREE_GB="${MIN_FREE_GB:-50}"
PY="${PYTHON:-python3}"

echo "== input checks"
for t in ffmpeg ffprobe "$PY"; do command -v "$t" >/dev/null || { echo "missing $t on PATH" >&2; exit 1; }; done
"$PY" -c "import numpy, pyarrow, rdflib" || { echo "python needs numpy, pyarrow, rdflib" >&2; exit 1; }
[ -d "$MEDIA_DIR" ] || { echo "MEDIA_DIR $MEDIA_DIR does not exist (set MEDIA_DIR)" >&2; exit 1; }
n_videos=$(find "$MEDIA_DIR" -mindepth 3 -maxdepth 3 -path "$MEDIA_DIR/nm*/videos/*.mp4" | wc -l)
[ "$n_videos" -gt 0 ] || { echo "no $MEDIA_DIR/nm*/videos/*.mp4 found" >&2; exit 1; }
echo "person video files: $n_videos (expected about 3,977)"
for f in "$SRC"/{video,image,text}_embeddings.parquet "$KG_GZ"; do
  [ -f "$f" ] || { echo "missing $f (set SRC for the v1.1 tables)" >&2; exit 1; }
done
if [ "${RESUME:-0}" != 1 ] && compgen -G "$MEDIA_DIR/nm*/audio" >/dev/null; then
  echo "some persons already have an audio/ folder: stop and check them first" >&2
  exit 1
fi
mkdir -p "$RESULTS"

echo "== Step 1: inventory"
"$PY" -m scripts.w2.inventory --media-dir "$MEDIA_DIR" --embed-dir "$SRC" --kg "$KG_GZ" --out-dir "$RESULTS" \
    --workers "$WORKERS" || { [ "${RESUME:-0}" = 1 ] || { echo "inventory check failed" >&2; exit 1; }; }

echo "== free space"
need_bytes=$("$PY" -c "import json; print(json.load(open('$RESULTS/inventory.json'))['estimated_wav_bytes'])")
need_gb=$(( (need_bytes * 11 / 10) / 1000000000 + 1 ))
[ "$need_gb" -ge "$MIN_FREE_GB" ] || need_gb=$MIN_FREE_GB
free_gb=$(( $(df -P -B1 "$MEDIA_DIR" | awk 'NR==2 {print $4}') / 1000000000 ))
echo "WAVs need about $(( need_bytes / 1000000000 )) GB; requiring $need_gb GB; free $free_gb GB on $(df -P "$MEDIA_DIR" | awk 'NR==2 {print $6}')"
[ "$free_gb" -ge "$need_gb" ] || { echo "not enough free space for the WAVs" >&2; exit 1; }

echo "== Step 2: extraction"
resume=()
[ "${RESUME:-0}" = 1 ] && resume=(--resume)
set +e
"$PY" -m scripts.w2.extract_audio --media-dir "$MEDIA_DIR" --out-dir "$RESULTS" --workers "$WORKERS" "${resume[@]}"
rc=$?
set -e
case $rc in
  0) ;;
  3) echo "more than 5% of the videos have no audio stream or failed: check them before continuing" >&2 ;;
  *) echo "extraction failed (exit $rc)" >&2; exit $rc ;;
esac

echo "== Step 4.1: listening sheet (50 clips, seed 0)"
copy=()
[ "${COPY_CLIPS:-0}" = 1 ] && copy=(--media-dir "$MEDIA_DIR" --copy-to listening_clips)
if [ -f "$RESULTS/listening_sheet.csv" ]; then
  echo "listening_sheet.csv exists; not overwritten"
else
  "$PY" -m scripts.w2.listening_sheet --rows "$RESULTS/extraction_rows.csv" --kg "$KG_GZ" \
      --out "$RESULTS/listening_sheet.csv" --n "${LISTEN_N:-50}" "${copy[@]}"
fi

echo "done: git add $RESULTS && git commit -m 'w2: inventory and extraction on the workstation' && git push origin <branch>"
exit $rc
