#!/usr/bin/env bash
# W2 Steps 3 and 5: CLAP encoding of the person audio, coverage and the W4 analysis input
# (docs/handovers/HANDOVER_W2_person_audio.md). Runs on the workstation (GPU), after scripts/runs/w2_extract.sh.
#
#   MEDIA_DIR=/path/to/media SRC=/path/to/v1.1/embeddings bash scripts/runs/w2_embed.sh
#
# The workstation must have:
#   - the WAVs written by w2_extract.sh in <MEDIA_DIR>/nm*/audio/ and results/w2_person_audio/extraction_rows.csv;
#   - SRC (default: embeddings_output) with the v1.1 video_embeddings.parquet (mirror check, read only);
#   - <MEDIA_DIR>/entity_cache.json (optional; cross-checks the generic scanner, embeddings/scanner.py);
#   - an NVIDIA GPU, and python3 with torch (CUDA), transformers, librosa, soundfile, h5py, pyarrow, rdflib,
#     scikit-learn and matplotlib (the same environment as scripts/runs/v12_embeddings.sh);
#   - the CLAP model laion/larger_clap_music_and_speech in the Hugging Face cache (AudioEmbedder loads it with
#     local_files_only=True; it was used for the v1.1 soundtracks);
#   - about 50 MB free for the embedding table in OUT.
#
# OUT (default embeddings_output/v1.2/person_audio) is git-ignored and goes to Zenodo. If embeddings_output/v1.2/
# is moved aside for the final rebuild (merge handover, Section 8b, item 5), move person_audio/ back afterwards.
# Step 6 (audio triples) runs on the laptop: python -m scripts.w2.audio_triples
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

MEDIA_DIR="${MEDIA_DIR:-output}"
SRC="${SRC:-embeddings_output}"
OUT="${OUT:-embeddings_output/v1.2/person_audio}"
DEVICE="${DEVICE:-cuda}"
KG_GZ="${KG_GZ:-data/kg/v1.2/imdb_kg_v1.2.ttl.gz}"
RESULTS="${RESULTS:-results/w2_person_audio}"
ROWS=$RESULTS/extraction_rows.csv
CACHE="${CACHE:-$MEDIA_DIR/entity_cache.json}"
PY="${PYTHON:-python3}"

echo "== input checks"
[ -f "$ROWS" ] || { echo "missing $ROWS: run scripts/runs/w2_extract.sh first" >&2; exit 1; }
[ -d "$MEDIA_DIR" ] || { echo "MEDIA_DIR $MEDIA_DIR does not exist (set MEDIA_DIR)" >&2; exit 1; }
for f in "$SRC/video_embeddings.parquet" "$KG_GZ"; do
  [ -f "$f" ] || { echo "missing $f (set SRC)" >&2; exit 1; }
done
"$PY" - "$ROWS" "$MEDIA_DIR" <<'EOF'
import csv, sys
from pathlib import Path
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["flag"] in ("ok", "silent")]
missing = [r["wav_file"] for r in rows if not (Path(sys.argv[2]) / r["wav_file"]).is_file()]
print(f"WAVs to encode: {len(rows)}; missing: {len(missing)}")
sys.exit(1 if missing or not rows else 0)
EOF
"$PY" -c "import torch, transformers, librosa, soundfile, h5py, pyarrow, rdflib, sklearn, matplotlib" \
  || { echo "python environment incomplete (see the header)" >&2; exit 1; }
if [ "$DEVICE" = cuda ]; then
  "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
    || { echo "CUDA not available (set DEVICE=cpu only for a test)" >&2; exit 1; }
fi
"$PY" -c "
from embeddings.audio_embedder import AudioEmbedder
e = AudioEmbedder(device='$DEVICE'); e.load_model(); print('CLAP model found:', e.model_id)
" || { echo "CLAP model not in the Hugging Face cache" >&2; exit 1; }
cache=()
[ -f "$CACHE" ] && cache=(--cache "$CACHE")

echo "== Step 3: CLAP encoding (device $DEVICE)"
if ! "$PY" -m scripts.w2.embed_audio --media-dir "$MEDIA_DIR" --rows "$ROWS" \
    --video-table "$SRC/video_embeddings.parquet" --out-dir "$OUT" --report-dir "$RESULTS" --device "$DEVICE" \
    "${cache[@]}" 2>&1 | tee "$RESULTS/embedding_log.txt"; then
  echo "embedding checks failed: see $RESULTS" >&2
  exit 1
fi

echo "== Step 5: coverage and analysis input"
"$PY" -m scripts.w2.coverage --table "$OUT/person_audio_embeddings.parquet" --kg "$KG_GZ" --out-dir "$RESULTS"

echo "done: git add $RESULTS && git commit -m 'w2: CLAP person audio on the workstation' && git push origin <branch>"
