#!/usr/bin/env bash
# Step 5 of the v1.2 merge: retrain RotatE (seven variants) on the v1.2 KG.
#
#   scripts/runs/v12_rotate.sh smoke   # laptop or workstation: --quick --max-triples 50000, all seven variants
#   scripts/runs/v12_rotate.sh full    # workstation (GPU): smoke test, full training, checks
#   scripts/runs/v12_rotate.sh checks  # workstation: checks and run manifest on the existing outputs, no training
#
# The full training keeps every v1.1 default (dim 256, 300 epochs, batch 4096, seed 0, loss stopping with
# patience 20 and min relative delta 0.001, all formats, CUDA). v1.2 took 70-103 min per variant on the
# RTX 3090 workstation, about 10 h for the seven, and writes about 40 GB to embeddings_output/.
set -euo pipefail

MODE="${1:-}"
DEVICE="${DEVICE:-cuda}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

KG_GZ=data/kg/v1.2/imdb_kg_v1.2.ttl.gz
KG=data/kg/v1.2/imdb_kg_v1.2.ttl
KG_GZ_SHA256=63bba980903353014a9a9471b4d8dfaf878f037dd23ddfacf597ba71907c4001
RESULTS=results/v12_merge/rotate
OUT=embeddings_output/v1.2/kg
MIN_FREE_GB=60
PY="${PYTHON:-python3}"

case "$MODE" in
  smoke|full|checks) ;;
  *) echo "usage: $0 smoke|full|checks" >&2; exit 2 ;;
esac

if [ "$MODE" = full ]; then
  mkdir -p embeddings_output
  FREE_GB=$(df -BG --output=avail embeddings_output | tail -1 | tr -dc '0-9')
  if [ "$FREE_GB" -lt "$MIN_FREE_GB" ]; then
    echo "only ${FREE_GB} GB free on the filesystem of embeddings_output/; a full run needs at least ${MIN_FREE_GB} GB" >&2
    exit 1
  fi
fi

echo "== v1.2 KG"
echo "$KG_GZ_SHA256  $KG_GZ" | sha256sum -c -
if [ ! -f "$KG" ] || [ "$KG" -ot "$KG_GZ" ]; then
  gunzip -kc "$KG_GZ" > "$KG.tmp" && mv "$KG.tmp" "$KG"
fi
mkdir -p "$RESULTS"

if [ "$MODE" != checks ]; then
  echo "== smoke test (--quick --max-triples 50000, all variants, device $DEVICE)"
  SMOKE_DIR=embeddings_output/v1.2/kg_smoke
  rm -rf "$SMOKE_DIR"
  "$PY" -m embeddings.kg_rotate --kg "$KG" --output-dir "$SMOKE_DIR" --variant all \
      --quick --max-triples 50000 --device "$DEVICE" --format all 2>&1 | tee "$RESULTS/smoke_log.txt"
  "$PY" -m scripts.v12.check_rotate_outputs --dir "$SMOKE_DIR" --out-dir "$RESULTS" --smoke

  if [ "$MODE" = smoke ]; then
    exit 0
  fi
fi

if [ "$MODE" = full ]; then
  echo "== full training (seven variants)"
  mkdir -p "$OUT"
  "$PY" -m embeddings.kg_rotate --kg "$KG" --output-dir "$OUT" --variant all \
      --dim 256 --epochs 300 --batch-size 4096 --seed 0 \
      --stopping-mode loss --loss-patience 20 --loss-min-relative-delta 0.001 \
      --format all --device cuda 2>&1 | tee "$RESULTS/train_log.txt"
  COMMAND="scripts/runs/v12_rotate.sh full"
else
  echo "== existing outputs in $OUT (no training)"
  missing=0
  for variant in full genre rating decade language all_labels person_labels; do
    if [ ! -f "$OUT/kg_rotate_${variant}_manifest.json" ]; then
      echo "missing $OUT/kg_rotate_${variant}_manifest.json" >&2; missing=1
    fi
  done
  if [ ! -f "$OUT/kg_rotate_runs.json" ]; then
    echo "missing $OUT/kg_rotate_runs.json" >&2; missing=1
  fi
  if [ "$missing" != 0 ]; then
    exit 1
  fi
  COMMAND="scripts/runs/v12_rotate.sh full (training) + checks"
fi

echo "== checks"
"$PY" -m scripts.v12.check_rotate_outputs --dir "$OUT" --out-dir "$RESULTS" --kg "$KG"
cp "$OUT"/kg_rotate_*_manifest.json "$OUT"/kg_rotate_runs.json "$RESULTS"/
"$PY" -m scripts.v12.run_manifest --task "v12-merge step 5: RotatE retraining" --out "$RESULTS/run_manifest.json" \
    --command "$COMMAND" --inputs "$KG_GZ" "$KG" --outputs-dir "$OUT" --seed 0
echo "done: commit $RESULTS and push"
