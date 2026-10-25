
#!/usr/bin/env bash
# Phase 2 - Five-fold cross-validation.
#
# Usage:
#   bash scripts/run_cv.sh xception
#   bash scripts/run_cv.sh vit
#
# Runs folds sequentially and preserves existing results.

set -euo pipefail

MODEL="${1:?Usage: bash scripts/run_cv.sh xception|vit}"

case "$MODEL" in
  xception)
    BATCH=32
    WORKERS=4
    BACKBONE_LR=1e-4
    HEAD_LR=1e-3
    ;;
  vit)
    BATCH=8
    WORKERS=2
    BACKBONE_LR=1e-5
    HEAD_LR=1e-4
    ;;
  *)
    echo "ERROR: Unknown model '$MODEL'"
    exit 1
    ;;
esac

OUT_ROOT="experiments/cv/$MODEL"
mkdir -p "$OUT_ROOT/logs"

echo "========================================"
echo "HAM10000 FIVE-FOLD CROSS-VALIDATION"
echo "Model: $MODEL"
echo "Maximum epochs: 20"
echo "Head warm-up: 1 epoch"
echo "Early stopping patience: 4"
echo "Batch size: $BATCH"
echo "Workers: $WORKERS"
echo "Backbone LR: $BACKBONE_LR"
echo "Head LR: $HEAD_LR"
echo "========================================"

for FOLD in 0 1 2 3 4; do
  OUT="$OUT_ROOT/fold$FOLD"

  if [[ -f "$OUT/summary.json" && -f "$OUT/best_model.pt" \
        && -f "$OUT/val_predictions.csv" ]]; then
    echo "Fold $FOLD already completed. Skipping."
    continue
  fi

  if [[ -d "$OUT" ]]; then
    echo "ERROR: Incomplete results found in $OUT"
    echo "Inspect this folder before retrying."
    echo "Do not delete checkpoints without checking them."
    exit 1
  fi

  echo ""
  echo "===== $MODEL FOLD $FOLD STARTED: $(date) ====="

  python -m src.training.train \
    --model "$MODEL" \
    --fold "$FOLD" \
    --epochs 20 \
    --freeze-epochs 1 \
    --patience 4 \
    --batch-size "$BATCH" \
    --num-workers "$WORKERS" \
    --backbone-lr "$BACKBONE_LR" \
    --head-lr "$HEAD_LR" \
    --output-dir "$OUT" \
    2>&1 | tee "$OUT_ROOT/logs/fold$FOLD.log"

  echo "===== $MODEL FOLD $FOLD FINISHED: $(date) ====="
done

echo ""
echo "All five folds completed for $MODEL."
