#!/usr/bin/env bash
# Phase 2 - Five-fold cross-validation.
#
# Usage:
#   bash scripts/run_cv.sh <model>
#   models: xception inceptionv3 densenet201 vit vit_hybrid dinov2 swinv2
#
# Learning rates follow the frozen family rule:
#   CNN:         backbone 1e-4, head 1e-3
#   Transformer: backbone 1e-5, head 1e-4
#
# Batch sizes and workers per model come from the Phase 2 benchmarks
# (experiments/benchmarks/, docs/decisions.md):
#   - BatchNorm CNNs use batch 32 (small batches give noisy BatchNorm statistics).
#   - Transformers use LayerNorm; batch size is chosen for speed and memory.
#
# Runs folds sequentially and preserves existing results.

set -euo pipefail

MODELS="xception|inceptionv3|densenet201|vit|vit_hybrid|dinov2|swinv2"
MODEL="${1:?Usage: bash scripts/run_cv.sh $MODELS}"

# Family-specific learning rates (frozen rule).
case "$MODEL" in
  xception|inceptionv3|densenet201)
    FAMILY="cnn"
    BACKBONE_LR=1e-4
    HEAD_LR=1e-3
    ;;
  vit|vit_hybrid|dinov2|swinv2)
    FAMILY="transformer"
    BACKBONE_LR=1e-5
    HEAD_LR=1e-4
    ;;
  *)
    echo "ERROR: Unknown model '$MODEL'. Choose: $MODELS"
    exit 1
    ;;
esac

# Model-specific batch sizes and data-loading workers (from benchmarks).
case "$MODEL" in
  xception)    BATCH=32; WORKERS=4 ;;  # benchmarked: 23.1 img/s (real runs)
  inceptionv3) BATCH=32; WORKERS=4 ;;  # benchmarked: 32.1 img/s
  densenet201) BATCH=32; WORKERS=4 ;;  # benchmarked: 28.2 img/s
  vit)         BATCH=8;  WORKERS=2 ;;  # benchmarked: 16.3 img/s (bs16 no faster)
  vit_hybrid)  BATCH=8;  WORKERS=2 ;;  # benchmarked: 11.1 img/s
  dinov2)      BATCH=8;  WORKERS=2 ;;  # benchmarked: 11.4 img/s
  swinv2)      BATCH=16; WORKERS=2 ;;  # benchmarked: 22.8 img/s
esac

OUT_ROOT="experiments/cv/$MODEL"
mkdir -p "$OUT_ROOT/logs"

echo "========================================"
echo "HAM10000 FIVE-FOLD CROSS-VALIDATION"
echo "Model: $MODEL ($FAMILY)"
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