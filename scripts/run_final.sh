#!/usr/bin/env bash
# Train the five Phase 2b final models on all development images.
# Settings come from configs/frozen_phase2b.json. Completed models are skipped.
set -euo pipefail

LOG_DIR="experiments/final/logs"
mkdir -p "$LOG_DIR"

# model:workers (CNNs 4, transformers 2, as in run_cv.sh)
for entry in swinv2:2 vit_hybrid:2 densenet201:4 inceptionv3:4 dinov2:2; do
  model="${entry%%:*}"
  workers="${entry##*:}"
  out="experiments/final/$model"

  if [[ -f "$out/final_model.pt" ]]; then
    echo "[$(date '+%H:%M')] $model already trained, skipping."
    continue
  fi
  if [[ -d "$out" ]]; then
    echo "ERROR: $out exists without final_model.pt (interrupted run?). Inspect and remove it."
    exit 1
  fi

  echo "[$(date '+%H:%M')] Training $model ..."
  python -m src.training.train_final --model "$model" --num-workers "$workers" \
    2>&1 | tee "$LOG_DIR/$model.log"
done

echo "[$(date '+%H:%M')] All final models trained."
