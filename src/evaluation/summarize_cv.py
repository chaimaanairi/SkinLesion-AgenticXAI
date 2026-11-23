"""Summarise five-fold cross-validation results (Phase 2, Task 4).

Each fold's val_predictions.csv holds the predictions of its best checkpoint.
Together the five validation folds cover the development set exactly once, so
they also form out-of-fold (OOF) predictions, used later for calibration and
model agreement.

Run:
    python -m src.evaluation.summarize_cv --model xception
"""

import argparse
import json

import numpy as np
import pandas as pd

from src import config
from src.data.training_utils import CLASSES
from src.data.transforms import MODEL_NAMES
from src.evaluation.metrics import compute_metrics

N_FOLDS = 5
EXPECTED_DEVELOPMENT_IMAGES = 8011
MAIN_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
    "macro_auc",
    "melanoma_recall",
)
PROB_COLUMNS = [f"prob_{c}" for c in CLASSES]


def load_oof_predictions(model_dir) -> pd.DataFrame:
    """Load and check the best-checkpoint validation predictions of all folds."""
    frames = []
    for fold in range(N_FOLDS):
        path = model_dir / f"fold{fold}" / "val_predictions.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing fold {fold}: {path}")
        frame = pd.read_csv(path)
        frame.insert(0, "fold", fold)
        frames.append(frame)

    oof = pd.concat(frames, ignore_index=True)

    if oof["image_id"].duplicated().any():
        raise RuntimeError("An image appears in more than one validation fold.")
    if len(oof) != EXPECTED_DEVELOPMENT_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_DEVELOPMENT_IMAGES} OOF rows, found {len(oof)}."
        )
    unknown = set(oof["true"]) - set(CLASSES)
    if unknown:
        raise RuntimeError(f"Unknown labels: {sorted(unknown)}")
    return oof


def metrics_for(frame: pd.DataFrame) -> dict:
    """Recompute metrics from a predictions table."""
    y_true = frame["true"].map(list(CLASSES).index).to_numpy()
    probs = frame[PROB_COLUMNS].to_numpy(dtype=np.float64)
    probs = probs / probs.sum(axis=1, keepdims=True)  # remove CSV rounding
    return compute_metrics(y_true, probs, CLASSES)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarise 5-fold CV results.")
    parser.add_argument("--model", required=True, choices=sorted(MODEL_NAMES))
    args = parser.parse_args()

    model_dir = config.ROOT / "experiments" / "cv" / args.model
    oof = load_oof_predictions(model_dir)

    per_fold, per_class_recall = [], []
    for fold, frame in oof.groupby("fold"):
        m = metrics_for(frame)
        per_fold.append({"fold": fold, **{k: m[k] for k in MAIN_METRICS}})
        per_class_recall.append(
            {"fold": fold, **{c: m["per_class"][c]["recall"] for c in CLASSES}}
        )

    folds = pd.DataFrame(per_fold).set_index("fold").astype(float)
    recalls = pd.DataFrame(per_class_recall).set_index("fold")
    pooled = metrics_for(oof)

    summary = pd.DataFrame({"mean": folds.mean(), "std": folds.std(ddof=1)})
    summary["pooled_oof"] = [pooled[k] for k in MAIN_METRICS]

    pd.set_option("display.float_format", "{:.3f}".format)
    print(f"\n========== {args.model.upper()} 5-FOLD CV ==========")
    print("\nPer fold (best checkpoint):")
    print(folds.to_string())
    print("\nMean ± std across folds, and pooled OOF metrics:")
    print(summary.to_string())
    print("\nPer-class recall per fold:")
    print(recalls.to_string())
    print("\nMean per-class recall:")
    print(recalls.mean().to_string())

    folds.to_csv(model_dir / "cv_per_fold.csv")
    summary.to_csv(model_dir / "cv_summary.csv")
    recalls.to_csv(model_dir / "cv_per_class_recall.csv")
    oof.to_csv(model_dir / "oof_predictions.csv", index=False)
    with (model_dir / "cv_pooled_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(pooled, file, indent=2)
    print(f"\nSaved to {model_dir}")


if __name__ == "__main__":
    main()
