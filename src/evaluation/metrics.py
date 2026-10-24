
"""Classification metrics for HAM10000.

Phase 2 - CNN and Vision Transformer training.

HAM10000 contains seven imbalanced diagnostic classes.
Accuracy alone is insufficient, so evaluation emphasizes:

- Balanced accuracy
- Macro-F1
- Macro precision and recall
- Weighted F1
- Multiclass macro ROC-AUC
- Melanoma recall
- Per-class metrics
- Confusion matrix

Class ordering must match the model output and dataset labels.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.data.training_utils import CLASSES

MELANOMA = "mel"


def compute_metrics(
    y_true,
    probabilities,
    classes=CLASSES,
) -> dict:
    """Compute classification metrics from labels and probabilities.

    Args:
        y_true: Integer class indices, shape (n_samples,).
        probabilities: Softmax probabilities,
            shape (n_samples, n_classes).
        classes: Class names in model-output order.

    Returns:
        Dictionary containing aggregate and per-class metrics.
    """
    classes = list(classes)
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities, dtype=np.float64)

    if not classes or len(classes) != len(set(classes)):
        raise ValueError("Class names must be nonempty and unique")

    if y_true.ndim != 1 or len(y_true) == 0:
        raise ValueError("y_true must be a nonempty 1D array")

    n_classes = len(classes)
    n_samples = len(y_true)

    if probabilities.shape != (n_samples, n_classes):
        raise ValueError(
            "probabilities must have shape "
            f"({n_samples}, {n_classes}), "
            f"got {probabilities.shape}"
        )

    if not np.issubdtype(y_true.dtype, np.integer):
        raise ValueError("y_true must contain integer class indices")

    if np.any((y_true < 0) | (y_true >= n_classes)):
        raise ValueError("y_true contains invalid class indices")

    if not np.isfinite(probabilities).all():
        raise ValueError("probabilities contain NaN or infinity")

    if np.any(probabilities < 0):
        raise ValueError("probabilities cannot be negative")

    row_sums = probabilities.sum(axis=1)

    if not np.allclose(row_sums, 1.0, atol=1e-5):
        raise ValueError(
            "Each probability row must sum to 1. "
            "Apply softmax before computing metrics."
        )

    labels = np.arange(n_classes)
    predictions = probabilities.argmax(axis=1)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        predictions,
        labels=labels,
        zero_division=0,
    )

    per_class = {
        name: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, name in enumerate(classes)
    }

    macro_auc = None

    # Multiclass ROC-AUC is meaningful only if all classes
    # occur in the evaluation labels.
    if len(np.unique(y_true)) == n_classes:
        try:
            auc = roc_auc_score(
                y_true,
                probabilities,
                multi_class="ovr",
                average="macro",
                labels=labels,
            )

            if np.isfinite(auc):
                macro_auc = float(auc)

        except ValueError:
            macro_auc = None

    melanoma_recall = (
        per_class[MELANOMA]["recall"]
        if MELANOMA in per_class
        else None
    )

    return {
        "n_samples": int(n_samples),
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                predictions,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "macro_auc": macro_auc,
        "melanoma_recall": melanoma_recall,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
            labels=labels,
        ).tolist(),
    }


def format_summary(metrics: dict) -> str:
    """Return a concise metrics summary for training logs."""
    parts = [
        f"acc {metrics['accuracy']:.3f}",
        f"bal_acc {metrics['balanced_accuracy']:.3f}",
        f"macro_f1 {metrics['macro_f1']:.3f}",
    ]

    melanoma_recall = metrics.get("melanoma_recall")

    if melanoma_recall is not None:
        parts.append(f"mel_recall {melanoma_recall:.3f}")
    else:
        parts.append("mel_recall N/A")

    macro_auc = metrics.get("macro_auc")

    if macro_auc is not None:
        parts.append(f"auc {macro_auc:.3f}")

    return " | ".join(parts)
