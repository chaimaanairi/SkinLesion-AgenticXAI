"""Post-hoc calibration and melanoma decision threshold (Phase 2, Task 5).

Uses only the out-of-fold (OOF) validation predictions from 5-fold CV.
The test set is not touched.

1. Temperature scaling: one temperature T per model, chosen to minimise the
   negative log-likelihood (NLL). It changes confidence, never the argmax class.
2. Melanoma threshold: predict "mel" whenever p(mel) >= t, otherwise argmax.
   t is the lowest threshold whose macro-F1 stays within MAX_F1_DROP of argmax.

Both are evaluated with cross-fitting (fit on 4 folds, apply to the 5th), so the
reported numbers are never measured on the data they were fitted on. The final
T and t are then refitted on all OOF predictions, for use on the test set.

Run:
    python -m src.evaluation.calibrate --model xception
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, recall_score

from src import config
from src.data.training_utils import CLASSES
from src.data.transforms import MODEL_NAMES

PROB_COLUMNS = [f"prob_{c}" for c in CLASSES]
MEL = list(CLASSES).index("mel")
N_BINS = 15
MAX_F1_DROP = 0.01
THRESHOLDS = np.round(np.arange(0.05, 0.51, 0.01), 2)
EPS = 1e-12


def load_oof(model: str):
    """Load and validate out-of-fold probabilities and labels."""
    path = config.ROOT / "experiments" / "cv" / model / "oof_predictions.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run summarize_cv first.")

    oof = pd.read_csv(path)

    required = {"image_id", "true", "fold", *PROB_COLUMNS}
    missing = required - set(oof.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if len(oof) != 8011 or not oof["image_id"].is_unique:
        raise ValueError("Invalid OOF coverage or duplicate image IDs.")

    expected_counts = {0: 1603, 1: 1602, 2: 1602, 3: 1602, 4: 1602}
    if oof["fold"].value_counts().to_dict() != expected_counts:
        raise ValueError("Unexpected CV fold sizes.")

    labels = list(CLASSES)
    y = oof["true"].map({name: i for i, name in enumerate(labels)})
    if y.isna().any():
        raise ValueError("Unknown or missing diagnostic labels.")

    probs = oof[PROB_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(probs).all() or (probs < 0).any():
        raise ValueError("Invalid probability values.")

    row_sums = probs.sum(axis=1, keepdims=True)
    if (row_sums <= 0).any():
        raise ValueError("Probability rows must have positive sums.")
    if not np.allclose(row_sums, 1.0, atol=1e-3):
        raise ValueError("Probability rows do not sum to approximately one.")

    probs = probs / row_sums

    return y.to_numpy(dtype=int), probs, oof["fold"].to_numpy()


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Softmax(log(p) / T). log(p) equals the logits up to a per-row constant."""
    logits = np.log(np.clip(probs, EPS, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def nll(y: np.ndarray, probs: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], EPS, 1.0))))


def fit_temperature(y: np.ndarray, probs: np.ndarray) -> float:
    result = minimize_scalar(
        lambda log_t: nll(y, apply_temperature(probs, np.exp(log_t))),
        bounds=(np.log(0.05), np.log(20.0)),
        method="bounded",
    )
    return float(np.exp(result.x))


def ece(y: np.ndarray, probs: np.ndarray, n_bins: int = N_BINS) -> float:
    """Expected calibration error of the top-1 confidence."""
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        in_bin = (confidence > low) & (confidence <= high)
        if in_bin.any():
            gap = abs(correct[in_bin].mean() - confidence[in_bin].mean())
            total += in_bin.mean() * gap
    return float(total)


def predict(probs: np.ndarray, mel_threshold: float | None = None) -> np.ndarray:
    pred = probs.argmax(axis=1)
    if mel_threshold is not None:
        pred = np.where(probs[:, MEL] >= mel_threshold, MEL, pred)
    return pred


def decision_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    labels = np.arange(len(CLASSES))
    predicted_mel = pred == MEL
    return {
        "macro_f1": float(
            f1_score(y, pred, labels=labels, average="macro", zero_division=0)
        ),
        "balanced_accuracy": float(
            recall_score(y, pred, labels=labels, average="macro", zero_division=0)
        ),
        "melanoma_recall": float(np.mean(pred[y == MEL] == MEL)),
        "melanoma_precision": (
            float(np.mean(y[predicted_mel] == MEL)) if predicted_mel.any() else 0.0
        ),
    }


def choose_threshold(y: np.ndarray, probs: np.ndarray) -> float | None:
    """Lowest threshold (most melanoma-sensitive) that keeps macro-F1 within budget."""
    baseline = decision_metrics(y, predict(probs))["macro_f1"]
    for threshold in THRESHOLDS:
        f1 = decision_metrics(y, predict(probs, threshold))["macro_f1"]
        if f1 >= baseline - MAX_F1_DROP:
            return float(threshold)
    return None  # no threshold qualifies: keep plain argmax


def cross_fit(y: np.ndarray, probs: np.ndarray, folds: np.ndarray):
    """Fit T and t on 4 folds, apply them to the held-out fold."""
    calibrated = np.empty_like(probs)
    thresholded = np.empty(len(y), dtype=int)
    rows = []
    for fold in np.unique(folds):
        fit, held = folds != fold, folds == fold
        temperature = fit_temperature(y[fit], probs[fit])
        threshold = choose_threshold(y[fit], apply_temperature(probs[fit], temperature))
        calibrated[held] = apply_temperature(probs[held], temperature)
        thresholded[held] = predict(calibrated[held], threshold)
        rows.append(
            {
                "held_out_fold": int(fold),
                "temperature": temperature,
                "mel_threshold": threshold,
            }
        )
    return calibrated, thresholded, rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibration and melanoma threshold.")
    parser.add_argument("--model", required=True, choices=sorted(MODEL_NAMES))
    args = parser.parse_args()

    y, probs, folds = load_oof(args.model)
    calibrated, thresholded, per_fold = cross_fit(y, probs, folds)

    before = {"nll": nll(y, probs), "ece": ece(y, probs)}
    after = {"nll": nll(y, calibrated), "ece": ece(y, calibrated)}
    argmax_metrics = decision_metrics(y, predict(probs))
    threshold_metrics = decision_metrics(y, thresholded)

    final_temperature = fit_temperature(y, probs)
    final_threshold = choose_threshold(y, apply_temperature(probs, final_temperature))

    print(
        f"\n========== {args.model.upper()} CALIBRATION (OOF, cross-fitted) =========="
    )
    print("\nPer-fold fitted parameters:")
    print(pd.DataFrame(per_fold).to_string(index=False, float_format="{:.3f}".format))

    print("\nCalibration          NLL     ECE")
    print(f"  before          {before['nll']:.3f}   {before['ece']:.3f}")
    print(f"  after (T)       {after['nll']:.3f}   {after['ece']:.3f}")

    print("\nDecision rule        macro_F1  bal_acc  mel_recall  mel_precision")
    for name, m in (("argmax", argmax_metrics), ("mel threshold", threshold_metrics)):
        print(
            f"  {name:16s}  {m['macro_f1']:.3f}     {m['balanced_accuracy']:.3f}"
            f"    {m['melanoma_recall']:.3f}       {m['melanoma_precision']:.3f}"
        )

    print("\nFinal parameters (fitted on all OOF predictions, used on the test set):")
    print(f"  temperature T = {final_temperature:.3f}")
    print(f"  melanoma threshold t = {final_threshold}")

    result = {
        "model": args.model,
        "temperature": final_temperature,
        "mel_threshold": final_threshold,
        "selection_rule": {
            "temperature": "minimise NLL on OOF predictions",
            "mel_threshold": (
                f"lowest t in [{THRESHOLDS[0]}, {THRESHOLDS[-1]}] with macro-F1 "
                f">= argmax macro-F1 - {MAX_F1_DROP}"
            ),
        },
        "crossfit_per_fold": per_fold,
        "crossfit_calibration": {"before": before, "after": after, "n_bins": N_BINS},
        "crossfit_decisions": {
            "argmax": argmax_metrics,
            "mel_threshold": threshold_metrics,
        },
    }
    out = config.ROOT / "experiments" / "cv" / args.model / "calibration.json"
    with out.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
