"""CNN-ViT agreement and exploratory ensemble analysis (Phase 2, Task 7).

Uses saved predictions only. No model inference or training occurs.

Development OOF:
- Prediction agreement, Cohen's kappa, and error overlap.
- Per-class agreement and melanoma detection overlap.
- Disagreement as a potential error-review signal.
- Equal-weight calibrated probability ensemble.
- Cross-fitted ensemble melanoma threshold evaluation.
- Final ensemble threshold fitted on all OOF predictions.

Held-out test:
- Descriptive agreement and error overlap.
- Exploratory ensemble evaluation using OOF-fitted parameters.
- Paired image-level bootstrap CIs for macro-F1 differences.

The held-out test set is never used to fit temperatures, thresholds,
ensemble weights, or agent decision rules.

Important methodological limitations:
- This analysis was developed after individual-model test results were seen.
  Therefore, the additional test ensemble analysis is post-hoc exploratory.
- OOF calibration/threshold cross-fitting is not fully nested CV because
  the underlying training folds overlap.
- Image-level bootstrap does not account for within-lesion correlation.

Run:
    python -m src.evaluation.model_agreement

Outputs:
    experiments/agreement/agreement_results.json
    experiments/agreement/oof_agreement.csv
    experiments/agreement/test_agreement.csv
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src import config
from src.data.training_utils import CLASSES
from src.evaluation.calibrate import (
    apply_temperature,
    choose_threshold,
    decision_metrics,
    ece,
    predict,
)

MODELS = ("xception", "vit")
MEL = list(CLASSES).index("mel")
PROB_COLUMNS = [f"prob_{name}" for name in CLASSES]

EXPECTED_OOF_IMAGES = 8011
EXPECTED_TEST_IMAGES = 2004
N_FOLDS = 5

N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 42

OUTPUT_DIR = config.ROOT / "experiments" / "agreement"
FROZEN_CONFIG = config.ROOT / "configs" / "frozen_phase2.json"


def load_frozen_parameters() -> dict:
    """Load and verify the frozen model calibration parameters."""
    frozen = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))

    if frozen["data"]["classes"] != list(CLASSES):
        raise RuntimeError("Frozen class order does not match CLASSES.")

    parameters = {}

    for model in MODELS:
        path = config.ROOT / "experiments" / "cv" / model / "calibration.json"
        calibration = json.loads(path.read_text(encoding="utf-8"))
        settings = frozen["models"][model]

        temperature = float(calibration["temperature"])
        threshold = calibration["mel_threshold"]

        if not np.isfinite(temperature) or temperature <= 0:
            raise RuntimeError(f"{model}: invalid temperature.")

        if abs(temperature - float(settings["temperature"])) >= 0.001:
            raise RuntimeError(
                f"{model}: calibrated temperature differs from frozen config."
            )

        if threshold != settings["mel_threshold"]:
            raise RuntimeError(
                f"{model}: melanoma threshold differs from frozen config."
            )

        parameters[model] = {
            "temperature": temperature,
            "mel_threshold": threshold,
        }

    return parameters


def load_pair(
    split: str,
    parameters: dict,
) -> tuple[list[str], np.ndarray, dict, np.ndarray | None]:
    """Load, validate, align, and calibrate saved predictions.

    Returns image IDs, integer labels, model probabilities, and fold IDs.
    Fold IDs are available for OOF predictions only.
    """
    if split not in ("oof", "test"):
        raise ValueError(f"Unknown split: {split}")

    expected = EXPECTED_OOF_IMAGES if split == "oof" else EXPECTED_TEST_IMAGES

    tables = {}

    for model in MODELS:
        if split == "oof":
            path = config.ROOT / "experiments" / "cv" / model / "oof_predictions.csv"
        else:
            path = config.ROOT / "experiments" / "test" / model / "test_predictions.csv"

        if not path.is_file():
            raise FileNotFoundError(f"Missing predictions: {path}")

        table = pd.read_csv(path)

        required = {"image_id", "true", *PROB_COLUMNS}

        if split == "oof":
            required.add("fold")

        missing = required - set(table.columns)
        if missing:
            raise ValueError(f"{split}/{model}: missing columns {sorted(missing)}")

        if len(table) != expected:
            raise ValueError(
                f"{split}/{model}: expected {expected} images, found {len(table)}."
            )

        if table["image_id"].isna().any():
            raise ValueError(f"{split}/{model}: missing image IDs.")

        if not table["image_id"].is_unique:
            raise ValueError(f"{split}/{model}: duplicate image IDs.")

        if table["true"].isna().any():
            raise ValueError(f"{split}/{model}: missing labels.")

        unknown = set(table["true"]) - set(CLASSES)
        if unknown:
            raise ValueError(f"{split}/{model}: unknown labels {sorted(unknown)}")

        if split == "oof":
            counts = table["fold"].value_counts().to_dict()
            expected_counts = {
                0: 1603,
                1: 1602,
                2: 1602,
                3: 1602,
                4: 1602,
            }
            if counts != expected_counts:
                raise ValueError(f"{model}: unexpected OOF fold counts: {counts}")

        tables[model] = table.sort_values("image_id").reset_index(drop=True)

    xception = tables["xception"]
    vit = tables["vit"]

    if not xception["image_id"].equals(vit["image_id"]):
        raise RuntimeError(f"{split}: Xception and ViT cover different image IDs.")

    if not xception["true"].equals(vit["true"]):
        raise RuntimeError(f"{split}: ground-truth labels differ between models.")

    if split == "oof" and not xception["fold"].equals(vit["fold"]):
        raise RuntimeError("OOF fold assignments differ between Xception and ViT.")

    label_mapping = {name: index for index, name in enumerate(CLASSES)}

    y = xception["true"].map(label_mapping).to_numpy(dtype=int)

    probabilities = {}

    for model, table in tables.items():
        raw = table[PROB_COLUMNS].to_numpy(dtype=np.float64)

        if not np.isfinite(raw).all():
            raise ValueError(f"{split}/{model}: non-finite probabilities.")

        if (raw < 0).any():
            raise ValueError(f"{split}/{model}: negative probabilities.")

        sums = raw.sum(axis=1, keepdims=True)

        if (sums <= 0).any():
            raise ValueError(f"{split}/{model}: zero probability sum.")

        if not np.allclose(sums, 1.0, atol=1e-3):
            raise ValueError(f"{split}/{model}: probability rows do not sum to one.")

        raw = raw / sums

        probabilities[model] = apply_temperature(
            raw,
            parameters[model]["temperature"],
        )

    folds = xception["fold"].to_numpy(dtype=int) if split == "oof" else None

    return xception["image_id"].tolist(), y, probabilities, folds


def ensemble_probabilities(probabilities: dict) -> np.ndarray:
    """Equal-weight average of calibrated model probabilities."""
    return (probabilities["xception"] + probabilities["vit"]) / 2.0


def agreement_metrics(
    y: np.ndarray,
    probabilities: dict,
) -> dict:
    """Describe model agreement, disagreements, and overlapping errors."""
    pred_x = predict(probabilities["xception"])
    pred_v = predict(probabilities["vit"])

    agree = pred_x == pred_v
    disagree = ~agree

    correct_x = pred_x == y
    correct_v = pred_v == y

    both_correct = correct_x & correct_v
    xception_only = correct_x & ~correct_v
    vit_only = ~correct_x & correct_v
    both_wrong = ~correct_x & ~correct_v

    melanoma = y == MEL

    x_detected = pred_x[melanoma] == MEL
    v_detected = pred_v[melanoma] == MEL

    error_counts = {
        "both_correct": int(both_correct.sum()),
        "xception_only_correct": int(xception_only.sum()),
        "vit_only_correct": int(vit_only.sum()),
        "both_wrong": int(both_wrong.sum()),
    }

    melanoma_counts = {
        "n_images": int(melanoma.sum()),
        "both_detected": int((x_detected & v_detected).sum()),
        "xception_only_detected": int((x_detected & ~v_detected).sum()),
        "vit_only_detected": int((~x_detected & v_detected).sum()),
        "both_missed": int((~x_detected & ~v_detected).sum()),
    }

    if sum(error_counts.values()) != len(y):
        raise RuntimeError("Error category counts are inconsistent.")

    if (
        sum(value for key, value in melanoma_counts.items() if key != "n_images")
        != melanoma_counts["n_images"]
    ):
        raise RuntimeError("Melanoma counts are inconsistent.")

    n_disagree = int(disagree.sum())

    def safe_rate(mask: np.ndarray, selected: np.ndarray) -> float | None:
        """Return a proportion, or None when denominator is zero."""
        if not selected.any():
            return None
        return float(mask[selected].mean())

    errors_x = ~correct_x
    errors_v = ~correct_v

    return {
        "n_images": int(len(y)),
        "agreement_rate": float(agree.mean()),
        "n_agree": int(agree.sum()),
        "n_disagree": n_disagree,
        "cohen_kappa": float(
            cohen_kappa_score(
                pred_x,
                pred_v,
                labels=np.arange(len(CLASSES)),
            )
        ),
        "accuracy_when_agree": safe_rate(correct_x, agree),
        "error_overlap": error_counts,
        "when_disagree": {
            "n_images": n_disagree,
            "xception_correct_rate": safe_rate(correct_x, disagree),
            "vit_correct_rate": safe_rate(correct_v, disagree),
            "one_correct_rate": safe_rate(
                correct_x | correct_v,
                disagree,
            ),
            "both_wrong_rate": safe_rate(both_wrong, disagree),
        },
        "errors_flagged_by_disagreement": {
            "xception": safe_rate(disagree, errors_x),
            "vit": safe_rate(disagree, errors_v),
        },
        "agreement_by_true_class": {
            name: {
                "n_images": int((y == index).sum()),
                "agreement_rate": safe_rate(agree, y == index),
            }
            for index, name in enumerate(CLASSES)
        },
        "melanoma": melanoma_counts,
        "melanoma_detection_rates": {
            "xception": (float(x_detected.mean()) if melanoma.any() else None),
            "vit": (float(v_detected.mean()) if melanoma.any() else None),
            "either_model": (
                float((x_detected | v_detected).mean()) if melanoma.any() else None
            ),
            "both_models": (
                float((x_detected & v_detected).mean()) if melanoma.any() else None
            ),
        },
    }


def crossfit_ensemble_threshold(
    y: np.ndarray,
    ensemble: np.ndarray,
    folds: np.ndarray,
) -> tuple[np.ndarray, list[dict]]:
    """Select threshold on four folds and evaluate on the fifth.

    Returns cross-fitted threshold predictions and per-fold parameters.
    """
    if folds is None:
        raise ValueError("Cross-fitting requires OOF fold assignments.")

    predictions = np.empty(len(y), dtype=int)
    parameters = []

    for fold in range(N_FOLDS):
        fitting = folds != fold
        held_out = folds == fold

        if not fitting.any() or not held_out.any():
            raise RuntimeError(f"Missing fit or held-out rows for fold {fold}.")

        threshold = choose_threshold(
            y[fitting],
            ensemble[fitting],
        )

        predictions[held_out] = predict(
            ensemble[held_out],
            threshold,
        )

        parameters.append(
            {
                "held_out_fold": fold,
                "n_fitting_images": int(fitting.sum()),
                "n_held_out_images": int(held_out.sum()),
                "mel_threshold": threshold,
            }
        )

    return predictions, parameters


def model_decisions(
    y: np.ndarray,
    probabilities: dict,
    ensemble_threshold: float | None,
    *,
    crossfit_threshold_predictions: np.ndarray | None = None,
) -> dict:
    """Calculate model and ensemble decision metrics."""
    ensemble = ensemble_probabilities(probabilities)

    outputs = {}

    for model in MODELS:
        outputs[model] = {
            **decision_metrics(y, predict(probabilities[model])),
            "ece": ece(y, probabilities[model]),
        }

    outputs["ensemble"] = {
        **decision_metrics(y, predict(ensemble)),
        "ece": ece(y, ensemble),
    }

    if crossfit_threshold_predictions is not None:
        outputs["ensemble_mel_threshold"] = decision_metrics(
            y,
            crossfit_threshold_predictions,
        )
    else:
        outputs["ensemble_mel_threshold"] = decision_metrics(
            y,
            predict(ensemble, ensemble_threshold),
        )

    return outputs


def paired_bootstrap(
    y: np.ndarray,
    probabilities: dict,
) -> dict:
    """Compute image-level paired bootstrap CIs for macro-F1 differences.

    Identical bootstrap indices are used for every model and the ensemble.
    The intervals do not account for within-lesion correlation.
    """
    ensemble = ensemble_probabilities(probabilities)

    predictions = {
        "xception": predict(probabilities["xception"]),
        "vit": predict(probabilities["vit"]),
        "ensemble": predict(ensemble),
    }

    pairs = (
        ("vit", "xception"),
        ("ensemble", "xception"),
        ("ensemble", "vit"),
    )

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n_images = len(y)

    samples = {f"{left}_minus_{right}": [] for left, right in pairs}

    point_scores = {
        model: decision_metrics(y, pred)["macro_f1"]
        for model, pred in predictions.items()
    }

    for _ in range(N_BOOTSTRAP):
        indices = rng.integers(
            0,
            n_images,
            size=n_images,
        )

        sampled_y = y[indices]

        scores = {
            model: decision_metrics(
                sampled_y,
                pred[indices],
            )["macro_f1"]
            for model, pred in predictions.items()
        }

        for left, right in pairs:
            key = f"{left}_minus_{right}"
            samples[key].append(scores[left] - scores[right])

    results = {}

    for left, right in pairs:
        key = f"{left}_minus_{right}"

        low, high = np.percentile(
            samples[key],
            [2.5, 97.5],
        )

        results[key] = {
            "difference": float(point_scores[left] - point_scores[right]),
            "ci95": [
                float(low),
                float(high),
            ],
            "ci_excludes_zero": bool(low > 0 or high < 0),
        }

    return results


def make_case_table(
    image_ids: list[str],
    y: np.ndarray,
    probabilities: dict,
    ensemble_threshold: float | None,
    *,
    folds: np.ndarray | None = None,
    crossfit_threshold_predictions: np.ndarray | None = None,
) -> pd.DataFrame:
    """Create per-image records for later XAI and failure analysis."""
    pred_x = predict(probabilities["xception"])
    pred_v = predict(probabilities["vit"])

    ensemble = ensemble_probabilities(probabilities)
    pred_ensemble = predict(ensemble)

    if crossfit_threshold_predictions is not None:
        pred_ensemble_threshold = crossfit_threshold_predictions
    else:
        pred_ensemble_threshold = predict(
            ensemble,
            ensemble_threshold,
        )

    correct_x = pred_x == y
    correct_v = pred_v == y

    table = pd.DataFrame(
        {
            "image_id": image_ids,
            "true": [CLASSES[index] for index in y],
            "pred_xception": [CLASSES[index] for index in pred_x],
            "pred_vit": [CLASSES[index] for index in pred_v],
            "conf_xception": probabilities["xception"].max(axis=1),
            "conf_vit": probabilities["vit"].max(axis=1),
        }
    )

    if folds is not None:
        table.insert(1, "fold", folds)

    table["agree"] = table["pred_xception"] == table["pred_vit"]

    table["error_category"] = np.select(
        [
            correct_x & correct_v,
            correct_x & ~correct_v,
            ~correct_x & correct_v,
        ],
        [
            "both_correct",
            "xception_only_correct",
            "vit_only_correct",
        ],
        default="both_wrong",
    )

    table["pred_ensemble"] = [CLASSES[index] for index in pred_ensemble]

    table["pred_ensemble_mel_threshold"] = [
        CLASSES[index] for index in pred_ensemble_threshold
    ]

    table["conf_ensemble"] = ensemble.max(axis=1)

    for index, name in enumerate(CLASSES):
        table[f"ens_prob_{name}"] = ensemble[:, index]

    return table


def print_summary(
    split: str,
    agreement: dict,
    decisions: dict,
) -> None:
    """Print agreement, error overlap, and decision performance."""
    print(f"\n========== {split.upper()} ({agreement['n_images']} images) ==========")

    print(
        f"Agreement rate: {agreement['agreement_rate']:.3f} | "
        f"Cohen's kappa: {agreement['cohen_kappa']:.3f}"
    )

    print(
        f"Agreements: {agreement['n_agree']} | Disagreements: {agreement['n_disagree']}"
    )

    if agreement["accuracy_when_agree"] is not None:
        print(f"Accuracy when models agree: {agreement['accuracy_when_agree']:.3f}")

    print("\nError overlap:")
    for name, count in agreement["error_overlap"].items():
        print(f"  {name}: {count}")

    print("\nWhen models disagree:")
    for name, value in agreement["when_disagree"].items():
        if value is not None:
            text = f"{value:.3f}" if isinstance(value, float) else f"{value}"
            print(f"  {name}: {text}")

    print("\nErrors flagged by disagreement:")
    for model, value in agreement["errors_flagged_by_disagreement"].items():
        if value is not None:
            print(f"  {model}: {value:.3f}")

    print("\nTrue melanoma detection overlap:")
    for name, count in agreement["melanoma"].items():
        print(f"  {name}: {count}")

    print("\nAgreement by true class:")
    for name, values in agreement["agreement_by_true_class"].items():
        rate = values["agreement_rate"]
        rate_text = f"{rate:.3f}" if rate is not None else "N/A"
        print(f"  {name:6s} {rate_text} (n={values['n_images']})")

    print(
        "\nDecision                       macro_F1  bal_acc  mel_recall  mel_prec  ECE"
    )

    for name in (
        "xception",
        "vit",
        "ensemble",
        "ensemble_mel_threshold",
    ):
        metrics = decisions[name]

        ece_text = f"{metrics['ece']:.3f}" if "ece" in metrics else "  -  "

        print(
            f"  {name:29s}"
            f"{metrics['macro_f1']:.3f}    "
            f"{metrics['balanced_accuracy']:.3f}     "
            f"{metrics['melanoma_recall']:.3f}       "
            f"{metrics['melanoma_precision']:.3f}    "
            f"{ece_text}"
        )


def main() -> None:
    """Run OOF and descriptive held-out test agreement analysis."""
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}. "
            "Inspect existing results before rerunning."
        )

    parameters = load_frozen_parameters()

    ids_oof, y_oof, probs_oof, folds = load_pair(
        "oof",
        parameters,
    )

    ensemble_oof = ensemble_probabilities(probs_oof)

    crossfit_predictions, crossfit_parameters = crossfit_ensemble_threshold(
        y_oof,
        ensemble_oof,
        folds,
    )

    # Final threshold is selected on development OOF data only.
    final_ensemble_threshold = choose_threshold(
        y_oof,
        ensemble_oof,
    )

    oof_agreement = agreement_metrics(
        y_oof,
        probs_oof,
    )

    oof_decisions = model_decisions(
        y_oof,
        probs_oof,
        final_ensemble_threshold,
        crossfit_threshold_predictions=crossfit_predictions,
    )

    oof_table = make_case_table(
        ids_oof,
        y_oof,
        probs_oof,
        final_ensemble_threshold,
        folds=folds,
        crossfit_threshold_predictions=crossfit_predictions,
    )

    ids_test, y_test, probs_test, _ = load_pair(
        "test",
        parameters,
    )

    test_agreement = agreement_metrics(
        y_test,
        probs_test,
    )

    test_decisions = model_decisions(
        y_test,
        probs_test,
        final_ensemble_threshold,
    )

    test_bootstrap = paired_bootstrap(
        y_test,
        probs_test,
    )

    test_table = make_case_table(
        ids_test,
        y_test,
        probs_test,
        final_ensemble_threshold,
    )

    results = {
        "analysis_status": {
            "oof": "Development OOF analysis for exploratory policy research",
            "test": (
                "Post-hoc descriptive comparison. Individual-model "
                "test results were examined before this analysis."
            ),
            "ensemble": "Exploratory, not independently preregistered",
            "bootstrap": (
                "Paired image-level percentile bootstrap; "
                "within-lesion correlation not accounted for."
            ),
        },
        "rules": {
            "agreement": "same argmax predicted class",
            "probabilities": (
                "full-precision OOF-fitted temperature scaling "
                "applied separately to Xception and ViT"
            ),
            "ensemble": ("equal-weight average of calibrated probabilities"),
            "ensemble_threshold": final_ensemble_threshold,
            "ensemble_threshold_selection": (
                "lowest qualifying threshold from OOF predictions "
                "using the rule in calibrate.py"
            ),
        },
        "calibration_parameters": parameters,
        "oof": {
            "agreement": oof_agreement,
            "decisions": oof_decisions,
            "ensemble_threshold_crossfit": crossfit_parameters,
        },
        "test": {
            "agreement": test_agreement,
            "decisions": test_decisions,
            "paired_bootstrap_macro_f1": test_bootstrap,
        },
    }

    # All calculations finish before any output is written.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    (OUTPUT_DIR / "agreement_results.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    oof_table.to_csv(
        OUTPUT_DIR / "oof_agreement.csv",
        index=False,
    )

    test_table.to_csv(
        OUTPUT_DIR / "test_agreement.csv",
        index=False,
    )

    print(
        f"\nEnsemble threshold selected on development OOF: {final_ensemble_threshold}"
    )

    print_summary(
        "oof",
        oof_agreement,
        oof_decisions,
    )

    print_summary(
        "test",
        test_agreement,
        test_decisions,
    )

    print("\nPaired image-level bootstrap — test macro-F1 differences [95% CI]:")

    for name, result in test_bootstrap.items():
        low, high = result["ci95"]

        status = (
            "CI excludes zero" if result["ci_excludes_zero"] else "CI includes zero"
        )

        print(
            f"  {name:25s} "
            f"{result['difference']:+.3f} "
            f"[{low:+.3f}, {high:+.3f}] "
            f"({status})"
        )

    print(f"\nSaved to: {OUTPUT_DIR}")
    print(
        "Reminder: exploratory ensemble results are not an "
        "independent confirmation of an agent policy."
    )


if __name__ == "__main__":
    main()
