"""Evaluate final models on the HAM10000 test partition (Phase 2, Task 6).

Uses final models trained on the full development partition and calibration
parameters fitted exclusively on cross-validation OOF predictions.

Reports:
- Standard argmax classification metrics.
- NLL and ECE before and after frozen temperature scaling.
- Melanoma-sensitive threshold classification metrics.
- Image-level 95% percentile bootstrap confidence intervals.
- Per-image predictions and probabilities for subsequent agreement analysis.

No training, calibration fitting, threshold tuning, or checkpoint selection
takes place during test evaluation.

Run (only after committing this evaluation protocol):
    python -m src.evaluation.evaluate_test --model xception
    python -m src.evaluation.evaluate_test --model vit

A separate results directory is created for each model. Existing result
directories are never overwritten.
"""

import argparse
import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

from src import config
from src.data.datasets import make_test_loader
from src.data.training_utils import CLASSES
from src.data.transforms import MODEL_NAMES
from src.evaluation.calibrate import decision_metrics, ece, nll, predict
from src.evaluation.metrics import compute_metrics
from src.models.factory import create_model
from src.training.train import get_device

FROZEN_CONFIG = config.ROOT / "configs" / "frozen_phase2b.json"
EXPECTED_TEST_IMAGES = 2004

N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 42
EVAL_BATCH_SIZE = 32

PROB_COLUMNS = [f"prob_{name}" for name in CLASSES]
CAL_PROB_COLUMNS = [f"cal_prob_{name}" for name in CLASSES]


def parse_args() -> argparse.Namespace:
    """Parse held-out evaluation arguments."""
    parser = argparse.ArgumentParser(
        description="One-time held-out HAM10000 test evaluation."
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=sorted(MODEL_NAMES),
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
    )
    return parser.parse_args()


def load_frozen_settings(model_name: str) -> tuple[dict, dict, float, float | None]:
    """Read frozen model settings and verify OOF calibration parameters."""
    frozen = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))

    if frozen["data"]["test_images"] != EXPECTED_TEST_IMAGES:
        raise RuntimeError(
            "Frozen test image count does not match the evaluation protocol."
        )

    if frozen["data"]["classes"] != list(CLASSES):
        raise RuntimeError("Frozen class order does not match CLASSES.")

    settings = frozen["models"][model_name]

    calibration_path = (
        config.ROOT / "experiments" / "cv" / model_name / "calibration.json"
    )
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))

    temperature = float(calibration["temperature"])
    mel_threshold = calibration["mel_threshold"]

    if not np.isfinite(temperature) or temperature <= 0:
        raise RuntimeError("Invalid calibrated temperature.")

    if abs(temperature - float(settings["temperature"])) >= 0.001:
        raise RuntimeError(
            "Full-precision calibration temperature disagrees "
            "with the frozen configuration."
        )

    frozen_threshold = settings["mel_threshold"]

    if mel_threshold != frozen_threshold:
        raise RuntimeError(
            "Melanoma threshold disagrees with the frozen configuration."
        )

    if mel_threshold is not None:
        mel_threshold = float(mel_threshold)
        if not 0.0 <= mel_threshold <= 1.0:
            raise RuntimeError("Invalid melanoma threshold.")

    return frozen, settings, temperature, mel_threshold


def load_final_model(
    model_name: str,
    frozen: dict,
    settings: dict,
    device: torch.device,
) -> torch.nn.Module:
    """Load and verify a trusted final-training checkpoint."""
    checkpoint_path = (
        config.ROOT / "experiments" / "final" / model_name / "final_model.pt"
    )

    # Load only checkpoints produced by this trusted local project.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if checkpoint.get("smoke") is not False:
        raise RuntimeError("Checkpoint is not a completed final-training run.")

    if checkpoint.get("model_name") != model_name:
        raise RuntimeError("Checkpoint model name does not match the request.")

    if checkpoint.get("timm_model_name") != settings["timm_name"]:
        raise RuntimeError("Checkpoint architecture does not match frozen settings.")

    if checkpoint.get("classes") != list(CLASSES):
        raise RuntimeError("Checkpoint class order does not match CLASSES.")

    if checkpoint.get("epochs") != settings["final_epochs"]:
        raise RuntimeError("Checkpoint epoch count does not match frozen settings.")

    saved_frozen = checkpoint.get("frozen_config")
    if not isinstance(saved_frozen, dict):
        raise RuntimeError("Checkpoint is missing its frozen configuration.")

    if saved_frozen["models"][model_name] != settings:
        raise RuntimeError(
            "Checkpoint model settings disagree with the frozen configuration."
        )

    if saved_frozen["common_training"] != frozen["common_training"]:
        raise RuntimeError(
            "Checkpoint common training settings disagree with frozen settings."
        )

    model = create_model(
        model_name,
        num_classes=len(CLASSES),
        pretrained=False,
        drop_rate=frozen["common_training"]["drop_rate"],
    )

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    return model


@torch.inference_mode()
def collect_logits(
    model: torch.nn.Module,
    loader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Collect logits, integer ground-truth labels, and image IDs."""
    model.eval()

    all_logits = []
    all_labels = []
    all_ids = []

    for images, labels, image_ids in loader:
        logits = model(images.to(device))

        if not torch.isfinite(logits).all().item():
            raise RuntimeError("Non-finite logits encountered during inference.")

        all_logits.append(logits.float().cpu())
        all_labels.append(labels.cpu())
        all_ids.extend(image_ids)

    if not all_logits:
        raise RuntimeError("Test DataLoader returned no images.")

    logits = torch.cat(all_logits).numpy().astype(np.float64)
    labels = torch.cat(all_labels).numpy().astype(int)

    if logits.shape != (len(labels), len(CLASSES)):
        raise RuntimeError("Unexpected prediction tensor shape.")

    return logits, labels, all_ids


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def bootstrap_ci(
    y: np.ndarray,
    pred_argmax: np.ndarray,
    pred_threshold: np.ndarray,
    *,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Calculate image-level 95% percentile bootstrap confidence intervals.

    The same resampled image indices are used for both decision rules, allowing
    paired comparisons. These intervals are image-level, not lesion-cluster
    confidence intervals.
    """
    rng = np.random.default_rng(seed)

    metrics = ("macro_f1", "balanced_accuracy", "melanoma_recall")
    rules = {
        "argmax": pred_argmax,
        "threshold": pred_threshold,
    }

    samples = {f"{rule}_{metric}": [] for rule in rules for metric in metrics}

    n_images = len(y)

    for _ in range(N_BOOTSTRAP):
        indices = rng.integers(0, n_images, size=n_images)
        sampled_y = y[indices]

        # Melanoma recall is undefined when a sample has no melanoma cases.
        if not np.any(sampled_y == list(CLASSES).index("mel")):
            continue

        for rule, predictions in rules.items():
            scores = decision_metrics(
                sampled_y,
                predictions[indices],
            )

            for metric in metrics:
                samples[f"{rule}_{metric}"].append(scores[metric])

    if any(not values for values in samples.values()):
        raise RuntimeError("Bootstrap produced no valid resamples.")

    return {
        name: [
            float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5)),
        ]
        for name, values in samples.items()
    }


def make_predictions_table(
    image_ids: list[str],
    labels: np.ndarray,
    probabilities: np.ndarray,
    calibrated_probabilities: np.ndarray,
    argmax_predictions: np.ndarray,
    threshold_predictions: np.ndarray,
) -> pd.DataFrame:
    """Build per-image predictions for subsequent paired model analysis."""
    table = pd.DataFrame(
        {
            "image_id": image_ids,
            "true": [CLASSES[index] for index in labels],
            "pred_argmax": [CLASSES[index] for index in argmax_predictions],
            "pred_mel_threshold": [CLASSES[index] for index in threshold_predictions],
        }
    )

    for index, column in enumerate(PROB_COLUMNS):
        table[column] = probabilities[:, index]

    for index, column in enumerate(CAL_PROB_COLUMNS):
        table[column] = calibrated_probabilities[:, index]

    return table


def main() -> None:
    args = parse_args()

    output_dir = config.ROOT / "experiments" / "test" / args.model

    # Do not overwrite or silently reuse a previous test evaluation.
    if output_dir.exists():
        raise FileExistsError(
            f"Test evaluation directory already exists: {output_dir}. "
            "Inspect the existing results; do not rerun automatically."
        )

    frozen, settings, temperature, mel_threshold = load_frozen_settings(args.model)

    device = get_device()
    model = load_final_model(
        args.model,
        frozen,
        settings,
        device,
    )

    loader = make_test_loader(
        args.model,
        batch_size=EVAL_BATCH_SIZE,
        num_workers=args.num_workers,
    )

    logits, y, image_ids = collect_logits(model, loader, device)

    if len(y) != EXPECTED_TEST_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_TEST_IMAGES} test images; found {len(y)}."
        )

    if len(set(image_ids)) != EXPECTED_TEST_IMAGES:
        raise RuntimeError("Duplicate or missing test image IDs.")

    if not np.isfinite(logits).all():
        raise RuntimeError("Test logits contain non-finite values.")

    probabilities = softmax(logits)
    calibrated = softmax(logits / temperature)

    for name, probs in (("raw", probabilities), ("calibrated", calibrated)):
        if not np.isfinite(probs).all():
            raise RuntimeError(f"{name} probabilities contain non-finite values.")
        if np.any(probs < 0) or np.any(probs > 1):
            raise RuntimeError(f"{name} probabilities are outside [0, 1].")
        if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6):
            raise RuntimeError(f"{name} probabilities do not sum to one.")

    pred_argmax = predict(probabilities)
    pred_threshold = predict(calibrated, mel_threshold)

    argmax_metrics = compute_metrics(
        y,
        probabilities,
        CLASSES,
    )

    threshold_metrics = {
        **decision_metrics(y, pred_threshold),
        "confusion_matrix": confusion_matrix(
            y,
            pred_threshold,
            labels=np.arange(len(CLASSES)),
        ).tolist(),
    }

    calibration_results = {
        "before": {
            "nll": nll(y, probabilities),
            "ece": ece(y, probabilities),
        },
        "after": {
            "nll": nll(y, calibrated),
            "ece": ece(y, calibrated),
        },
    }

    confidence_intervals = bootstrap_ci(
        y,
        pred_argmax,
        pred_threshold,
    )

    results = {
        "model": args.model,
        "test_partition_history": (
            "Previously examined in exploratory Phase 2 Xception/ViT experiments."
        ),
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "frozen_config": FROZEN_CONFIG.name,
        "n_test_images": len(y),
        "checkpoint_epochs": settings["final_epochs"],
        "temperature": temperature,
        "mel_threshold": mel_threshold,
        "bootstrap": {
            "method": "image-level percentile bootstrap",
            "n_resamples": N_BOOTSTRAP,
            "seed": BOOTSTRAP_SEED,
            "confidence_level": 0.95,
        },
        "argmax": argmax_metrics,
        "calibration": calibration_results,
        "mel_threshold_decision": threshold_metrics,
        "bootstrap_95ci": confidence_intervals,
    }

    predictions_table = make_predictions_table(
        image_ids,
        y,
        probabilities,
        calibrated,
        pred_argmax,
        pred_threshold,
    )

    # Save results only after all calculations have completed.
    output_dir.mkdir(parents=True, exist_ok=False)

    predictions_table.to_csv(
        output_dir / "test_predictions.csv",
        index=False,
    )

    (output_dir / "test_metrics.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print(
        f"\n========== {args.model.upper()} HELD-OUT TEST ({len(y)} images) =========="
    )

    print(f"\nAccuracy:          {argmax_metrics['accuracy']:.3f}")
    print(f"Balanced accuracy: {argmax_metrics['balanced_accuracy']:.3f}")
    print(f"Macro-F1:          {argmax_metrics['macro_f1']:.3f}")
    print(f"Macro AUC:         {argmax_metrics['macro_auc']:.3f}")

    print("\nDecision          macro_F1 [95% CI]        bal_acc  mel_recall [95% CI]")

    for rule, scores in (
        ("argmax", argmax_metrics),
        ("mel threshold", threshold_metrics),
    ):
        prefix = "argmax" if rule == "argmax" else "threshold"

        f1_ci = confidence_intervals[f"{prefix}_macro_f1"]
        mel_ci = confidence_intervals[f"{prefix}_melanoma_recall"]

        print(
            f"  {rule:14s} "
            f"{scores['macro_f1']:.3f} "
            f"[{f1_ci[0]:.3f}-{f1_ci[1]:.3f}]"
            f"   {scores['balanced_accuracy']:.3f}"
            f"    {scores['melanoma_recall']:.3f} "
            f"[{mel_ci[0]:.3f}-{mel_ci[1]:.3f}]"
        )

    print(
        "\nMelanoma precision: "
        f"argmax {argmax_metrics['per_class']['mel']['precision']:.3f}"
        f" -> threshold {threshold_metrics['melanoma_precision']:.3f}"
    )

    print(
        f"\nCalibration (T = {temperature:.6f}): "
        f"NLL {calibration_results['before']['nll']:.3f} "
        f"-> {calibration_results['after']['nll']:.3f} | "
        f"ECE {calibration_results['before']['ece']:.3f} "
        f"-> {calibration_results['after']['ece']:.3f}"
    )

    print("\nPer-class recall (argmax):")
    for name in CLASSES:
        scores = argmax_metrics["per_class"][name]
        print(f"  {name:6s} {scores['recall']:.3f} (n={scores['support']})")

    print(f"\nSaved to: {output_dir}")
    print("Held-out test evaluation completed. Do not tune using these results.")


if __name__ == "__main__":
    main()
