"""Freeze Phase 2b settings for all seven HAM10000 architectures.

Decision D-P2-06.

Preserve the original Phase 2 configuration:
    configs/frozen_phase2.json

Create a new configuration:
    configs/frozen_phase2b.json

Sources:
    - Existing Xception and ViT entries: original frozen configuration
    - New model calibration: experiments/cv/<model>/calibration.json
    - Final epochs: median best epoch across five CV folds
    - Learning rates: FAMILY_LEARNING_RATES
    - Model identifiers: MODEL_NAMES
    - Batch sizes: settings used in scripts/run_cv.sh

This script does not train models or modify existing CV results.

Run:
    python -m scripts.freeze_phase2b
"""

import json
import math
import statistics
from pathlib import Path

from src import config
from src.data.transforms import EXPECTED_SHAPES, MODEL_NAMES
from src.models.factory import FAMILY_LEARNING_RATES, model_family

ORIGINAL_CONFIG = config.ROOT / "configs" / "frozen_phase2.json"
OUTPUT_CONFIG = config.ROOT / "configs" / "frozen_phase2b.json"

N_FOLDS = 5

# Batch sizes previously used during five-fold CV.
NEW_MODELS = {
    "inceptionv3": 32,
    "densenet201": 32,
    "vit_hybrid": 8,
    "dinov2": 8,
    "swinv2": 16,
}


def read_json(path: Path) -> dict:
    """Read a JSON object from an existing file."""
    if not path.is_file():
        raise FileNotFoundError(f"Required file does not exist: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise TypeError(f"Expected a JSON object in {path}")

    return data


def best_epoch(summary: dict, path: Path) -> int:
    """Extract the best epoch from a CV fold summary."""
    if "best_epoch" not in summary:
        raise KeyError(f"Missing best_epoch in {path}")

    epoch = summary["best_epoch"]

    if isinstance(epoch, bool) or not isinstance(epoch, int):
        raise TypeError(f"Invalid best_epoch in {path}: {epoch!r}")

    if epoch < 1:
        raise ValueError(f"best_epoch must be positive in {path}")

    return epoch


def median_best_epoch(model: str) -> int:
    """Determine final epochs from five CV best-epoch values."""
    epochs = []

    for fold in range(N_FOLDS):
        path = (
            config.ROOT / "experiments" / "cv" / model / f"fold{fold}" / "summary.json"
        )

        summary = read_json(path)
        epochs.append(best_epoch(summary, path))

    median_epoch = int(statistics.median(epochs))

    print(f"  {model:14s} best epochs={epochs} -> final_epochs={median_epoch}")

    return median_epoch


def cv_macro_f1_summary(model: str) -> str:
    """Calculate mean ± sample standard deviation across five CV folds."""
    scores = []

    for fold in range(N_FOLDS):
        path = (
            config.ROOT / "experiments" / "cv" / model / f"fold{fold}" / "summary.json"
        )

        summary = read_json(path)
        score = float(summary["best_val_macro_f1"])

        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Invalid macro-F1 in {path}: {score}")

        scores.append(score)

    mean = statistics.mean(scores)
    std = statistics.stdev(scores)

    return f"{mean:.3f} ± {std:.3f}"


def calibration_parameters(model: str) -> tuple[float, float]:
    """Load temperature and melanoma threshold from CV calibration."""
    path = config.ROOT / "experiments" / "cv" / model / "calibration.json"

    calibration = read_json(path)

    parameters = []

    for key in ("temperature", "mel_threshold"):
        if key not in calibration:
            raise KeyError(f"Missing {key!r} in {path}")

        value = calibration[key]

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"Invalid {key} in {path}: {value!r}")

        value = float(value)

        if not math.isfinite(value):
            raise ValueError(f"Non-finite {key} in {path}")

        parameters.append(value)

    temperature, threshold = parameters

    if temperature <= 0:
        raise ValueError(f"Temperature must be positive: {path}")

    if not 0 <= threshold <= 1:
        raise ValueError(f"Melanoma threshold outside [0, 1]: {path}")

    return temperature, threshold


def make_entry(model: str, batch_size: int) -> dict:
    """Build a model configuration from the recorded CV results."""
    if model not in MODEL_NAMES:
        raise KeyError(f"Unknown registered model: {model}")

    if batch_size <= 0:
        raise ValueError(f"Invalid batch size for {model}: {batch_size}")

    family = model_family(model)
    learning_rates = FAMILY_LEARNING_RATES[family]

    temperature, mel_threshold = calibration_parameters(model)

    shape = EXPECTED_SHAPES[model]
    if len(shape) != 3 or shape[1] != shape[2]:
        raise ValueError(f"Unexpected input shape for {model}: {shape}")

    return {
        "timm_name": MODEL_NAMES[model],
        "input_size": shape[1],
        "batch_size": batch_size,
        "backbone_lr": learning_rates["backbone_lr"],
        "head_lr": learning_rates["head_lr"],
        "final_epochs": median_best_epoch(model),
        "temperature": temperature,
        "mel_threshold": mel_threshold,
        "cv_macro_f1": cv_macro_f1_summary(model),
    }


def main() -> None:
    """Generate a separate, immutable Phase 2b configuration."""
    if OUTPUT_CONFIG.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_CONFIG}\n"
            "Refusing to overwrite the existing frozen configuration."
        )

    frozen = read_json(ORIGINAL_CONFIG)

    if "models" not in frozen or not isinstance(frozen["models"], dict):
        raise KeyError("Original configuration lacks a models dictionary")

    models = frozen["models"]

    for model in ("xception", "vit"):
        if model not in models:
            raise KeyError(f"Original configuration is missing {model}")

    print("\n========== PHASE 2b CONFIGURATION FREEZE ==========")
    print(f"Original configuration: {ORIGINAL_CONFIG.name}")
    print(f"New configuration:      {OUTPUT_CONFIG.name}")

    print("\nChecking existing Xception and ViT settings...")

    for model in ("xception", "vit"):
        existing = models[model]
        recomputed = make_entry(model, existing["batch_size"])

        for key, new_value in recomputed.items():
            if key not in existing:
                raise KeyError(f"Missing {model}.{key} in original config")

            frozen_value = existing[key]

            if key == "cv_macro_f1":
                # Compare the rounded means while preserving the
                # historical CV summary string unchanged.
                frozen_mean = float(str(frozen_value).split("±")[0].strip())
                computed_mean = float(str(new_value).split("±")[0].strip())

                matches = math.isclose(
                    frozen_mean,
                    computed_mean,
                    rel_tol=0.0,
                    abs_tol=0.001,
                )

            elif key in ("temperature", "mel_threshold"):
                # Original calibration values were rounded to 3 decimals.
                matches = math.isclose(
                    float(frozen_value),
                    float(new_value),
                    rel_tol=0.0,
                    abs_tol=0.0005,
                )

            else:
                matches = frozen_value == new_value

            if not matches:
                raise RuntimeError(
                    f"Original frozen setting differs for {model}.{key}:\n"
                    f"  frozen:     {frozen_value!r}\n"
                    f"  recomputed: {new_value!r}\n"
                    "Original configuration will not be modified."
                )

        print(f"  {model:14s} VERIFIED")

    expected_keys = set(models["xception"])

    for model, batch_size in NEW_MODELS.items():
        if model in models:
            raise RuntimeError(
                f"{model} is already present in the original configuration."
            )

        entry = make_entry(model, batch_size)

        missing_keys = expected_keys - set(entry)
        if missing_keys:
            raise KeyError(
                f"{model} is missing configuration keys: {sorted(missing_keys)}"
            )

        models[model] = entry
        print(f"  {model:14s} READY")

    expected_models = {"xception", "vit", *NEW_MODELS}

    if set(models) != expected_models:
        raise RuntimeError(
            "Unexpected model registry mismatch:\n"
            f"  expected: {sorted(expected_models)}\n"
            f"  actual:   {sorted(models)}"
        )

    # Exclusive creation prevents accidental overwriting.
    # The original Phase 2 configuration is never written.
    with OUTPUT_CONFIG.open("x", encoding="utf-8") as file:
        json.dump(frozen, file, indent=2)
        file.write("\n")

    print("\n========== CONFIGURATION FREEZE COMPLETE ==========")
    print(f"Saved: {OUTPUT_CONFIG.relative_to(config.ROOT)}")
    print(f"Models: {len(models)}")
    print("Original Phase 2 configuration: UNCHANGED")

    print("\nFinal training epochs:")
    for model, settings in models.items():
        print(f"  {model:14s} {settings['final_epochs']} epochs")


if __name__ == "__main__":
    main()
