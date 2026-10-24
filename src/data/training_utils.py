"""Training-only augmentation and fold-specific class weights for HAM10000.

Phase 1 - Task 7.

Run:
    python -m src.data.training_utils

Validation and test preprocessing remain deterministic.
Class weights use training-fold labels exclusively.
"""

import json
from pathlib import Path

import pandas as pd
import torch
from PIL import ImageOps
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from src import config
from src.data.transforms import get_transform

CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
N_FOLDS = 5

CV_DIR = config.ROOT / "data" / "splits" / "cv"


def get_training_transform(model_name: str):
    """Apply moderate random augmentation before model preprocessing."""
    name = model_name.strip().lower()

    # Validate the model identifier when constructing the pipeline.
    evaluation_transform = get_transform(name)

    return T.Compose(
        [
            T.Lambda(lambda image: ImageOps.exif_transpose(image).convert("RGB")),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.RandomRotation(
                degrees=10,
                interpolation=InterpolationMode.BICUBIC,
                fill=(128, 128, 128),
            ),
            T.ColorJitter(
                brightness=0.10,
                contrast=0.10,
                saturation=0.10,
                hue=0.0,
            ),
            evaluation_transform,
        ]
    )


def get_evaluation_transform(model_name: str):
    """Use the existing deterministic evaluation transform."""
    return get_transform(model_name)


def load_fold_data(
    fold: int,
    cv_dir: Path = CV_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the training and validation manifests for one CV fold."""
    if not isinstance(fold, int) or fold not in range(N_FOLDS):
        raise ValueError(f"Fold must be an integer from 0 to {N_FOLDS - 1}")

    train_path = cv_dir / f"fold_{fold}_train.csv"
    val_path = cv_dir / f"fold_{fold}_val.csv"

    train = pd.read_csv(train_path)
    val = pd.read_csv(val_path)

    required = {"image_id", "lesion_id", "dx", "cv_fold"}

    for name, df in (("train", train), ("validation", val)):
        missing = required - set(df.columns)

        if missing:
            raise ValueError(f"Fold {fold} {name}: missing columns {sorted(missing)}")

        if df.empty or df[list(required)].isna().any().any():
            raise ValueError(f"Fold {fold} {name}: empty or incomplete data")

        if df["image_id"].duplicated().any():
            raise ValueError(f"Fold {fold} {name}: duplicate image IDs")

        if set(df["dx"]) != set(CLASSES):
            raise ValueError(f"Fold {fold} {name}: missing diagnostic classes")

        if not pd.api.types.is_integer_dtype(df["cv_fold"]):
            raise ValueError(f"Fold {fold} {name}: non-integer CV assignments")

    if (train["cv_fold"] == fold).any():
        raise RuntimeError(f"Fold {fold}: validation images in training")

    if set(val["cv_fold"]) != {fold}:
        raise RuntimeError(f"Fold {fold}: incorrect validation assignments")

    if set(train["image_id"]) & set(val["image_id"]):
        raise RuntimeError(f"Fold {fold}: image leakage")

    if set(train["lesion_id"]) & set(val["lesion_id"]):
        raise RuntimeError(f"Fold {fold}: lesion leakage")

    return train, val


def calculate_class_weights(
    training_labels,
) -> tuple[torch.Tensor, dict]:
    """Calculate inverse-frequency weights from training labels only.

    Formula:
        weight[c] = N_train / (num_classes * count[c])

    The tensor order follows CLASSES.
    """
    labels = pd.Series(training_labels)
    counts = labels.value_counts()

    if labels.empty or labels.isna().any():
        raise ValueError("Training labels are empty or contain missing values")

    unexpected = set(counts.index) - set(CLASSES)

    if unexpected:
        raise ValueError(f"Unexpected diagnostic labels: {sorted(unexpected)}")

    missing = set(CLASSES) - set(counts.index)

    if missing:
        raise ValueError(f"Training fold is missing classes: {sorted(missing)}")

    n_train = len(labels)
    n_classes = len(CLASSES)

    weights = {label: n_train / (n_classes * int(counts[label])) for label in CLASSES}

    weight_tensor = torch.tensor(
        [weights[label] for label in CLASSES],
        dtype=torch.float32,
    )

    return weight_tensor, weights


def main() -> None:
    """Audit class weights across all five training folds."""
    print("\n========== HAM10000 TRAINING CLASS WEIGHTS ==========")

    report = {
        "method": "inverse_frequency",
        "formula": "N_train / (7 * class_count)",
        "class_order": list(CLASSES),
        "source": "data/splits/cv/fold_{k}_train.csv",
        "folds": {},
    }

    for fold in range(N_FOLDS):
        train, val = load_fold_data(fold)

        weights_tensor, weights = calculate_class_weights(train["dx"])
        counts = train["dx"].value_counts()

        report["folds"][str(fold)] = {
            "training_images": len(train),
            "validation_images": len(val),
            "training_class_counts": {label: int(counts[label]) for label in CLASSES},
            "class_weights": {label: round(weights[label], 6) for label in CLASSES},
        }

        print(f"\nFold {fold}: training={len(train)}, validation={len(val)}")

        for label, weight in zip(
            CLASSES,
            weights_tensor.tolist(),
            strict=True,
        ):
            print(f"  {label:5s} count={int(counts[label]):4d} weight={weight:.4f}")

    output_dir = config.ROOT / "docs" / "data_audit"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "cv_class_weights.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print(f"\nSaved: {output_path}")
    print("Class weights derived exclusively from training-fold labels.")
    print("\nHAM10000 training utilities verification passed!")


if __name__ == "__main__":
    main()
