"""Tests for HAM10000 training augmentation and class weighting."""

import pickle

import pandas as pd
import pytest
import torch
from PIL import Image

from src.data.training_utils import (
    CLASSES,
    calculate_class_weights,
    get_evaluation_transform,
    get_training_transform,
    load_fold_data,
)

EXPECTED_SHAPES = {
    "xception": (3, 299, 299),
    "vit": (3, 224, 224),
}


@pytest.mark.parametrize("model_name", ["xception", "vit"])
def test_training_transform_output(model_name):
    """Training augmentation must produce valid model input."""
    image = Image.new("RGB", (600, 450), (140, 90, 60))
    tensor = get_training_transform(model_name)(image)

    assert tuple(tensor.shape) == EXPECTED_SHAPES[model_name]
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()


@pytest.mark.parametrize("model_name", ["xception", "vit"])
def test_validation_transform_is_deterministic(model_name):
    """Repeated validation preprocessing must produce equal tensors."""
    image = Image.new("RGB", (600, 450), (140, 90, 60))
    transform = get_evaluation_transform(model_name)

    assert torch.equal(transform(image), transform(image))


@pytest.mark.parametrize("model_name", ["xception", "vit"])
def test_training_transform_is_picklable(model_name):
    """Training transforms must support macOS spawned workers."""
    transform = get_training_transform(model_name)

    serialized = pickle.dumps(transform)
    restored = pickle.loads(serialized)

    image = Image.new("RGB", (600, 450), color=(140, 90, 60))
    output = restored(image)

    assert output.shape == EXPECTED_SHAPES[model_name]
    assert torch.isfinite(output).all()


def test_class_weights_follow_training_frequencies():
    """Minority classes must receive larger loss weights."""
    labels = (
        ["nv"] * 70
        + ["mel"] * 10
        + ["bkl"] * 8
        + ["bcc"] * 5
        + ["akiec"] * 3
        + ["vasc"] * 2
        + ["df"] * 2
    )

    tensor, weights = calculate_class_weights(labels)

    assert tensor.shape == (len(CLASSES),)
    assert torch.isfinite(tensor).all()
    assert weights["df"] > weights["nv"]
    assert weights["vasc"] > weights["mel"]

    # Each class contributes equal total weight under this formula.
    counts = pd.Series(labels).value_counts()

    contributions = [weights[label] * counts[label] for label in CLASSES]

    assert max(contributions) - min(contributions) < 1e-9


def test_missing_class_raises_error():
    """Class-weight computation must reject incomplete training labels."""
    with pytest.raises(ValueError, match="missing classes"):
        calculate_class_weights(["nv", "mel"])


def test_unexpected_class_raises_error():
    """Unknown diagnoses must not enter the model label mapping."""
    with pytest.raises(ValueError, match="Unexpected"):
        calculate_class_weights(list(CLASSES) + ["other"])


def test_fold_data_rejects_lesion_leakage(tmp_path):
    """Detect a lesion appearing in both training and validation."""
    train = pd.DataFrame(
        {
            "image_id": [f"train_{i}" for i in range(7)],
            "lesion_id": [f"lesion_{i}" for i in range(7)],
            "dx": list(CLASSES),
            "cv_fold": [1] * 7,
        }
    )

    val = pd.DataFrame(
        {
            "image_id": [f"val_{i}" for i in range(7)],
            "lesion_id": ["lesion_0"] + [f"val_lesion_{i}" for i in range(1, 7)],
            "dx": list(CLASSES),
            "cv_fold": [0] * 7,
        }
    )

    train.to_csv(tmp_path / "fold_0_train.csv", index=False)
    val.to_csv(tmp_path / "fold_0_val.csv", index=False)

    with pytest.raises(RuntimeError, match="lesion leakage"):
        load_fold_data(0, cv_dir=tmp_path)
