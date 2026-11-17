"""Tests for HAM10000 model-specific image preprocessing.

Run:
    python -m pytest tests/test_transforms.py -v

These tests use synthetic images and do not require HAM10000.
"""

import pytest
import torch
from PIL import Image

from src.data.transforms import (
    EXPECTED_SHAPES,
    MODEL_FAMILIES,
    MODEL_KWARGS,
    MODEL_NAMES,
    get_data_config,
    get_transform,
    get_vit_transform,
    get_xception_transform,
)

MODEL_KEYS = tuple(EXPECTED_SHAPES)


@pytest.fixture
def sample_image() -> Image.Image:
    """Create a synthetic RGB image."""
    return Image.new(
        "RGB",
        (600, 450),
        color=(140, 90, 60),
    )


@pytest.mark.parametrize("model_name", MODEL_KEYS)
def test_output_shape(model_name, sample_image):
    """Check the output dimensions of every registered model."""
    output = get_transform(model_name)(sample_image)

    assert tuple(output.shape) == EXPECTED_SHAPES[model_name]


@pytest.mark.parametrize("model_name", MODEL_KEYS)
def test_output_dtype(model_name, sample_image):
    """Check that output tensors have float32 dtype."""
    output = get_transform(model_name)(sample_image)

    assert output.dtype == torch.float32


@pytest.mark.parametrize("model_name", MODEL_KEYS)
def test_output_is_finite(model_name, sample_image):
    """Check that preprocessing creates no NaN or Inf values."""
    output = get_transform(model_name)(sample_image)

    assert torch.isfinite(output).all()


@pytest.mark.parametrize("model_name", MODEL_KEYS)
def test_deterministic(model_name, sample_image):
    """Check that evaluation preprocessing is repeatable."""
    transform = get_transform(model_name)

    first = transform(sample_image)
    second = transform(sample_image)

    assert torch.equal(first, second)


@pytest.mark.parametrize("model_name", MODEL_KEYS)
def test_grayscale_image(model_name):
    """Check that grayscale inputs are converted to RGB."""
    image = Image.new("L", (600, 450), color=128)

    output = get_transform(model_name)(image)

    assert tuple(output.shape) == EXPECTED_SHAPES[model_name]
    assert torch.isfinite(output).all()


def test_xception_helper(sample_image):
    """Check the dedicated Xception transform function."""
    output = get_xception_transform()(sample_image)

    assert tuple(output.shape) == (3, 299, 299)


def test_vit_helper(sample_image):
    """Check the dedicated ViT transform function."""
    output = get_vit_transform()(sample_image)

    assert tuple(output.shape) == (3, 224, 224)


def test_invalid_model_name():
    """Check that unsupported models raise a useful error."""
    with pytest.raises(ValueError, match="Unknown model"):
        get_transform("resnet50")


def test_registries_cover_the_same_models():
    """Every model has a checkpoint, a family and an expected shape."""
    assert set(MODEL_NAMES) == set(MODEL_FAMILIES) == set(EXPECTED_SHAPES)
    assert set(MODEL_KWARGS) <= set(MODEL_NAMES)


def test_three_cnns_and_four_transformers():
    families = list(MODEL_FAMILIES.values())
    assert families.count("cnn") == 3
    assert families.count("transformer") == 4


def test_dinov2_runs_at_224():
    """DINOv2 is deliberately run at 224 instead of its native 518."""
    assert get_data_config("dinov2")["input_size"] == (3, 224, 224)


def test_invalid_model_name_in_data_config():
    with pytest.raises(ValueError, match="Unknown model"):
        get_data_config("resnet50")
