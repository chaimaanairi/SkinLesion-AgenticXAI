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
    get_transform,
    get_vit_transform,
    get_xception_transform,
)


@pytest.fixture
def sample_image() -> Image.Image:
    """Create a synthetic RGB image."""
    return Image.new(
        "RGB",
        (600, 450),
        color=(140, 90, 60),
    )


@pytest.mark.parametrize("model_name", ["xception", "vit"])
def test_output_shape(model_name, sample_image):
    """Check the output dimensions of both models."""
    output = get_transform(model_name)(sample_image)

    assert tuple(output.shape) == EXPECTED_SHAPES[model_name]


@pytest.mark.parametrize("model_name", ["xception", "vit"])
def test_output_dtype(model_name, sample_image):
    """Check that output tensors have float32 dtype."""
    output = get_transform(model_name)(sample_image)

    assert output.dtype == torch.float32


@pytest.mark.parametrize("model_name", ["xception", "vit"])
def test_output_is_finite(model_name, sample_image):
    """Check that preprocessing creates no NaN or Inf values."""
    output = get_transform(model_name)(sample_image)

    assert torch.isfinite(output).all()


@pytest.mark.parametrize("model_name", ["xception", "vit"])
def test_deterministic(model_name, sample_image):
    """Check that evaluation preprocessing is repeatable."""
    transform = get_transform(model_name)

    first = transform(sample_image)
    second = transform(sample_image)

    assert torch.equal(first, second)


@pytest.mark.parametrize("model_name", ["xception", "vit"])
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
