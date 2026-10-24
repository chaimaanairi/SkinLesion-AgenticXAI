"""Model-specific image preprocessing for HAM10000.

Phase 1 - Task 6.

Models:
    Original Xception:
        legacy_xception.tf_in1k

    Vision Transformer ViT-B/16:
        vit_base_patch16_224.augreg2_in21k_ft_in1k

Both models use timm.

This module provides deterministic preprocessing for validation,
testing, and baseline verification. Training-only augmentation
will be implemented in Phase 1 - Task 7.

Run:
    python -m src.data.transforms
"""

from functools import lru_cache

import timm
import torch
from PIL import Image, ImageOps
from timm.data import create_transform, resolve_model_data_config
from torchvision.transforms import Compose, Lambda

XCEPTION_MODEL_NAME = "legacy_xception.tf_in1k"
VIT_MODEL_NAME = "vit_base_patch16_224.augreg2_in21k_ft_in1k"

MODEL_NAMES = {
    "xception": XCEPTION_MODEL_NAME,
    "vit": VIT_MODEL_NAME,
}

EXPECTED_SHAPES = {
    "xception": (3, 299, 299),
    "vit": (3, 224, 224),
}


def ensure_rgb(image: Image.Image) -> Image.Image:
    """Correct EXIF orientation and convert the image to RGB."""
    return ImageOps.exif_transpose(image).convert("RGB")


@lru_cache(maxsize=2)
def get_data_config(model_name: str) -> dict:
    """Resolve the preprocessing settings for a timm model.

    Pretrained weights are not downloaded during this step.
    """
    model = timm.create_model(
        MODEL_NAMES[model_name],
        pretrained=False,
    )

    config = resolve_model_data_config(model)

    del model

    return config


def get_transform(model_name: str):
    """Return deterministic preprocessing for Xception or ViT.

    Args:
        model_name: Either 'xception' or 'vit'.

    Returns:
        Transform producing a normalized float32 CHW tensor.
    """
    name = model_name.strip().lower()

    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {model_name!r}. Choose 'xception' or 'vit'.")

    data_config = get_data_config(name)

    preprocessing = create_transform(
        **data_config,
        is_training=False,
    )

    return Compose(
        [
            Lambda(ensure_rgb),
            preprocessing,
        ]
    )


def get_xception_transform():
    """Return evaluation preprocessing for original Xception."""
    return get_transform("xception")


def get_vit_transform():
    """Return evaluation preprocessing for ViT-B/16."""
    return get_transform("vit")


def main() -> None:
    """Verify both preprocessing pipelines with a synthetic image."""
    print("\n========== HAM10000 MODEL PREPROCESSING ==========")

    image = Image.new(
        "RGB",
        (600, 450),
        color=(140, 90, 60),
    )

    for name, expected_shape in EXPECTED_SHAPES.items():
        transform = get_transform(name)

        first = transform(image)
        second = transform(image)

        assert tuple(first.shape) == expected_shape
        assert first.dtype == torch.float32
        assert torch.isfinite(first).all()
        assert torch.equal(first, second)

        config = get_data_config(name)

        print(f"\nModel: {name}")
        print(f"Checkpoint: {MODEL_NAMES[name]}")
        print(f"Input shape: {tuple(first.shape)}")
        print(f"Data config: {config}")
        print("Deterministic: True")

    print("\nModel-specific preprocessing verification passed!")


if __name__ == "__main__":
    main()
