"""Model-specific image preprocessing for HAM10000.

Phase 1 - Task 6 (extended in Phase 2 to six candidate models + ViT-B/16).

Models (all timm):
    CNN:
        xception      legacy_xception.tf_in1k                    299 x 299
        inceptionv3   inception_v3.tv_in1k                       299 x 299
        densenet201   densenet201.tv_in1k                        224 x 224
    Transformer:
        vit           vit_base_patch16_224.augreg2_in21k_ft_in1k 224 x 224
        vit_hybrid    vit_base_r50_s16_224.orig_in21k            224 x 224
        dinov2        vit_base_patch14_dinov2.lvd142m            224 x 224 (native 518)
        swinv2        swinv2_tiny_window8_256.ms_in1k            256 x 256

Each model uses its own pretrained normalisation, resize and crop settings.
DINOv2 is configured for 224 x 224 inputs instead of the pretrained
checkpoint's nominal 518 x 518 resolution to reduce computational cost.
Compatibility with pretrained positional embeddings must be verified
when the pretrained checkpoint is loaded.

This module provides deterministic preprocessing for validation and testing.
Training-only augmentation lives in src/data/training_utils.py.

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
    "inceptionv3": "inception_v3.tv_in1k",
    "densenet201": "densenet201.tv_in1k",
    "vit": VIT_MODEL_NAME,
    "vit_hybrid": "vit_base_r50_s16_224.orig_in21k",
    "dinov2": "vit_base_patch14_dinov2.lvd142m",
    "swinv2": "swinv2_tiny_window8_256.ms_in1k",
}

MODEL_FAMILIES = {
    "xception": "cnn",
    "inceptionv3": "cnn",
    "densenet201": "cnn",
    "vit": "transformer",
    "vit_hybrid": "transformer",
    "dinov2": "transformer",
    "swinv2": "transformer",
}

# Extra arguments for timm.create_model (architecture changes only).
MODEL_KWARGS = {
    "dinov2": {"img_size": 224},
}

EXPECTED_SHAPES = {
    "xception": (3, 299, 299),
    "inceptionv3": (3, 299, 299),
    "densenet201": (3, 224, 224),
    "vit": (3, 224, 224),
    "vit_hybrid": (3, 224, 224),
    "dinov2": (3, 224, 224),
    "swinv2": (3, 256, 256),
}


def ensure_rgb(image: Image.Image) -> Image.Image:
    """Correct EXIF orientation and convert the image to RGB."""
    return ImageOps.exif_transpose(image).convert("RGB")


@lru_cache(maxsize=16)
def get_data_config(model_name: str) -> dict:
    """Resolve model-specific pretrained preprocessing without loading weights."""
    name = model_name.strip().lower()

    if name not in MODEL_NAMES:
        raise ValueError(
            f"Unknown model: {model_name!r}. Choose from {sorted(MODEL_NAMES)}."
        )

    model = timm.create_model(
        MODEL_NAMES[name],
        pretrained=False,
        **MODEL_KWARGS.get(name, {}),
    )

    config = dict(resolve_model_data_config(model))
    del model

    # Match the requested DINOv2 input size.
    if "img_size" in MODEL_KWARGS.get(name, {}):
        size = MODEL_KWARGS[name]["img_size"]
        config["input_size"] = (3, size, size)

    if tuple(config["input_size"]) != EXPECTED_SHAPES[name]:
        raise RuntimeError(
            f"{name}: resolved input size {config['input_size']} "
            f"does not match expected {EXPECTED_SHAPES[name]}."
        )

    return config


def get_transform(model_name: str):
    """Return deterministic evaluation preprocessing for a candidate model.

    Args:
        model_name: One of the keys in MODEL_NAMES.

    Returns:
        Transform producing a normalized float32 CHW tensor.
    """
    name = model_name.strip().lower()

    if name not in MODEL_NAMES:
        raise ValueError(
            f"Unknown model: {model_name!r}. Choose from {sorted(MODEL_NAMES)}."
        )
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
    """Verify every model's preprocessing pipeline with a synthetic image."""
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
