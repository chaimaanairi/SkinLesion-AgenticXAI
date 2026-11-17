"""Model factory for the CNN and transformer candidate models.

Phase 2 - CNN and transformer training.

All architectures use timm. Model identifiers, families and extra
architecture arguments are imported from src/data/transforms.py to keep
preprocessing and model construction consistent.

Models:
    CNN:
        xception      legacy_xception.tf_in1k
        inceptionv3   inception_v3.tv_in1k
        densenet201   densenet201.tv_in1k
    Transformer:
        vit           vit_base_patch16_224.augreg2_in21k_ft_in1k
        vit_hybrid    vit_base_r50_s16_224.orig_in21k
        dinov2        vit_base_patch14_dinov2.lvd142m (run at 224 x 224)
        swinv2        swinv2_tiny_window8_256.ms_in1k

The ImageNet classifier is replaced with a seven-class head.

The optimizer supports different learning rates for the pretrained
backbone and the newly initialized classification head. Learning rates
are fixed per model family (FAMILY_LEARNING_RATES).
"""

import timm
import torch

from src.data.training_utils import CLASSES
from src.data.transforms import MODEL_FAMILIES, MODEL_KWARGS, MODEL_NAMES

NUM_CLASSES = len(CLASSES)


# Frozen fine-tuning learning rates by model family (see docs/decisions.md).
FAMILY_LEARNING_RATES = {
    "cnn": {"backbone_lr": 1e-4, "head_lr": 1e-3},
    "transformer": {"backbone_lr": 1e-5, "head_lr": 1e-4},
}


def model_family(model_name: str) -> str:
    """Return 'cnn' or 'transformer' for a model key."""
    name = model_name.strip().lower()
    if name not in MODEL_FAMILIES:
        raise ValueError(
            f"Unknown model: {model_name!r}. Choose from {sorted(MODEL_NAMES)}."
        )
    return MODEL_FAMILIES[name]


def create_model(
    model_name: str,
    *,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    drop_rate: float = 0.3,
) -> torch.nn.Module:
    """Create a registered timm classifier with a configurable head.
    Args:
        model_name: One of the keys in MODEL_NAMES.
        num_classes: Number of output diagnostic classes.
        pretrained: Whether to load pretrained backbone weights.
        drop_rate: Dropout probability for supported classifier layers.

    Returns:
        A timm PyTorch model.

    Notes:
        Setting pretrained=True may download pretrained weights.
        The model remains on CPU until moved to the selected device.
    """
    name = model_name.strip().lower()

    if name not in MODEL_NAMES:
        raise ValueError(
            f"Unknown model: {model_name!r}. Choose from {sorted(MODEL_NAMES)}."
        )

    if not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError("num_classes must be an integer >= 2")

    if not 0.0 <= drop_rate < 1.0:
        raise ValueError("drop_rate must be between 0 and 1 (exclusive)")

    model = timm.create_model(
        MODEL_NAMES[name],
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
        **MODEL_KWARGS.get(name, {}),
    )

    return model


def parameter_groups(
    model: torch.nn.Module,
    *,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
) -> list[dict]:
    """Build optimizer groups for backbone and classification head.

    The backbone uses a smaller learning rate to preserve pretrained
    visual representations. The randomly initialized classification
    head uses a larger learning rate.

    Create the optimizer before freezing backbone parameters for
    head-only warm-up. The optimizer retains both groups when the
    backbone is subsequently unfrozen.

    Args:
        model: A model created by create_model().
        backbone_lr: Learning rate for pretrained backbone layers.
        head_lr: Learning rate for the classification head.
        weight_decay: AdamW weight decay for both groups.

    Returns:
        Two optimizer parameter groups.
    """
    if backbone_lr <= 0:
        raise ValueError("backbone_lr must be positive")

    if head_lr <= 0:
        raise ValueError("head_lr must be positive")

    if weight_decay < 0:
        raise ValueError("weight_decay must be nonnegative")

    head_params = list(model.get_classifier().parameters())

    head_ids = {id(parameter) for parameter in head_params}

    backbone_params = [
        parameter for parameter in model.parameters() if id(parameter) not in head_ids
    ]

    if not head_params:
        raise RuntimeError("The model has no identifiable classification head")

    if not backbone_params:
        raise RuntimeError("The model has no identifiable backbone parameters")

    all_ids = [id(p) for p in model.parameters()]
    grouped_ids = [id(p) for p in backbone_params + head_params]

    if len(grouped_ids) != len(set(grouped_ids)):
        raise RuntimeError("Duplicate parameters in optimizer groups.")

    if set(grouped_ids) != set(all_ids):
        raise RuntimeError("Optimizer groups do not cover all model parameters.")

    return [
        {
            "params": backbone_params,
            "lr": backbone_lr,
            "weight_decay": weight_decay,
        },
        {
            "params": head_params,
            "lr": head_lr,
            "weight_decay": weight_decay,
        },
    ]
