
"""Model factory for original XceptionNet and ViT-B/16.

Phase 2 - CNN and Vision Transformer training.

Both architectures use timm. Model identifiers are imported from
src/data/transforms.py to keep preprocessing and pretrained model
configurations consistent.

Models:
    xception: legacy_xception.tf_in1k
    vit: vit_base_patch16_224.augreg2_in21k_ft_in1k

The ImageNet classifier is replaced with a seven-class head.

The optimizer supports different learning rates for the pretrained
backbone and the newly initialized classification head.
"""

import timm
import torch

from src.data.training_utils import CLASSES
from src.data.transforms import MODEL_NAMES

NUM_CLASSES = len(CLASSES)


def create_model(
    model_name: str,
    *,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    drop_rate: float = 0.3,
) -> torch.nn.Module:
    """Create Xception or ViT with a configurable classification head.

    Args:
        model_name: "xception" or "vit".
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
            f"Unknown model: {model_name!r}. "
            "Choose 'xception' or 'vit'."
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
        parameter
        for parameter in model.parameters()
        if id(parameter) not in head_ids
    ]

    if not head_params:
        raise RuntimeError(
            "The model has no identifiable classification head"
        )

    if not backbone_params:
        raise RuntimeError(
            "The model has no identifiable backbone parameters"
        )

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
