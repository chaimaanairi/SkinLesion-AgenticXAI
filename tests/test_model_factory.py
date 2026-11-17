"""Tests for model construction and training compatibility (src/models/factory.py).

Run:
    python -m pytest tests/test_model_factory.py -v

Uses synthetic inputs and randomly initialized weights (pretrained=False).
Does not access HAM10000 or download pretrained checkpoints.
Every registered model is tested automatically.
"""

import gc

import pytest
import torch
import torch.nn.functional as F

from src.data.transforms import EXPECTED_SHAPES, MODEL_FAMILIES, MODEL_NAMES
from src.models.factory import (
    FAMILY_LEARNING_RATES,
    NUM_CLASSES,
    create_model,
    model_family,
    parameter_groups,
)

ALL_MODELS = sorted(MODEL_NAMES)


def family_groups(model, model_name):
    """Optimizer groups with the frozen learning rates of the model's family."""
    rates = FAMILY_LEARNING_RATES[model_family(model_name)]
    return parameter_groups(model, weight_decay=1e-4, **rates)


@pytest.mark.parametrize("model_name", ALL_MODELS)
def test_model_factory_inference(model_name):
    """Construction, family, optimizer groups and inference output."""
    model = create_model(model_name, pretrained=False, num_classes=NUM_CLASSES)

    assert model_family(model_name) == MODEL_FAMILIES[model_name]

    head = model.get_classifier()
    assert isinstance(head, torch.nn.Linear)
    assert head.out_features == NUM_CLASSES

    groups = family_groups(model, model_name)
    assert len(groups) == 2
    assert groups[0]["lr"] < groups[1]["lr"]

    group_ids = [id(p) for group in groups for p in group["params"]]
    assert len(group_ids) == len(set(group_ids))
    assert set(group_ids) == {id(p) for p in model.parameters()}

    model.eval()
    x = torch.randn(1, *EXPECTED_SHAPES[model_name])
    with torch.inference_mode():
        output = model(x)

    assert isinstance(output, torch.Tensor)
    assert output.shape == (1, NUM_CLASSES)
    assert torch.isfinite(output).all()

    del model, groups, x, output
    gc.collect()


@pytest.mark.parametrize("model_name", ALL_MODELS)
def test_model_factory_training_step(model_name):
    """Forward pass, gradients and one optimizer update in training mode."""
    torch.manual_seed(42)

    model = create_model(model_name, pretrained=False, num_classes=NUM_CLASSES)
    model.train()

    optimizer = torch.optim.AdamW(family_groups(model, model_name))

    # Batch size 2 supports training-mode BatchNorm.
    x = torch.randn(2, *EXPECTED_SHAPES[model_name])
    y = torch.tensor([0, 1], dtype=torch.long)

    optimizer.zero_grad(set_to_none=True)
    output = model(x)

    assert isinstance(output, torch.Tensor)
    assert output.shape == (2, NUM_CLASSES)

    loss = F.cross_entropy(output, y)
    assert torch.isfinite(loss)

    loss.backward()

    head_grads = [
        p.grad for p in model.get_classifier().parameters() if p.grad is not None
    ]
    assert head_grads
    assert all(torch.isfinite(grad).all() for grad in head_grads)

    head_before = [p.detach().clone() for p in model.get_classifier().parameters()]
    optimizer.step()
    head_after = list(model.get_classifier().parameters())
    assert any(
        not torch.equal(a, b) for a, b in zip(head_before, head_after, strict=True)
    )

    del model, optimizer, x, y, output, loss
    gc.collect()


@pytest.mark.parametrize("model_name", ALL_MODELS)
def test_forward_features_and_head_split(model_name):
    """Needed for Grad-CAM: forward_head(forward_features(x)) == model(x)."""
    model = create_model(model_name, pretrained=False).eval()
    x = torch.randn(1, *EXPECTED_SHAPES[model_name])
    with torch.no_grad():
        full = model(x)
        split = model.forward_head(model.forward_features(x))
    assert torch.allclose(full, split, atol=1e-4)

    del model
    gc.collect()


def test_transformers_use_smaller_learning_rates_than_cnns():
    cnn = FAMILY_LEARNING_RATES["cnn"]
    transformer = FAMILY_LEARNING_RATES["transformer"]
    assert transformer["backbone_lr"] < cnn["backbone_lr"]
    assert transformer["head_lr"] < cnn["head_lr"]


def test_dinov2_built_at_224():
    model = create_model("dinov2", pretrained=False)
    assert tuple(model.patch_embed.grid_size) == (16, 16)


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="Unknown model"):
        create_model("resnet50", pretrained=False)
    with pytest.raises(ValueError, match="Unknown model"):
        model_family("resnet50")


@pytest.mark.parametrize("bad", [0, 1, 2.5])
def test_invalid_num_classes(bad):
    with pytest.raises(ValueError):
        create_model("xception", pretrained=False, num_classes=bad)


@pytest.mark.parametrize("bad", [-0.1, 1.0])
def test_invalid_drop_rate(bad):
    with pytest.raises(ValueError):
        create_model("xception", pretrained=False, drop_rate=bad)
