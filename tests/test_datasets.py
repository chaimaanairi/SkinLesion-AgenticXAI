"""Tests for HAM10000 datasets, loaders, and augmentation previews."""

import pickle

import pandas as pd
import pytest
import torch
from PIL import Image

from src.data.datasets import (
    CLASS_TO_INDEX,
    HAM10000Dataset,
    build_image_index,
    make_cv_loaders,
    make_loader,
    save_augmentation_preview,
)
from src.data.training_utils import (
    CLASSES,
    get_evaluation_transform,
    get_training_transform,
)


@pytest.fixture
def synthetic_dataset(tmp_path):
    """Create group-disjoint synthetic partitions backed by real JPEG files."""
    image_root = tmp_path / "images"
    image_root.mkdir()
    train_records = []
    val_records = []

    for index, diagnosis in enumerate(CLASSES):
        for partition in ("train", "val"):
            image_id = f"{partition}_{index}"
            Image.new("RGB", (320, 280), color=(120 + index, 90, 60)).save(
                image_root / f"{image_id}.jpg"
            )
            record = {
                "image_id": image_id,
                "lesion_id": f"{partition}_lesion_{index}",
                "dx": diagnosis,
                "cv_fold": 1 if partition == "train" else 0,
            }
            (train_records if partition == "train" else val_records).append(record)

    cv_dir = tmp_path / "cv"
    cv_dir.mkdir()
    train = pd.DataFrame(train_records)
    validation = pd.DataFrame(val_records)
    train.to_csv(cv_dir / "fold_0_train.csv", index=False)
    validation.to_csv(cv_dir / "fold_0_val.csv", index=False)
    return image_root, cv_dir, train, validation


def test_image_index_finds_jpegs(synthetic_dataset):
    image_root, _, _, _ = synthetic_dataset
    image_index = build_image_index(image_root)
    assert len(image_index) == 14
    assert "train_0" in image_index
    assert "val_6" in image_index


def test_image_index_rejects_duplicates(tmp_path):
    first = tmp_path / "a"
    second = tmp_path / "b"
    first.mkdir()
    second.mkdir()
    Image.new("RGB", (20, 20)).save(first / "same.jpg")
    Image.new("RGB", (20, 20)).save(second / "same.jpg")
    with pytest.raises(ValueError, match="Multiple JPEG"):
        build_image_index(tmp_path)


def test_dataset_returns_tensor_label_and_id(synthetic_dataset):
    image_root, _, train, _ = synthetic_dataset
    dataset = HAM10000Dataset(
        train,
        get_evaluation_transform("vit"),
        build_image_index(image_root),
    )
    image, label, image_id = dataset[0]
    assert len(dataset) == 7
    assert tuple(image.shape) == (3, 224, 224)
    assert image.dtype == torch.float32
    assert torch.isfinite(image).all()
    assert label == CLASS_TO_INDEX[train.iloc[0]["dx"]]
    assert image_id == train.iloc[0]["image_id"]


def test_dataset_rejects_missing_images(synthetic_dataset):
    image_root, _, train, _ = synthetic_dataset
    image_index = build_image_index(image_root)
    del image_index[train.iloc[0]["image_id"]]
    with pytest.raises(FileNotFoundError, match="missing"):
        HAM10000Dataset(train, get_evaluation_transform("vit"), image_index)


def test_dataset_is_picklable(synthetic_dataset):
    image_root, _, train, _ = synthetic_dataset
    dataset = HAM10000Dataset(
        train, get_training_transform("vit"), build_image_index(image_root)
    )
    restored = pickle.loads(pickle.dumps(dataset))
    image, label, image_id = restored[0]
    assert tuple(image.shape) == (3, 224, 224)
    assert label in range(7)
    assert isinstance(image_id, str)


def test_cv_loaders_are_lesion_separated(synthetic_dataset):
    image_root, cv_dir, train, validation = synthetic_dataset
    train_loader, val_loader, weights = make_cv_loaders(
        "vit",
        fold=0,
        batch_size=2,
        num_workers=0,
        image_root=image_root,
        cv_dir=cv_dir,
    )
    assert len(train_loader.dataset) == len(train)
    assert len(val_loader.dataset) == len(validation)
    assert not (set(train["lesion_id"]) & set(validation["lesion_id"]))
    assert tuple(weights.shape) == (7,)
    assert torch.allclose(weights, torch.ones(7))

    train_images, train_labels, train_ids = next(iter(train_loader))
    val_images, val_labels, val_ids = next(iter(val_loader))
    assert tuple(train_images.shape) == (2, 3, 224, 224)
    assert tuple(val_images.shape) == (2, 3, 224, 224)
    assert tuple(train_labels.shape) == (2,)
    assert tuple(val_labels.shape) == (2,)
    assert len(train_ids) == 2
    assert len(val_ids) == 2


def test_multiprocessing_with_two_workers(synthetic_dataset):
    """Exercise actual DataLoader workers (including macOS spawn)."""
    image_root, _, train, _ = synthetic_dataset
    dataset = HAM10000Dataset(
        train, get_training_transform("vit"), build_image_index(image_root)
    )
    loader = make_loader(dataset, batch_size=2, shuffle=False, num_workers=2)
    images, labels, image_ids = next(iter(loader))
    assert tuple(images.shape) == (2, 3, 224, 224)
    assert tuple(labels.shape) == (2,)
    assert len(image_ids) == 2
    assert torch.isfinite(images).all()


def test_drop_last_training_only(synthetic_dataset):
    """Drop incomplete training batches; retain all validation images."""
    image_root, _, train, _ = synthetic_dataset
    dataset = HAM10000Dataset(
        train, get_evaluation_transform("vit"), build_image_index(image_root)
    )
    train_loader = make_loader(dataset, batch_size=3, shuffle=True, num_workers=0)
    val_loader = make_loader(dataset, batch_size=3, shuffle=False, num_workers=0)
    assert train_loader.drop_last is True
    assert val_loader.drop_last is False
    assert len(train_loader) == 2
    assert len(val_loader) == 3


def test_training_batch_size_one_rejected(synthetic_dataset):
    image_root, _, train, _ = synthetic_dataset
    dataset = HAM10000Dataset(
        train, get_evaluation_transform("vit"), build_image_index(image_root)
    )
    with pytest.raises(ValueError, match="at least 2"):
        make_loader(dataset, batch_size=1, shuffle=True, num_workers=0)


@pytest.mark.parametrize("model_name", ["xception", "vit"])
def test_augmentation_preview_saved(synthetic_dataset, tmp_path, model_name):
    image_root, _, train, _ = synthetic_dataset
    image_path = image_root / f"{train.iloc[0]['image_id']}.jpg"
    output = tmp_path / f"preview_{model_name}.png"
    save_augmentation_preview(image_path, model_name, output)
    assert output.is_file()
    with Image.open(output) as preview:
        assert preview.width > 0
        assert preview.height > 0
