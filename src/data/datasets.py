"""HAM10000 datasets and leakage-aware PyTorch DataLoaders.

Phase 1 - final integration.

Run:
    python -m src.data.datasets

The smoke test loads real training/validation images with two workers,
then creates deterministic augmentation previews. It never loads test images.
"""

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import save_image

from src import config
from src.data.training_utils import (
    CLASSES,
    calculate_class_weights,
    get_evaluation_transform,
    get_training_transform,
    load_fold_data,
)
from src.data.transforms import get_data_config

CLASS_TO_INDEX = {label: index for index, label in enumerate(CLASSES)}
SPLITS_DIR = config.ROOT / "data" / "splits"


def build_image_index(image_root: Path = config.RAW_DIR) -> dict[str, Path]:
    """Locate JPEG files and reject ambiguous image IDs."""
    image_root = Path(image_root)
    if not image_root.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {image_root}")

    image_index: dict[str, Path] = {}
    for path in sorted(image_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg"}:
            continue
        if path.stem in image_index:
            raise ValueError(
                f"Multiple JPEG files found for {path.stem}: "
                f"{image_index[path.stem]} and {path}"
            )
        image_index[path.stem] = path

    if not image_index:
        raise FileNotFoundError(f"No JPEG images found under {image_root}")
    return image_index


class HAM10000Dataset(Dataset):
    """Return (image tensor, class index, image ID) for a manifest."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        transform,
        image_index: dict[str, Path],
    ) -> None:
        required = {"image_id", "lesion_id", "dx"}
        missing = required - set(manifest.columns)
        if missing:
            raise ValueError(f"Manifest missing columns: {sorted(missing)}")
        if manifest.empty:
            raise ValueError("Dataset manifest is empty")
        if manifest[list(required)].isna().any().any():
            raise ValueError("Dataset manifest contains missing values")
        if manifest["image_id"].duplicated().any():
            raise ValueError("Dataset manifest has duplicate image IDs")

        unknown = set(manifest["dx"]) - set(CLASSES)
        if unknown:
            raise ValueError(f"Unknown diagnostic classes: {sorted(unknown)}")
        if transform is None:
            raise ValueError("A preprocessing transform is required")

        image_ids = manifest["image_id"].tolist()
        missing_images = [
            image_id for image_id in image_ids if image_id not in image_index
        ]
        if missing_images:
            raise FileNotFoundError(
                f"{len(missing_images)} image files are missing. "
                f"Examples: {missing_images[:5]}"
            )

        self.image_ids = image_ids
        self.paths = [Path(image_index[image_id]) for image_id in image_ids]
        self.labels = [CLASS_TO_INDEX[label] for label in manifest["dx"]]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        """Apply the transform, which handles EXIF orientation and RGB."""
        with Image.open(self.paths[index]) as image:
            tensor = self.transform(image.copy())
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("Image transform must return a torch.Tensor")
        return tensor, self.labels[index], self.image_ids[index]


def make_loader(
    dataset: HAM10000Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int = 42,
) -> DataLoader:
    """Build a loader; training drops incomplete batches, evaluation does not."""
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if shuffle and batch_size < 2:
        raise ValueError("Training batch_size must be at least 2 for BatchNorm")
    if not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError("num_workers must be a nonnegative integer")
    if shuffle and len(dataset) < batch_size:
        raise ValueError("Training dataset must contain at least one full batch")

    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=num_workers > 0,
        generator=generator,
    )


def make_cv_loaders(
    model_name: str,
    fold: int,
    *,
    batch_size: int = 16,
    num_workers: int = 0,
    image_root: Path = config.RAW_DIR,
    cv_dir: Path = SPLITS_DIR / "cv",
) -> tuple[DataLoader, DataLoader, torch.Tensor]:
    """Return group-disjoint training/validation loaders and training-only weights."""
    train_df, val_df = load_fold_data(fold, cv_dir=Path(cv_dir))
    if set(train_df["image_id"]) & set(val_df["image_id"]):
        raise RuntimeError("Cross-validation image leakage")
    if set(train_df["lesion_id"]) & set(val_df["lesion_id"]):
        raise RuntimeError("Cross-validation lesion leakage")

    image_index = build_image_index(image_root)
    train_dataset = HAM10000Dataset(
        train_df, get_training_transform(model_name), image_index
    )
    val_dataset = HAM10000Dataset(
        val_df, get_evaluation_transform(model_name), image_index
    )
    weights, _ = calculate_class_weights(train_df["dx"])

    train_loader = make_loader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        seed=42 + fold,
    )
    val_loader = make_loader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader, weights


def load_frozen_partition(
    partition: str,
    splits_dir: Path = SPLITS_DIR,
) -> pd.DataFrame:
    """Load a frozen partition without modifying its metadata."""
    if partition not in {"development", "test"}:
        raise ValueError("Partition must be development or test")
    manifest = pd.read_csv(Path(splits_dir) / f"{partition}.csv")
    required = {"image_id", "lesion_id", "dx", "split"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"{partition}: missing columns {sorted(missing)}")
    if set(manifest["split"]) != {partition}:
        raise ValueError(f"{partition}: incorrect split labels")
    return manifest


def make_development_loader(
    model_name: str,
    *,
    batch_size: int = 16,
    num_workers: int = 0,
    image_root: Path = config.RAW_DIR,
    splits_dir: Path = SPLITS_DIR,
) -> tuple[DataLoader, torch.Tensor]:
    """Prepare final training on development only, after CV model selection."""
    development = load_frozen_partition("development", splits_dir)
    dataset = HAM10000Dataset(
        development,
        get_training_transform(model_name),
        build_image_index(image_root),
    )
    weights, _ = calculate_class_weights(development["dx"])
    loader = make_loader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    return loader, weights


def make_test_loader(
    model_name: str,
    *,
    batch_size: int = 16,
    num_workers: int = 0,
    image_root: Path = config.RAW_DIR,
    splits_dir: Path = SPLITS_DIR,
) -> DataLoader:
    """Prepare held-out test evaluation ONLY after final model selection."""
    test = load_frozen_partition("test", splits_dir)
    dataset = HAM10000Dataset(
        test,
        get_evaluation_transform(model_name),
        build_image_index(image_root),
    )
    return make_loader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )


def save_augmentation_preview(
    image_path: Path,
    model_name: str,
    output: Path,
) -> None:
    """Save an evaluation tile followed by seven randomized training tiles."""
    data_config = get_data_config(model_name)
    mean = torch.tensor(data_config["mean"], dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(data_config["std"], dtype=torch.float32).view(3, 1, 1)
    evaluation_transform = get_evaluation_transform(model_name)
    training_transform = get_training_transform(model_name)

    with Image.open(image_path) as source:
        image = source.copy()

    tiles = [evaluation_transform(image)]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        tiles.extend(training_transform(image) for _ in range(7))

    visible_tiles = [(tile * std + mean).clamp(0, 1) for tile in tiles]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_image(visible_tiles, output, nrow=4, padding=6, pad_value=1.0)


def main() -> None:
    """Verify both models with real fold-0 images and two DataLoader workers."""
    print("\n========== HAM10000 DATALOADER SMOKE TEST ==========")
    for model_name in ("xception", "vit"):
        print(f"\nModel: {model_name}")
        train_loader, val_loader, weights = make_cv_loaders(
            model_name, fold=0, batch_size=2, num_workers=2
        )

        train_images, train_labels, train_ids = next(iter(train_loader))
        val_images, val_labels, val_ids = next(iter(val_loader))
        image_size = 299 if model_name == "xception" else 224

        for images, labels, image_ids in (
            (train_images, train_labels, train_ids),
            (val_images, val_labels, val_ids),
        ):
            assert tuple(images.shape) == (2, 3, image_size, image_size)
            assert images.dtype == torch.float32
            assert torch.isfinite(images).all()
            assert tuple(labels.shape) == (2,)
            assert len(image_ids) == 2

        assert len(train_loader.dataset) == 6408
        assert len(val_loader.dataset) == 1603
        assert tuple(weights.shape) == (len(CLASSES),)
        print(f"Training images: {len(train_loader.dataset)}")
        print(f"Validation images: {len(val_loader.dataset)}")
        print(f"Training batch: {tuple(train_images.shape)}")
        print(f"Validation batch: {tuple(val_images.shape)}")
        print(f"Class weights: {tuple(weights.shape)}")
        print("num_workers=2: PASSED")

        # Drop active iterators/loaders when changing architectures.
        del train_loader, val_loader

    train_df, _ = load_fold_data(0)
    melanoma_ids = train_df.loc[train_df["dx"] == "mel", "image_id"].sort_values()
    if melanoma_ids.empty:
        raise RuntimeError("No melanoma images in fold-0 training data")

    image_index = build_image_index()
    image_path = image_index[melanoma_ids.iloc[0]]
    for model_name in ("xception", "vit"):
        output = config.ROOT / "outputs" / "figures" / f"augmentation_{model_name}.png"
        save_augmentation_preview(image_path, model_name, output)
        print(f"Saved: {output.relative_to(config.ROOT)}")

    print("\nHAM10000 DataLoader smoke test passed!")


if __name__ == "__main__":
    main()
