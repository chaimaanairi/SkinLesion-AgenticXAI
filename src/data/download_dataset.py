"""Item 1: download HAM10000 with kagglehub and copy it into data/raw/.

The kagglehub cache keeps the untouched original; data/raw/ gets a working copy.

Usage (from the project root):
    python -m src.data.download_dataset
"""

import shutil
from pathlib import Path

import kagglehub
import pandas as pd

from src import config

DATASET = "kmader/skin-cancer-mnist-ham10000"

NEEDED = [
    "HAM10000_metadata.csv",
    "HAM10000_images_part_1",
    "HAM10000_images_part_2",
]

EXPECTED_IMAGES = 10015


def main():
    print("Downloading HAM10000 using KaggleHub...")

    source = Path(kagglehub.dataset_download(DATASET))
    print(f"Dataset source: {source}")

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)

    for name in NEEDED:
        src = source / name
        dst = config.RAW_DIR / name

        if not src.exists():
            raise FileNotFoundError(f"Required dataset component missing: {src}")

        if dst.exists():
            print(f"{name}: already exists, checking later")
            continue

        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)

        print(f"{name}: copied successfully")

    print("\nVerifying dataset...")

    metadata_path = config.RAW_DIR / "HAM10000_metadata.csv"

    metadata = pd.read_csv(metadata_path)

    part1 = config.RAW_DIR / "HAM10000_images_part_1"
    part2 = config.RAW_DIR / "HAM10000_images_part_2"

    images1 = list(part1.glob("*.jpg"))
    images2 = list(part2.glob("*.jpg"))

    total_images = len(images1) + len(images2)

    print(f"Metadata records: {len(metadata)}")
    print(f"Part 1 images: {len(images1)}")
    print(f"Part 2 images: {len(images2)}")
    print(f"Total images: {total_images}")

    if total_images != EXPECTED_IMAGES:
        raise RuntimeError(f"Expected {EXPECTED_IMAGES} images, found {total_images}")

    if len(metadata) != EXPECTED_IMAGES:
        raise RuntimeError(
            "Metadata row count does not match the expected dataset size."
        )

    image_ids = [p.stem for p in images1 + images2]

    # Check duplicate image IDs
    if len(image_ids) != len(set(image_ids)):
        raise RuntimeError("Duplicate image IDs detected.")

    # Check duplicate metadata IDs
    if metadata["image_id"].duplicated().any():
        raise RuntimeError("Duplicate metadata image IDs detected.")

    # Compare image identifiers
    image_id_set = set(image_ids)
    metadata_ids = set(metadata["image_id"])

    missing = metadata_ids - image_id_set
    extra = image_id_set - metadata_ids

    if missing or extra:
        raise RuntimeError(
            f"Image ID mismatch: {len(missing)} missing, {len(extra)} unexpected"
        )

    print("\nHAM10000 download verification passed!")


if __name__ == "__main__":
    main()
