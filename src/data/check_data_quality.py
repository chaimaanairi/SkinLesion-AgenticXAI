"""Check HAM10000 image integrity, exact duplicates and class imbalance.

Phase 1 - Task 3.

Run:
    python -m src.data.check_data_quality

Raw dataset files are never modified.
"""

import hashlib
from collections import defaultdict

import pandas as pd
from PIL import Image

from src import config

EXPECTED_IMAGES = 10015
IMAGE_FOLDERS = (
    "HAM10000_images_part_1",
    "HAM10000_images_part_2",
)


def inspect_image(path):
    """Read an image completely and compute its SHA-256 hash."""
    result = {
        "image_id": path.stem,
        "filename": path.name,
        "folder": path.parent.name,
        "width": None,
        "height": None,
        "format": None,
        "status": "ok",
        "error": "",
        "sha256": None,
    }

    try:
        with Image.open(path) as image:
            result["format"] = image.format
            result["width"], result["height"] = image.size
            image.load()

            if image.format != "JPEG":
                result["status"] = "unexpected_format"

        with path.open("rb") as file:
            result["sha256"] = hashlib.file_digest(file, "sha256").hexdigest()

    except (OSError, ValueError) as error:
        result["status"] = "unreadable"
        result["error"] = str(error)

    return result


def main() -> None:
    """Generate image-integrity and class-imbalance reports."""
    metadata_path = config.RAW_DIR / "HAM10000_metadata.csv"
    output_dir = config.ROOT / "docs" / "data_audit"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(metadata_path)

    image_paths = []

    for folder_name in IMAGE_FOLDERS:
        folder = config.RAW_DIR / folder_name

        if not folder.is_dir():
            raise FileNotFoundError(folder)

        image_paths.extend(sorted(folder.glob("*.jpg")))

    print("\n========== HAM10000 DATA QUALITY ==========")
    print(f"Images found: {len(image_paths)}")

    records = []

    for index, path in enumerate(image_paths, start=1):
        records.append(inspect_image(path))

        if index % 1000 == 0:
            print(f"Inspected {index}/{len(image_paths)} images")

    images_df = pd.DataFrame.from_records(records)

    # Associate each image with its lesion and diagnosis.
    images_df = images_df.merge(
        df[["image_id", "lesion_id", "dx"]],
        on="image_id",
        how="left",
        validate="one_to_one",
    )
    if images_df[["lesion_id", "dx"]].isna().any().any():
        raise RuntimeError("Some image files have no matching metadata record.")

    if set(images_df["image_id"]) != set(df["image_id"]):
        raise RuntimeError("Image filenames and metadata image IDs do not match.")

    # Detect duplicate file contents.
    valid_hashes = images_df.dropna(subset=["sha256"])

    duplicate_images = valid_hashes[
        valid_hashes.duplicated("sha256", keep=False)
    ].copy()

    duplicate_images = duplicate_images.sort_values(["sha256", "image_id"])

    # Flag hashes associated with different lesion IDs.
    hash_groups = defaultdict(set)

    for row in valid_hashes.itertuples():
        hash_groups[row.sha256].add(row.lesion_id)

    cross_lesion_hashes = {
        digest for digest, lesions in hash_groups.items() if len(lesions) > 1
    }

    cross_lesion_duplicates = duplicate_images[
        duplicate_images["sha256"].isin(cross_lesion_hashes)
    ].copy()

    # Class imbalance analysis.
    class_report = (
        df["dx"].value_counts().rename_axis("diagnosis").reset_index(name="image_count")
    )

    class_report["percentage"] = (class_report["image_count"] / len(df) * 100).round(2)

    class_report["relative_frequency"] = (class_report["image_count"] / len(df)).round(
        6
    )

    # Image dimensions.
    dimension_report = (
        images_df.groupby(
            ["width", "height", "format"],
            dropna=False,
        )
        .size()
        .reset_index(name="image_count")
        .sort_values("image_count", ascending=False)
    )

    # Save reports.
    images_df.to_csv(
        output_dir / "image_integrity.csv",
        index=False,
    )

    duplicate_images.to_csv(
        output_dir / "exact_duplicate_images.csv",
        index=False,
    )

    cross_lesion_duplicates.to_csv(
        output_dir / "cross_lesion_duplicates.csv",
        index=False,
    )

    dimension_report.to_csv(
        output_dir / "image_dimensions.csv",
        index=False,
    )

    class_report.to_csv(
        output_dir / "class_imbalance.csv",
        index=False,
    )

    unreadable = int((images_df["status"] == "unreadable").sum())

    unexpected_format = int((images_df["status"] == "unexpected_format").sum())

    print("\n========== QUALITY SUMMARY ==========")
    print(f"Images inspected: {len(images_df)}")
    print(f"Unreadable images: {unreadable}")
    print(f"Unexpected formats: {unexpected_format}")
    print(f"Exact duplicate image records: {len(duplicate_images)}")
    print(
        "Cross-lesion duplicate records:",
        len(cross_lesion_duplicates),
    )
    print("\nClass distribution:")
    print(class_report.to_string(index=False))

    print(f"\nReports saved to: {output_dir}")

    problems = []

    if len(images_df) != EXPECTED_IMAGES:
        problems.append(f"Expected {EXPECTED_IMAGES} images, found {len(images_df)}")

    if unreadable:
        problems.append(f"{unreadable} unreadable images")

    if unexpected_format:
        problems.append(f"{unexpected_format} unexpected image formats")

    if cross_lesion_hashes:
        problems.append(
            f"{len(cross_lesion_hashes)} exact duplicate "
            "hash groups span multiple lesion IDs"
        )

    if problems:
        print("\n========== REVIEW REQUIRED ==========")

        for problem in problems:
            print(f"- {problem}")

        raise RuntimeError(
            "Data-quality problems detected. Review the saved reports before splitting."
        )

    print("\nHAM10000 image-quality checks passed!")


if __name__ == "__main__":
    main()
