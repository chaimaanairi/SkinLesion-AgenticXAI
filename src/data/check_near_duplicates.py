"""Screen HAM10000 for visually similar images across different lesions.

Phase 1 - Task 3: Near-duplicate detection.

Uses 64-bit difference hashing (dHash) and Hamming distance.
Only cross-lesion candidates are reported.

Run from project root:
    python -m src.data.check_near_duplicates

This is a screening method, not proof of image duplication.
Original dataset files are never modified.
"""

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from tqdm import tqdm

from src import config

EXPECTED_IMAGES = 10015
HASH_SIZE = 8
MAX_DISTANCE = 4
BATCH_SIZE = 128
REVIEW_PAIRS = 12

IMAGE_FOLDERS = (
    "HAM10000_images_part_1",
    "HAM10000_images_part_2",
)

REPORT_COLUMNS = [
    "image_a",
    "image_b",
    "lesion_a",
    "lesion_b",
    "dx_a",
    "dx_b",
    "distance",
]

# Number of set bits in each possible byte.
BIT_COUNTS = np.array(
    [int(i).bit_count() for i in range(256)],
    dtype=np.uint8,
)


def dhash(path) -> np.uint64:
    """Calculate a 64-bit difference hash for an image."""
    with Image.open(path) as image:
        small = ImageOps.exif_transpose(image).convert("L")
        small = small.resize(
            (HASH_SIZE + 1, HASH_SIZE),
            Image.Resampling.LANCZOS,
        )
        pixels = np.asarray(small, dtype=np.int16)

    differences = pixels[:, 1:] > pixels[:, :-1]

    value = 0
    for bit in differences.flat:
        value = (value << 1) | int(bit)

    return np.uint64(value)


def load_inventory() -> tuple[pd.DataFrame, dict]:
    """Load metadata and verify that every image is accounted for."""
    metadata_path = config.RAW_DIR / "HAM10000_metadata.csv"

    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)

    df = pd.read_csv(metadata_path)

    required = {"image_id", "lesion_id", "dx"}
    missing_columns = required - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing metadata columns: {sorted(missing_columns)}")

    if len(df) != EXPECTED_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_IMAGES} metadata records, found {len(df)}"
        )

    if df[list(required)].isna().any().any():
        raise ValueError("Missing critical metadata values.")

    # Check for empty strings and literal "unknown" values.
    for column in ("image_id", "lesion_id", "dx"):
        values = df[column].astype("string").str.strip().str.lower()

        if values.isin(["", "unknown"]).any():
            raise ValueError(f"Invalid empty or unknown values in {column}.")

    if df["image_id"].duplicated().any():
        raise ValueError("Duplicate image identifiers in metadata.")

    paths = {}

    for folder_name in IMAGE_FOLDERS:
        folder = config.RAW_DIR / folder_name

        if not folder.is_dir():
            raise FileNotFoundError(folder)

        for path in sorted(folder.glob("*.jpg")):
            if path.stem in paths:
                raise ValueError(f"Duplicate image filename: {path.stem}")

            paths[path.stem] = path

    metadata_ids = set(df["image_id"])
    file_ids = set(paths)

    missing = metadata_ids - file_ids
    unexpected = file_ids - metadata_ids

    if missing or unexpected:
        raise ValueError(
            "Image inventory mismatch: "
            f"{len(missing)} missing, "
            f"{len(unexpected)} unexpected"
        )

    return df.reset_index(drop=True), paths


def compute_hashes(df: pd.DataFrame, paths: dict) -> np.ndarray:
    """Compute dHash values for every metadata image."""
    hashes = []

    for image_id in tqdm(df["image_id"], desc="Hashing images"):
        hashes.append(dhash(paths[image_id]))

    return np.asarray(hashes, dtype=np.uint64)


def find_candidates(
    df: pd.DataFrame,
    hashes: np.ndarray,
) -> pd.DataFrame:
    """Find cross-lesion pairs within the Hamming-distance threshold."""
    records = []
    lesion_ids = df["lesion_id"].to_numpy()
    image_ids = df["image_id"].to_numpy()
    diagnoses = df["dx"].to_numpy()

    n_images = len(hashes)

    for start in tqdm(
        range(0, n_images, BATCH_SIZE),
        desc="Comparing hashes",
    ):
        end = min(start + BATCH_SIZE, n_images)

        # Each batch is compared with all later images.
        xor = np.bitwise_xor(
            hashes[start:end, None],
            hashes[None, :],
        )

        # Interpret each uint64 as eight bytes.
        xor_bytes = xor.view(np.uint8).reshape(
            end - start,
            n_images,
            8,
        )

        distances = BIT_COUNTS[xor_bytes].sum(
            axis=2,
            dtype=np.uint8,
        )

        for local_i, i in enumerate(range(start, end)):
            # Only compare with later images, avoiding duplicate pairs.
            later_distances = distances[local_i, i + 1 :]

            candidate_offsets = np.flatnonzero(later_distances <= MAX_DISTANCE)

            for offset in candidate_offsets:
                j = i + 1 + int(offset)

                # Same-lesion images are handled by group splitting.
                if lesion_ids[i] == lesion_ids[j]:
                    continue

                records.append(
                    {
                        "image_a": image_ids[i],
                        "image_b": image_ids[j],
                        "lesion_a": lesion_ids[i],
                        "lesion_b": lesion_ids[j],
                        "dx_a": diagnoses[i],
                        "dx_b": diagnoses[j],
                        "distance": int(later_distances[offset]),
                    }
                )

    result = pd.DataFrame(
        records,
        columns=REPORT_COLUMNS,
    )

    if not result.empty:
        result = result.sort_values(["distance", "image_a", "image_b"]).reset_index(
            drop=True
        )

    return result


def create_review_sheets(
    candidates: pd.DataFrame,
    paths: dict,
    output_dir,
) -> list:
    """Generate paginated review sheets for distance-zero candidates."""
    priority = candidates[candidates["distance"] == 0]

    if priority.empty:
        priority = candidates.head(REVIEW_PAIRS)

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []

    thumb_width = 240
    thumb_height = 180
    margin = 20
    header_height = 24
    label_height = 48

    sheet_width = thumb_width * 2 + margin * 3
    row_height = header_height + thumb_height + label_height + margin

    for start in range(0, len(priority), REVIEW_PAIRS):
        batch = priority.iloc[start : start + REVIEW_PAIRS]

        sheet = Image.new(
            "RGB",
            (sheet_width, row_height * len(batch)),
            "white",
        )
        draw = ImageDraw.Draw(sheet)

        for local_index, row in enumerate(batch.itertuples()):
            y = local_index * row_height
            pair_number = start + local_index + 1

            draw.text(
                (margin, y + 3),
                f"Pair {pair_number} | dHash distance: {row.distance}",
                fill="black",
            )

            for col, image_id in enumerate((row.image_a, row.image_b)):
                with Image.open(paths[image_id]) as image:
                    thumbnail = ImageOps.contain(
                        ImageOps.exif_transpose(image).convert("RGB"),
                        (thumb_width, thumb_height),
                        method=Image.Resampling.LANCZOS,
                    )

                x = margin + col * (thumb_width + margin)
                image_y = y + header_height

                x += (thumb_width - thumbnail.width) // 2
                image_y += (thumb_height - thumbnail.height) // 2

                sheet.paste(thumbnail, (x, image_y))

            draw.text(
                (margin, y + header_height + thumb_height + 5),
                f"{row.image_a} | {row.lesion_a} | {row.dx_a}",
                fill="black",
            )
            draw.text(
                (
                    margin + thumb_width + margin,
                    y + header_height + thumb_height + 5,
                ),
                f"{row.image_b} | {row.lesion_b} | {row.dx_b}",
                fill="black",
            )

        page_number = start // REVIEW_PAIRS + 1
        output_path = output_dir / f"near_duplicate_review_{page_number:02d}.png"
        sheet.save(output_path)
        saved_paths.append(output_path)

    return saved_paths


def main() -> None:
    """Run the HAM10000 cross-lesion near-duplicate screening."""
    print("\n========== HAM10000 NEAR-DUPLICATE CHECK ==========")

    df, paths = load_inventory()

    print(f"Images verified: {len(df)}")
    print(f"Hash size: {HASH_SIZE * HASH_SIZE} bits")
    print(f"Maximum Hamming distance: {MAX_DISTANCE}")

    hashes = compute_hashes(df, paths)
    candidates = find_candidates(df, hashes)

    output_dir = config.ROOT / "docs" / "data_audit"
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "cross_lesion_near_duplicates.csv"
    candidates.to_csv(csv_path, index=False)

    review_dir = config.ROOT / "outputs" / "figures" / "near_duplicates"

    review_paths = create_review_sheets(
        candidates,
        paths,
        review_dir,
    )

    distance_counts = {
        str(int(distance)): int(count)
        for distance, count in candidates["distance"]
        .value_counts()
        .sort_index()
        .items()
    }

    different_diagnoses = int((candidates["dx_a"] != candidates["dx_b"]).sum())

    summary = {
        "method": "64-bit difference hash",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "images_analyzed": len(df),
        "total_unique_image_pairs": len(df) * (len(df) - 1) // 2,
        "hash_bits": HASH_SIZE * HASH_SIZE,
        "max_hamming_distance": MAX_DISTANCE,
        "cross_lesion_candidate_pairs": len(candidates),
        "different_diagnosis_pairs": different_diagnoses,
        "distance_distribution": distance_counts,
        "limitations": (
            "dHash screening cannot establish the absence "
            "of all visually similar or duplicated images."
        ),
    }

    summary_path = output_dir / "near_duplicate_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\n========== NEAR-DUPLICATE SUMMARY ==========")
    print(f"Images analyzed: {len(df)}")
    print(f"Unique image pairs evaluated: {summary['total_unique_image_pairs']}")
    print(f"Cross-lesion candidate pairs: {len(candidates)}")
    print(f"Pairs with different diagnoses: {different_diagnoses}")
    print(f"Distance distribution: {distance_counts}")

    print(f"\nCandidate report: {csv_path}")
    print(f"Summary report: {summary_path}")

    if review_paths:
        print(f"\nGenerated {len(review_paths)} visual review sheets:")

        for path in review_paths:
            print(f"  {path.relative_to(config.ROOT)}")

        print(
            "\nManual review required before finalizing the dataset splitting strategy."
        )
    else:
        print(
            "\nNo cross-lesion candidates were detected "
            "at the specified dHash threshold."
        )

    print(
        "This screening does not guarantee "
        "that all possible duplicate images were found."
    )


if __name__ == "__main__":
    main()
