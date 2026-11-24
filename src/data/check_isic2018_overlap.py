"""Overlap audit: ISIC 2018 Task 3 test set vs all 10,015 HAM10000 images.

Run once, before any model sees the ISIC 2018 images. Checks:
  1. Image ID overlap.
  2. Exact duplicates (SHA-256 of the file bytes).
  3. Near duplicates (64-bit difference hash, dHash): robust to resizing and
     JPEG re-compression, not to strong crops or rotations. For every ISIC
     image, the closest HAM10000 image and its Hamming distance are recorded.

Pairs at distance <= REVIEW_DISTANCE are written to a CSV and to contact sheets
for manual review (left: ISIC 2018, right: HAM10000). After the review, list
every pair judged to show the same lesion in
    experiments/external/isic2018/excluded_images.csv   (column: image_id)
The file must exist (it may contain only the header) before the evaluation
script will run. The primary analysis uses all 1,512 official test images;
the excluded images define a sensitivity analysis.

Run:
    python -m src.data.check_isic2018_overlap
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src import config
from src.data.datasets import build_image_index
from src.data.training_utils import CLASSES

ISIC_DIR = config.ROOT / "data" / "external" / "isic2018"
IMAGE_DIR = ISIC_DIR / "ISIC2018_Task3_Test_Input"
GROUND_TRUTH = (
    ISIC_DIR / "ISIC2018_Task3_Test_GroundTruth" / "ISIC2018_Task3_Test_GroundTruth.csv"
)
OUTPUT_DIR = config.ROOT / "experiments" / "external" / "isic2018"
EXPECTED_ISIC_IMAGES = 1512
EXPECTED_HAM_IMAGES = 10015
REVIEW_DISTANCE = 10
SHEET_PAIRS = 12
THUMB = 220


def load_ground_truth() -> pd.DataFrame:
    """Official one-hot labels -> one row per image with a lower-case class."""
    table = pd.read_csv(GROUND_TRUTH)
    columns = [c.upper() for c in CLASSES]
    if set(table.columns) != {"image", *columns}:
        raise ValueError(f"Unexpected ground-truth columns: {list(table.columns)}")
    onehot = table[columns].to_numpy()
    if not np.all(onehot.sum(axis=1) == 1):
        raise ValueError("Each image must have exactly one label.")
    return pd.DataFrame(
        {
            "image_id": table["image"],
            "dx": [CLASSES[i] for i in onehot.argmax(axis=1)],
        }
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dhash(path: Path) -> int:
    """64-bit difference hash of the grey-scale image."""
    with Image.open(path) as image:
        small = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = np.asarray(small, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming_to_all(query: int, hashes: np.ndarray) -> np.ndarray:
    xor = np.bitwise_xor(hashes, np.uint64(query))
    return np.unpackbits(xor.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)


def contact_sheets(pairs: pd.DataFrame, isic_paths, ham_paths) -> list[str]:
    """Side-by-side thumbnails for manual review."""
    written = []
    for start in range(0, len(pairs), SHEET_PAIRS):
        chunk = pairs.iloc[start : start + SHEET_PAIRS]
        sheet = Image.new("RGB", (2 * THUMB + 30, len(chunk) * (THUMB + 30)), "white")
        draw = ImageDraw.Draw(sheet)
        for row, pair in enumerate(chunk.itertuples()):
            top = row * (THUMB + 30)
            for col, path in enumerate(
                (isic_paths[pair.isic_image_id], ham_paths[pair.ham_image_id])
            ):
                with Image.open(path) as image:
                    thumb = image.convert("RGB")
                    thumb.thumbnail((THUMB, THUMB))
                sheet.paste(thumb, (col * (THUMB + 30), top + 20))
            draw.text(
                (2, top + 4),
                f"{pair.isic_image_id} ({pair.isic_dx}) vs {pair.ham_image_id} "
                f"({pair.ham_dx})  d={pair.hamming_distance}",
                fill="black",
            )
        name = f"near_duplicate_review_{start // SHEET_PAIRS + 1:02d}.png"
        sheet.save(OUTPUT_DIR / name)
        written.append(name)
    return written


def main() -> None:
    if (OUTPUT_DIR / "overlap_audit.json").exists():
        raise FileExistsError(f"{OUTPUT_DIR / 'overlap_audit.json'} exists.")

    labels = load_ground_truth()
    isic_paths = {p.stem: p for p in sorted(IMAGE_DIR.glob("*.jpg"))}
    if len(isic_paths) != EXPECTED_ISIC_IMAGES or set(isic_paths) != set(
        labels["image_id"]
    ):
        raise RuntimeError(
            "ISIC images and ground truth do not match (1,512 expected)."
        )

    ham_paths = build_image_index(config.RAW_DIR)
    if len(ham_paths) != EXPECTED_HAM_IMAGES:
        raise RuntimeError(f"Expected {EXPECTED_HAM_IMAGES} HAM10000 images.")
    ham_meta = pd.read_csv(config.ROOT / "data" / "splits" / "split_manifest.csv")
    ham_dx = dict(zip(ham_meta["image_id"], ham_meta["dx"], strict=True))
    ham_split = dict(zip(ham_meta["image_id"], ham_meta["split"], strict=True))

    print("1. Image ID overlap ...")
    shared_ids = sorted(set(isic_paths) & set(ham_paths))

    print("2. Exact duplicates (SHA-256) ...")
    ham_sha = {}
    for image_id, path in ham_paths.items():
        ham_sha.setdefault(sha256(path), []).append(image_id)
    exact = [
        {"isic_image_id": i, "ham_image_ids": ham_sha[h]}
        for i, p in isic_paths.items()
        if (h := sha256(p)) in ham_sha
    ]

    print("3. Near duplicates (dHash), about 5-10 minutes ...")
    ham_ids = list(ham_paths)
    ham_hashes = np.array([dhash(ham_paths[i]) for i in ham_ids], dtype=np.uint64)
    isic_dx = dict(zip(labels["image_id"], labels["dx"], strict=True))
    rows = []
    for image_id, path in isic_paths.items():
        distances = hamming_to_all(dhash(path), ham_hashes)
        best = int(distances.argmin())
        rows.append(
            {
                "isic_image_id": image_id,
                "isic_dx": isic_dx[image_id],
                "ham_image_id": ham_ids[best],
                "ham_dx": ham_dx[ham_ids[best]],
                "ham_split": ham_split[ham_ids[best]],
                "hamming_distance": int(distances[best]),
            }
        )
    nearest = pd.DataFrame(rows).sort_values("hamming_distance")

    review = nearest[nearest["hamming_distance"] <= REVIEW_DISTANCE]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    nearest.to_csv(OUTPUT_DIR / "nearest_ham_match.csv", index=False)
    review.to_csv(OUTPUT_DIR / "near_duplicate_candidates.csv", index=False)
    sheets = contact_sheets(review, isic_paths, ham_paths)

    counts = {
        f"distance_le_{d}": int((nearest["hamming_distance"] <= d).sum())
        for d in (0, 2, 4, 6, 8, 10)
    }
    audit = {
        "isic_images": len(isic_paths),
        "ham_images": len(ham_paths),
        "isic_class_counts": labels["dx"].value_counts().to_dict(),
        "shared_image_ids": shared_ids,
        "exact_duplicates": exact,
        "near_duplicate_counts": counts,
        "review_distance": REVIEW_DISTANCE,
        "review_sheets": sheets,
        "method": "64-bit dHash (9x8 grey-scale, LANCZOS), Hamming distance",
        "next_step": "review sheets, then write excluded_images.csv (image_id)",
    }
    (OUTPUT_DIR / "overlap_audit.json").write_text(json.dumps(audit, indent=2))

    print("\n========== ISIC 2018 vs HAM10000 OVERLAP AUDIT ==========")
    print(
        f"ISIC 2018 test images: {len(isic_paths)} | HAM10000 images: {len(ham_paths)}"
    )
    print(f"Class counts: {audit['isic_class_counts']}")
    print(f"Shared image IDs:      {len(shared_ids)}")
    print(f"Exact duplicates:      {len(exact)}")
    print("Nearest HAM10000 match (dHash Hamming distance):")
    for name, n in counts.items():
        print(f"  {name:16s} {n}")
    print(f"\nCandidates for review (d <= {REVIEW_DISTANCE}): {len(review)}")
    if len(review):
        print(review.head(15).to_string(index=False))
    print(f"\nReview sheets: {sheets}")
    print(f"Saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
