"""Create a reproducible lesion-level development/test split for HAM10000.

Phase 1 - Task 4.

Method:
    StratifiedGroupKFold with 5 folds
    Fold 0 is the held-out test set
    Random seed = 42

Run:
    python -m src.data.create_splits

Raw dataset files are never modified.
"""

import json
from datetime import UTC, datetime

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src import config

EXPECTED_IMAGES = 10015
EXPECTED_CLASSES = {
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
}

RANDOM_SEED = 42
N_SPLITS = 5
TEST_FOLD = 0


def load_metadata() -> pd.DataFrame:
    """Load and validate HAM10000 metadata."""
    path = config.RAW_DIR / "HAM10000_metadata.csv"

    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = {"image_id", "lesion_id", "dx"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if len(df) != EXPECTED_IMAGES:
        raise ValueError(f"Expected {EXPECTED_IMAGES} images, found {len(df)}")

    if df[list(required)].isna().any().any():
        raise ValueError("Missing critical metadata values.")

    for column in ("image_id", "lesion_id", "dx"):
        values = df[column].astype("string").str.strip().str.lower()

        if values.isin(["", "unknown"]).any():
            raise ValueError(f"Invalid values in {column}")

    if df["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs found.")

    if set(df["dx"]) != EXPECTED_CLASSES:
        raise ValueError("Unexpected diagnostic classes.")

    diagnoses = df.groupby("lesion_id")["dx"].nunique()

    if (diagnoses > 1).any():
        raise ValueError("Some lesions have conflicting diagnoses.")

    return df.sort_values("image_id").reset_index(drop=True)


def create_split(df: pd.DataFrame) -> pd.DataFrame:
    """Assign each complete lesion to development or test."""
    df = df.reset_index(drop=True)

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    folds = list(
        splitter.split(
            X=df["image_id"],
            y=df["dx"],
            groups=df["lesion_id"],
        )
    )

    development_idx, test_idx = folds[TEST_FOLD]

    manifest = df[["image_id", "lesion_id", "dx"]].copy()
    manifest["split"] = ""

    manifest.loc[development_idx, "split"] = "development"
    manifest.loc[test_idx, "split"] = "test"

    return manifest


def validate_split(
    metadata: pd.DataFrame,
    manifest: pd.DataFrame,
) -> None:
    """Check dataset coverage, classes, and lesion-level leakage."""
    if len(manifest) != len(metadata):
        raise RuntimeError("Incorrect split size.")

    if manifest["image_id"].duplicated().any():
        raise RuntimeError("Duplicate image IDs.")

    if set(manifest["image_id"]) != set(metadata["image_id"]):
        raise RuntimeError("Some images are missing from the split.")

    if set(manifest["split"]) != {"development", "test"}:
        raise RuntimeError("Invalid split assignments.")

    development = manifest[manifest["split"] == "development"]
    test = manifest[manifest["split"] == "test"]

    shared_lesions = set(development["lesion_id"]) & set(test["lesion_id"])

    if shared_lesions:
        raise RuntimeError(f"Data leakage: {len(shared_lesions)} shared lesion IDs.")

    for name, subset in (
        ("development", development),
        ("test", test),
    ):
        if set(subset["dx"]) != EXPECTED_CLASSES:
            raise RuntimeError(f"Missing diagnostic classes in {name}.")

    print("Split validation passed: zero shared lesion IDs.")


def main() -> None:
    """Create and save the fixed HAM10000 split."""
    print("\n========== HAM10000 DATA SPLITTING ==========")

    metadata = load_metadata()
    manifest = create_split(metadata)

    validate_split(metadata, manifest)

    development = manifest[manifest["split"] == "development"].copy()

    test = manifest[manifest["split"] == "test"].copy()

    output_dir = config.ROOT / "data" / "splits"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save metadata manifests, not image copies.
    development.to_csv(
        output_dir / "development.csv",
        index=False,
    )
    test.to_csv(
        output_dir / "test.csv",
        index=False,
    )
    manifest.to_csv(
        output_dir / "split_manifest.csv",
        index=False,
    )

    summary = {
        "dataset": "HAM10000",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "method": "StratifiedGroupKFold",
        "random_seed": RANDOM_SEED,
        "n_splits": N_SPLITS,
        "test_fold": TEST_FOLD,
        "total_images": len(manifest),
        "total_lesions": int(manifest["lesion_id"].nunique()),
        "development_images": len(development),
        "test_images": len(test),
        "development_percentage": round(100 * len(development) / len(manifest), 2),
        "test_percentage": round(100 * len(test) / len(manifest), 2),
        "shared_lesion_ids": 0,
    }

    with (output_dir / "split_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    comparison = (
        pd.DataFrame(
            {
                "development": development["dx"].value_counts(),
                "test": test["dx"].value_counts(),
            }
        )
        .fillna(0)
        .astype(int)
    )

    print("\n========== SPLIT RESULTS ==========")
    print(f"Total images: {len(manifest)}")
    print(f"Total lesions: {manifest['lesion_id'].nunique()}")
    print(
        f"Development: {len(development)} images ({summary['development_percentage']}%)"
    )
    print(f"Test: {len(test)} images ({summary['test_percentage']}%)")

    print("\nClass distribution:")
    print(comparison.to_string())

    print("\nShared lesion IDs: 0")
    print(f"Reports saved to: {output_dir}")
    print("\nHAM10000 splitting completed successfully!")


if __name__ == "__main__":
    main()
