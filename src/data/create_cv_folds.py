"""Create five group-aware CV folds from HAM10000 development data.

Phase 1 - Task 5.

Run:
    python -m src.data.create_cv_folds

The held-out test set is never used to create the folds.
Raw images and the original split manifests are never modified.
"""

import json
from datetime import UTC, datetime

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src import config

N_FOLDS = 5
RANDOM_SEED = 42
EXPECTED_DEVELOPMENT_IMAGES = 8011
EXPECTED_TEST_IMAGES = 2004
EXPECTED_CLASSES = {
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
}

COLUMNS = ["image_id", "lesion_id", "dx"]
CV_COLUMNS = [*COLUMNS, "cv_fold"]


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate the frozen development/test manifests."""
    split_dir = config.ROOT / "data" / "splits"
    development_path = split_dir / "development.csv"
    test_path = split_dir / "test.csv"

    development = pd.read_csv(development_path)
    test = pd.read_csv(test_path)

    for name, df, expected_size in (
        ("development", development, EXPECTED_DEVELOPMENT_IMAGES),
        ("test", test, EXPECTED_TEST_IMAGES),
    ):
        missing = set(COLUMNS) - set(df.columns)

        if missing:
            raise ValueError(f"{name}: missing columns {sorted(missing)}")

        if len(df) != expected_size:
            raise ValueError(
                f"{name}: expected {expected_size} images, found {len(df)}"
            )

        if df[COLUMNS].isna().any().any():
            raise ValueError(f"{name}: missing critical values")

        for column in COLUMNS:
            values = df[column].astype("string").str.strip().str.lower()

            if values.isin(["", "unknown"]).any():
                raise ValueError(f"{name}: invalid values in {column}")

        if df["image_id"].duplicated().any():
            raise ValueError(f"{name}: duplicate image IDs")

        if set(df["dx"]) != EXPECTED_CLASSES:
            raise ValueError(f"{name}: expected all seven diagnostic classes")

        if "split" in df.columns:
            if set(df["split"]) != {name}:
                raise ValueError(f"{name}: unexpected split labels")

        conflicts = df.groupby("lesion_id")["dx"].nunique()

        if (conflicts > 1).any():
            raise ValueError(f"{name}: conflicting diagnoses within lesions")

    if set(development["image_id"]) & set(test["image_id"]):
        raise RuntimeError("Data leakage: development and test share image IDs")

    if set(development["lesion_id"]) & set(test["lesion_id"]):
        raise RuntimeError("Data leakage: development and test share lesion IDs")

    # Sorting gives deterministic positional indices.
    development = development[COLUMNS].sort_values("image_id").reset_index(drop=True)

    test = test[COLUMNS].sort_values("image_id").reset_index(drop=True)

    return development, test


def create_cv_manifest(development: pd.DataFrame) -> pd.DataFrame:
    """Assign each development lesion to exactly one validation fold."""
    development = development.reset_index(drop=True)

    splitter = StratifiedGroupKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    manifest = development[COLUMNS].copy()
    manifest["cv_fold"] = -1

    for fold, (_, validation_idx) in enumerate(
        splitter.split(
            X=development["image_id"],
            y=development["dx"],
            groups=development["lesion_id"],
        )
    ):
        manifest.loc[validation_idx, "cv_fold"] = fold

    return manifest[CV_COLUMNS]


def validate_cv(
    development: pd.DataFrame,
    test: pd.DataFrame,
    manifest: pd.DataFrame,
) -> None:
    """Verify complete coverage and absence of group leakage."""
    if len(manifest) != len(development):
        raise RuntimeError("CV manifest has an incorrect row count")

    if manifest["image_id"].duplicated().any():
        raise RuntimeError("Duplicate images in CV manifest")

    if set(manifest["image_id"]) != set(development["image_id"]):
        raise RuntimeError("CV does not cover every development image")

    if set(manifest["cv_fold"]) != set(range(N_FOLDS)):
        raise RuntimeError("Invalid or missing CV fold assignments")

    if set(manifest["image_id"]) & set(test["image_id"]):
        raise RuntimeError("Test image leakage into CV")

    if set(manifest["lesion_id"]) & set(test["lesion_id"]):
        raise RuntimeError("Test lesion leakage into CV")

    # Validate manifest records against the frozen development input.
    original = development.set_index("image_id")[["lesion_id", "dx"]]
    assigned = manifest.set_index("image_id")[["lesion_id", "dx"]]

    if not original.sort_index().equals(assigned.sort_index()):
        raise RuntimeError("CV manifest modified lesion IDs or labels")

    # All images of a lesion must have one validation fold.
    folds_per_lesion = manifest.groupby("lesion_id")["cv_fold"].nunique()

    if (folds_per_lesion != 1).any():
        raise RuntimeError("Lesion leakage across CV folds")

    for fold in range(N_FOLDS):
        training = manifest[manifest["cv_fold"] != fold]
        validation = manifest[manifest["cv_fold"] == fold]

        if training.empty or validation.empty:
            raise RuntimeError(f"Fold {fold}: empty partition")

        overlapping_lesions = set(training["lesion_id"]) & set(validation["lesion_id"])

        if overlapping_lesions:
            raise RuntimeError(f"Fold {fold}: lesion leakage detected")

        if set(training["dx"]) != EXPECTED_CLASSES:
            raise RuntimeError(f"Fold {fold}: training is missing diagnostic classes")

        if set(validation["dx"]) != EXPECTED_CLASSES:
            raise RuntimeError(f"Fold {fold}: validation is missing diagnostic classes")

    print("All five CV folds passed integrity checks.")


def main() -> None:
    """Generate and save the five CV fold manifests."""
    print("\n========== HAM10000 FIVE-FOLD CV ==========")

    development, test = load_splits()
    manifest = create_cv_manifest(development)

    # Validate every fold before writing any output.
    validate_cv(development, test, manifest)

    output_dir = config.ROOT / "data" / "splits" / "cv"
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "cv_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    fold_summaries = []

    print("\n========== FOLD SUMMARY ==========")

    for fold in range(N_FOLDS):
        training = manifest[manifest["cv_fold"] != fold].copy()
        validation = manifest[manifest["cv_fold"] == fold].copy()

        training.to_csv(
            output_dir / f"fold_{fold}_train.csv",
            index=False,
        )
        validation.to_csv(
            output_dir / f"fold_{fold}_val.csv",
            index=False,
        )

        summary = {
            "fold": fold,
            "training_images": len(training),
            "validation_images": len(validation),
            "training_lesions": int(training["lesion_id"].nunique()),
            "validation_lesions": int(validation["lesion_id"].nunique()),
            "validation_percentage": round(100 * len(validation) / len(development), 2),
            "validation_class_counts": {
                diagnosis: int((validation["dx"] == diagnosis).sum())
                for diagnosis in sorted(EXPECTED_CLASSES)
            },
            "shared_lesions": 0,
        }

        fold_summaries.append(summary)

        print(
            f"Fold {fold}: "
            f"train={len(training)}, "
            f"validation={len(validation)}, "
            f"validation_share="
            f"{summary['validation_percentage']}%"
        )

    full_summary = {
        "dataset": "HAM10000",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "method": "StratifiedGroupKFold",
        "random_seed": RANDOM_SEED,
        "n_folds": N_FOLDS,
        "group_column": "lesion_id",
        "stratification_column": "dx",
        "source": "data/splits/development.csv",
        "development_images": len(development),
        "held_out_test_images_excluded": len(test),
        "folds": fold_summaries,
    }

    with (output_dir / "cv_summary.json").open("w", encoding="utf-8") as file:
        json.dump(full_summary, file, indent=2)

    print("\n========== FINAL VALIDATION ==========")
    print(f"Development images assigned: {len(manifest)}")
    print(f"Unique validation folds: {N_FOLDS}")
    print(f"Held-out test images excluded: {len(test)}")
    print("Shared lesions within training/validation: 0")
    print("Every development image validates exactly once.")
    print(f"\nReports saved to: {output_dir}")
    print("\nHAM10000 CV fold generation passed!")


if __name__ == "__main__":
    main()
