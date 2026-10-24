"""Create five lesion-level cross-validation folds inside the development set.

Phase 1 - Task 5.

Method:
    StratifiedGroupKFold with 5 folds on data/splits/development.csv
    Groups = lesion_id, stratified by dx, random seed = 42
    Each development image gets exactly one fold (0-4).
    In fold k, images with fold == k are validation, all others are training.

The held-out test set (data/splits/test.csv) is never used here.

Run:
    python -m src.data.create_cv_folds

Raw dataset files are never modified.
"""

import json
from datetime import UTC, datetime

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src import config

EXPECTED_CLASSES = {"akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"}

RANDOM_SEED = 42
N_FOLDS = 5

SPLITS_DIR = config.ROOT / "data" / "splits"


def load_development() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the development and test manifests created in Task 4."""
    development_path = SPLITS_DIR / "development.csv"
    test_path = SPLITS_DIR / "test.csv"

    for path in (development_path, test_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"{path} not found. Run `python -m src.data.create_splits` first."
            )

    development = pd.read_csv(development_path)
    test = pd.read_csv(test_path)

    if set(development["split"]) != {"development"}:
        raise ValueError("development.csv contains non-development rows.")

    # Stable ordering makes the folds reproducible.
    return development.sort_values("image_id").reset_index(drop=True), test


def create_folds(development: pd.DataFrame) -> pd.DataFrame:
    """Assign every development image (and its whole lesion) to one fold."""
    development = development.reset_index(drop=True)

    splitter = StratifiedGroupKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    folds = development[["image_id", "lesion_id", "dx"]].copy()
    folds["fold"] = -1

    for fold, (_, validation_idx) in enumerate(
        splitter.split(
            X=development["image_id"],
            y=development["dx"],
            groups=development["lesion_id"],
        )
    ):
        folds.loc[validation_idx, "fold"] = fold

    return folds


def validate_folds(
    development: pd.DataFrame,
    folds: pd.DataFrame,
    test: pd.DataFrame,
) -> None:
    """Fail if coverage, fold membership, classes, or leakage are invalid."""
    if len(folds) != len(development):
        raise RuntimeError("Fold manifest has an incorrect row count.")

    if set(folds["image_id"]) != set(development["image_id"]):
        raise RuntimeError("Fold manifest does not cover all development images.")

    if set(folds["fold"]) != set(range(N_FOLDS)):
        raise RuntimeError(
            f"Expected folds 0-{N_FOLDS - 1}, found {sorted(set(folds['fold']))}."
        )

    # Each lesion must belong to exactly one fold.
    folds_per_lesion = folds.groupby("lesion_id")["fold"].nunique()
    if (folds_per_lesion != 1).any():
        raise RuntimeError(
            f"Lesion-level leakage: {(folds_per_lesion != 1).sum()} lesions "
            "appear in more than one fold."
        )

    # No test lesion may appear anywhere in the cross-validation data.
    test_overlap = set(folds["lesion_id"]) & set(test["lesion_id"])
    if test_overlap:
        raise RuntimeError(
            f"Test-set leakage: {len(test_overlap)} test lesions found in the folds."
        )

    # Every validation fold must contain every class.
    for fold in range(N_FOLDS):
        present = set(folds.loc[folds["fold"] == fold, "dx"])
        if present != EXPECTED_CLASSES:
            raise RuntimeError(
                f"Fold {fold} is missing classes: {sorted(EXPECTED_CLASSES - present)}"
            )

    print("Fold validation passed: every lesion in exactly one fold, no test lesions.")


def main() -> None:
    """Create, validate and save the cross-validation fold manifest."""
    print("\n========== HAM10000 CROSS-VALIDATION FOLDS ==========")

    development, test = load_development()
    folds = create_folds(development)

    validate_folds(development, folds, test)

    folds = folds.sort_values("image_id")
    folds.to_csv(SPLITS_DIR / "cv_folds.csv", index=False)

    counts = (
        pd.crosstab(folds["fold"], folds["dx"])
        .reindex(columns=sorted(EXPECTED_CLASSES))
        .rename_axis(index="fold", columns=None)
    )
    counts["images"] = counts.sum(axis=1)
    counts["lesions"] = folds.groupby("fold")["lesion_id"].nunique()

    percentages = (
        pd.crosstab(folds["fold"], folds["dx"], normalize="index")
        .mul(100)
        .round(1)
        .reindex(columns=sorted(EXPECTED_CLASSES))
        .rename_axis(index="fold", columns=None)
    )

    summary = {
        "dataset": "HAM10000",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source": "data/splits/development.csv",
        "method": "StratifiedGroupKFold",
        "group_column": "lesion_id",
        "stratification_column": "dx",
        "random_seed": RANDOM_SEED,
        "n_folds": N_FOLDS,
        "development_images": len(folds),
        "development_lesions": int(folds["lesion_id"].nunique()),
        "folds": {
            str(fold): {
                "validation_images": int(counts.loc[fold, "images"]),
                "validation_lesions": int(counts.loc[fold, "lesions"]),
                "training_images": int(len(folds) - counts.loc[fold, "images"]),
                "class_counts": {
                    dx: int(counts.loc[fold, dx]) for dx in sorted(EXPECTED_CLASSES)
                },
            }
            for fold in range(N_FOLDS)
        },
        "lesions_in_multiple_folds": 0,
        "test_lesions_in_folds": 0,
    }

    with (SPLITS_DIR / "cv_folds_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\n========== FOLD RESULTS ==========")
    print(f"Development images: {len(folds)}")
    print(f"Development lesions: {folds['lesion_id'].nunique()}")
    print("\nValidation images per fold (class counts):")
    print(counts.to_string())
    print("\nClass percentages per fold:")
    print(percentages.to_string())

    print("\nLesions in more than one fold: 0")
    print("Test lesions in the folds: 0")
    print(f"Saved: {(SPLITS_DIR / 'cv_folds.csv').relative_to(config.ROOT)}")
    print(f"Saved: {(SPLITS_DIR / 'cv_folds_summary.json').relative_to(config.ROOT)}")
    print("\nCross-validation folds completed successfully!")


if __name__ == "__main__":
    main()
