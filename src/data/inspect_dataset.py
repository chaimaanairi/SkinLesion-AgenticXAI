"""Inspect HAM10000 metadata and generate reproducible audit reports.

Phase 1 - Task 2: Dataset inspection.

Run from the project root:
    python -m src.data.inspect_dataset
"""

import pandas as pd

from src import config

EXPECTED_CLASSES = {
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
}

REQUIRED_COLUMNS = {
    "lesion_id",
    "image_id",
    "dx",
    "dx_type",
    "age",
    "sex",
    "localization",
}

CRITICAL_COLUMNS = ("image_id", "lesion_id", "dx")


def main() -> None:
    """Inspect original HAM10000 metadata without modifying it."""

    metadata_path = config.RAW_DIR / "HAM10000_metadata.csv"
    output_dir = config.ROOT / "docs" / "data_audit"

    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    df = pd.read_csv(metadata_path)

    print("\n========== HAM10000 DATASET INSPECTION ==========")

    # 1. Dataset dimensions and schema
    print("\n[1] DATASET DIMENSIONS")

    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Column names: {df.columns.tolist()}")

    missing_columns = REQUIRED_COLUMNS - set(df.columns)

    if missing_columns:
        raise ValueError(f"Required columns missing: {sorted(missing_columns)}")

    if df.empty:
        raise ValueError("The metadata dataset is empty.")

    # 2. Diagnostic classes
    print("\n[2] DIAGNOSTIC CLASSES")

    class_counts = df["dx"].value_counts(dropna=False)
    print(class_counts.to_string())

    actual_classes = set(df["dx"].dropna().unique())

    unexpected_classes = actual_classes - EXPECTED_CLASSES
    absent_classes = EXPECTED_CLASSES - actual_classes

    class_report = (
        df["dx"]
        .value_counts(dropna=False)
        .rename_axis("diagnosis")
        .reset_index(name="image_count")
    )

    class_report["percentage"] = (class_report["image_count"] / len(df) * 100).round(2)

    print(f"\nExpected classes: {len(EXPECTED_CLASSES)}")
    print(f"Observed classes: {len(actual_classes)}")

    # 3. Missing metadata
    print("\n[3] MISSING VALUES")

    missing_report = pd.DataFrame(
        {
            "missing_nan": df.isna().sum(),
            "value_unknown": df.apply(
                lambda s: s.astype("string").str.strip().str.lower().eq("unknown").sum()
            ),
        }
    )

    missing_report["total_missing"] = (
        missing_report["missing_nan"] + missing_report["value_unknown"]
    )

    missing_report["missing_percentage"] = (
        missing_report["total_missing"] / len(df) * 100
    ).round(2)

    print(missing_report.to_string())

    # Critical fields required for lesion-level splitting
    critical_problems = {}

    for column in CRITICAL_COLUMNS:
        missing_count = int(missing_report.loc[column, "total_missing"])

        if missing_count > 0:
            critical_problems[column] = missing_count

    # Flag unusual ages without assuming they are errors
    age_numeric = pd.to_numeric(df["age"], errors="coerce")
    age_zero_count = int(age_numeric.eq(0).sum())
    age_invalid_count = int((df["age"].notna() & age_numeric.isna()).sum())

    print(f"\nImages with age = 0: {age_zero_count}")
    print(f"Non-numeric age values: {age_invalid_count}")

    # 4. Lesion-level analysis
    print("\n[4] LESION ID ANALYSIS")

    lesion_counts = df.groupby("lesion_id").size()

    unique_lesions = df["lesion_id"].nunique()
    unique_images = df["image_id"].nunique()

    multi_image_lesions = lesion_counts[lesion_counts > 1]

    print(f"Unique lesions: {unique_lesions}")
    print(f"Unique images: {unique_images}")

    print(
        "Lesions with multiple images:",
        len(multi_image_lesions),
    )

    print(
        "Images belonging to multi-image lesions:",
        int(multi_image_lesions.sum()),
    )

    print(
        "Percentage of images in multi-image lesions:",
        round(multi_image_lesions.sum() / len(df) * 100, 2),
    )

    if not lesion_counts.empty:
        print(
            "Maximum images per lesion:",
            int(lesion_counts.max()),
        )

        print("\nImages per lesion statistics:")
        print(lesion_counts.describe().to_string())

    # 5. Duplicate image identifiers
    print("\n[5] DUPLICATE IMAGE IDS")

    duplicate_ids = int(df["image_id"].duplicated().sum())

    print(f"Duplicate image IDs: {duplicate_ids}")

    duplicate_records = df[df["image_id"].duplicated(keep=False)].copy()

    # 6. Diagnosis consistency
    print("\n[6] DIAGNOSIS CONSISTENCY")

    diagnosis_per_lesion = df.groupby("lesion_id")["dx"].nunique(dropna=False)

    inconsistent_lesions = diagnosis_per_lesion[diagnosis_per_lesion > 1]

    print(
        "Lesions with conflicting diagnoses:",
        len(inconsistent_lesions),
    )

    # 7. Diagnosis confirmation methods
    print("\n[7] DIAGNOSIS CONFIRMATION TYPES")

    print(df["dx_type"].value_counts(dropna=False).to_string())

    # 8. Additional metadata
    print("\n[8] SEX DISTRIBUTION")

    print(df["sex"].value_counts(dropna=False).to_string())

    print("\n[9] AGE STATISTICS")
    print(age_numeric.describe().to_string())

    print("\n[10] LOCALIZATION")

    print(df["localization"].value_counts(dropna=False).to_string())

    # 9. Save reports before final validation
    print("\n[11] SAVING AUDIT REPORTS")

    output_dir.mkdir(parents=True, exist_ok=True)

    class_report.to_csv(
        output_dir / "class_distribution.csv",
        index=False,
    )

    missing_report.to_csv(
        output_dir / "missing_values.csv",
        index_label="column",
    )

    lesion_counts.rename("image_count").to_csv(
        output_dir / "lesion_image_counts.csv",
        header=True,
    )

    inconsistent_lesions.rename("diagnosis_count").to_csv(
        output_dir / "inconsistent_lesions.csv",
        header=True,
    )

    duplicate_records.to_csv(
        output_dir / "duplicate_image_ids.csv",
        index=False,
    )

    # 10. Final audit summary
    print("\n========== AUDIT SUMMARY ==========")

    print(f"Total images: {len(df)}")
    print(f"Unique lesions: {df['lesion_id'].nunique()}")
    print(f"Multi-image lesions: {len(multi_image_lesions)}")
    print(
        "Images belonging to multi-image lesions:",
        int(multi_image_lesions.sum()),
    )
    print(f"Diagnostic classes: {len(actual_classes)}")
    print(f"Duplicate image IDs: {duplicate_ids}")
    print(f"Conflicting lesion labels: {len(inconsistent_lesions)}")
    print(f"Reports saved to: {output_dir.resolve()}")

    # 11. Final validation
    problems = []

    if len(df) != 10015:
        problems.append(f"Expected 10015 metadata rows, found {len(df)}")

    if unexpected_classes or absent_classes:
        problems.append(
            "Diagnostic class mismatch: "
            f"unexpected={sorted(unexpected_classes)}, "
            f"absent={sorted(absent_classes)}"
        )

    for column, count in critical_problems.items():
        problems.append(f"Critical column '{column}' has {count} unavailable values")

    if duplicate_ids > 0:
        problems.append(f"Found {duplicate_ids} duplicate image IDs")

    if len(inconsistent_lesions) > 0:
        problems.append(
            f"Found {len(inconsistent_lesions)} lesions with conflicting diagnoses"
        )

    if problems:
        print("\n========== AUDIT FAILED ==========")

        for problem in problems:
            print(f"- {problem}")

        raise RuntimeError(
            "HAM10000 metadata audit failed. "
            "Review the generated reports before splitting."
        )

    print("\n========== INSPECTION COMPLETE ==========")
    print("HAM10000 metadata validation passed!")


if __name__ == "__main__":
    main()
