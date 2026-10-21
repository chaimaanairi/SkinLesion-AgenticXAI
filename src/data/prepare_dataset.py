"""Stage 1.1-1.2: load and clean HAM10000 metadata (same cleaning steps as the IEEE paper).

Usage (from the project root):
    python -m src.data.prepare_dataset
"""
import pandas as pd

from src import config


def find_image_paths(image_ids):
    """Map each image_id to its file path (images are spread over two folders)."""
    lookup = {}
    for folder in config.IMAGE_DIRS:
        if folder.exists():
            for path in folder.glob("*.jpg"):
                lookup[path.stem] = str(path.relative_to(config.ROOT))
    return image_ids.map(lookup)


def clean_metadata(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]  # standardize column names

    # Remove exact duplicate rows (one row per image)
    df = df.drop_duplicates(subset="image_id").reset_index(drop=True)

    # Missing ages -> median (as in the paper)
    df["age"] = df["age"].fillna(df["age"].median())

    # Normalize text columns
    for col in ["dx", "dx_type", "sex", "localization"]:
        df[col] = df[col].astype(str).str.strip().str.lower()

    # Labels
    unknown = set(df["dx"]) - set(config.CLASSES)
    if unknown:
        raise ValueError(f"Unexpected classes in metadata: {unknown}")
    df["label"] = df["dx"].map(config.CLASS_TO_IDX)
    df["class_name"] = df["dx"].map(config.CLASS_NAMES)

    # Lesion-level grouping check: every lesion must have exactly one diagnosis
    dx_per_lesion = df.groupby("lesion_id")["dx"].nunique()
    conflicts = dx_per_lesion[dx_per_lesion > 1]
    if len(conflicts):
        raise ValueError(f"{len(conflicts)} lesions have more than one diagnosis")

    return df


def main():
    if not config.METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata not found at {config.METADATA_FILE}.\n"
            "Download HAM10000 and place it in data/raw/ (see README)."
        )

    df = clean_metadata(pd.read_csv(config.METADATA_FILE))
    df["image_path"] = find_image_paths(df["image_id"])

    missing = df["image_path"].isna().sum()
    if missing:
        print(f"WARNING: {missing} images listed in metadata were not found on disk")

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.CLEAN_METADATA_FILE, index=False)

    print(f"Images: {len(df)} | Lesions: {df['lesion_id'].nunique()}")
    print("Class distribution (images):")
    print(df["dx"].value_counts().to_string())
    print(f"Saved -> {config.CLEAN_METADATA_FILE.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
