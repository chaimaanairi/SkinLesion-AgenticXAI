"""Stage 1.3: lesion-level train/test split + 5-fold cross-validation.

All images of the same lesion always stay in the same split and the same fold,
so the model is never tested on a lesion it has already seen (no data leakage).
Splits are stratified by class so every fold keeps a similar class balance.

Output: data/splits/splits.csv with columns
    image_id, lesion_id, dx, label, split ("trainval" or "test"), fold (0-4, or -1 for test)

Usage (from the project root):
    python -m src.data.create_splits
"""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src import config


def make_splits(df: pd.DataFrame, n_folds: int = config.N_FOLDS,
                test_fraction: float = config.TEST_FRACTION,
                seed: int = config.SEED) -> pd.DataFrame:
    df = df.reset_index(drop=True).copy()

    # 1) Held-out test set (~20%), grouped by lesion, stratified by class
    n_test_splits = round(1 / test_fraction)  # 0.2 -> 5 splits, keep one as test
    outer = StratifiedGroupKFold(n_splits=n_test_splits, shuffle=True, random_state=seed)
    trainval_idx, test_idx = next(outer.split(df, df["label"], groups=df["lesion_id"]))

    df["split"] = "trainval"
    df.loc[test_idx, "split"] = "test"
    df["fold"] = -1

    # 2) 5 folds inside the train/val part, again grouped by lesion
    trainval = df.loc[trainval_idx]
    inner = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, val_idx) in enumerate(
        inner.split(trainval, trainval["label"], groups=trainval["lesion_id"])
    ):
        df.loc[trainval.index[val_idx], "fold"] = fold

    return df[["image_id", "lesion_id", "dx", "label", "split", "fold"]]


def check_no_leakage(splits: pd.DataFrame) -> None:
    """Raise if any lesion appears in more than one split or fold."""
    test_lesions = set(splits.loc[splits["split"] == "test", "lesion_id"])
    trainval_lesions = set(splits.loc[splits["split"] == "trainval", "lesion_id"])
    overlap = test_lesions & trainval_lesions
    assert not overlap, f"Leakage: {len(overlap)} lesions in both train/val and test"

    folds_per_lesion = splits[splits["split"] == "trainval"].groupby("lesion_id")["fold"].nunique()
    assert (folds_per_lesion == 1).all(), "Leakage: a lesion appears in several folds"


def summary(splits: pd.DataFrame) -> pd.DataFrame:
    """Class distribution (%) of the test set and each fold."""
    part = splits["split"].where(splits["split"] == "test", "fold " + splits["fold"].astype(str))
    table = pd.crosstab(part, splits["dx"], normalize="index").mul(100).round(1)
    table["n_images"] = part.value_counts()
    return table


def main():
    if not config.CLEAN_METADATA_FILE.exists():
        raise FileNotFoundError("Run `python -m src.data.prepare_dataset` first.")

    df = pd.read_csv(config.CLEAN_METADATA_FILE)
    splits = make_splits(df)
    check_no_leakage(splits)

    config.SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    splits.to_csv(config.SPLITS_FILE, index=False)

    print("No lesion leakage between test set and folds ✓")
    print("Class distribution per split (% of images):")
    print(summary(splits).to_string())
    print(f"Saved -> {config.SPLITS_FILE.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
