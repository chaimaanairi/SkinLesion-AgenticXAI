"""Tests for the lesion-level development/test split (src/data/create_splits.py).

Uses a synthetic HAM10000-like table, so no real data is needed.
"""

import numpy as np
import pandas as pd
import pytest

from src.data.create_splits import EXPECTED_CLASSES, create_split, validate_split

CLASSES = sorted(EXPECTED_CLASSES)
# Roughly the HAM10000 class proportions (akiec, bcc, bkl, df, mel, nv, vasc)
PROBS = [0.03, 0.05, 0.11, 0.015, 0.11, 0.67, 0.015]


def fake_metadata(n_lesions: int = 1500, seed: int = 0) -> pd.DataFrame:
    """Synthetic metadata: 1-3 images per lesion, one diagnosis per lesion."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_lesions):
        dx = rng.choice(CLASSES, p=PROBS)
        for j in range(rng.integers(1, 4)):
            rows.append(
                {"image_id": f"ISIC_{i:05d}_{j}", "lesion_id": f"HAM_{i:05d}", "dx": dx}
            )
    return pd.DataFrame(rows).sort_values("image_id").reset_index(drop=True)


def test_no_lesion_in_both_partitions():
    df = fake_metadata()
    manifest = create_split(df)
    dev = set(manifest.loc[manifest["split"] == "development", "lesion_id"])
    test = set(manifest.loc[manifest["split"] == "test", "lesion_id"])
    assert not dev & test


def test_test_set_is_about_20_percent():
    manifest = create_split(fake_metadata())
    share = (manifest["split"] == "test").mean()
    assert 0.17 < share < 0.23


def test_split_is_reproducible():
    df = fake_metadata()
    assert create_split(df).equals(create_split(df))


def test_validation_passes_on_a_correct_split():
    df = fake_metadata()
    validate_split(df, create_split(df))  # raises if anything is wrong


def test_validation_detects_leakage():
    df = fake_metadata()
    manifest = create_split(df)
    # Move one image of a multi-image development lesion into the test set
    multi = manifest.groupby("lesion_id").filter(lambda g: len(g) > 1)
    lesion = multi.loc[multi["split"] == "development", "lesion_id"].iloc[0]
    row = manifest.index[manifest["lesion_id"] == lesion][0]
    manifest.loc[row, "split"] = "test"
    with pytest.raises(RuntimeError, match="leakage"):
        validate_split(df, manifest)
