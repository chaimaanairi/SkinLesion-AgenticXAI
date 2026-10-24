"""Checks that the split logic never leaks a lesion across splits or folds."""

import numpy as np
import pandas as pd

from src import config
from src.data.create_splits import check_no_leakage, make_splits


def fake_metadata(n_lesions=600, seed=0):
    rng = np.random.default_rng(seed)
    probs = [0.03, 0.05, 0.11, 0.01, 0.11, 0.67, 0.02]  # roughly HAM10000-like
    rows = []
    for i in range(n_lesions):
        dx = rng.choice(config.CLASSES, p=probs)
        for j in range(rng.integers(1, 4)):  # 1-3 images per lesion
            rows.append(
                {
                    "image_id": f"IMG_{i}_{j}",
                    "lesion_id": f"LES_{i}",
                    "dx": dx,
                    "label": config.CLASS_TO_IDX[dx],
                }
            )
    return pd.DataFrame(rows)


def test_no_leakage_and_sizes():
    df = fake_metadata()
    splits = make_splits(df)
    check_no_leakage(splits)

    test_share = (splits["split"] == "test").mean()
    assert 0.15 < test_share < 0.25
    assert sorted(splits.loc[splits["split"] == "trainval", "fold"].unique()) == [
        0,
        1,
        2,
        3,
        4,
    ]
    assert (splits.loc[splits["split"] == "test", "fold"] == -1).all()


def test_splits_are_reproducible():
    df = fake_metadata()
    assert make_splits(df).equals(make_splits(df))
