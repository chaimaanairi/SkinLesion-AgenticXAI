"""Tests for the cross-validation folds (src/data/create_cv_folds.py).

Uses the same synthetic HAM10000-like table as tests/test_splits.py.
"""

import pytest

from src.data.create_cv_folds import N_FOLDS, create_cv_manifest, validate_cv
from src.data.create_splits import create_split
from tests.test_splits import fake_metadata

COLUMNS = ["image_id", "lesion_id", "dx"]


def development_and_test():
    manifest = create_split(fake_metadata())
    development = (
        manifest.loc[manifest["split"] == "development", COLUMNS]
        .sort_values("image_id")
        .reset_index(drop=True)
    )
    test = manifest.loc[manifest["split"] == "test", COLUMNS].reset_index(drop=True)
    return development, test


def test_every_image_gets_one_fold():
    development, _ = development_and_test()
    cv = create_cv_manifest(development)
    assert len(cv) == len(development)
    assert set(cv["cv_fold"]) == set(range(N_FOLDS))


def test_no_lesion_in_two_folds():
    development, _ = development_and_test()
    cv = create_cv_manifest(development)
    assert (cv.groupby("lesion_id")["cv_fold"].nunique() == 1).all()


def test_folds_are_balanced_in_size():
    development, _ = development_and_test()
    shares = create_cv_manifest(development)["cv_fold"].value_counts(normalize=True)
    assert shares.between(0.16, 0.24).all()


def test_folds_are_reproducible():
    development, _ = development_and_test()
    assert create_cv_manifest(development).equals(create_cv_manifest(development))


def test_validation_passes_on_correct_folds():
    development, test = development_and_test()
    validate_cv(development, test, create_cv_manifest(development))


def test_validation_detects_lesion_in_two_folds():
    development, test = development_and_test()
    cv = create_cv_manifest(development)
    multi = cv.groupby("lesion_id").filter(lambda g: len(g) > 1)
    row = multi.index[0]
    cv.loc[row, "cv_fold"] = (cv.loc[row, "cv_fold"] + 1) % N_FOLDS
    with pytest.raises(RuntimeError, match="leakage"):
        validate_cv(development, test, cv)


def test_validation_detects_test_lesion_in_folds():
    development, test = development_and_test()
    cv = create_cv_manifest(development)
    cv.loc[0, "lesion_id"] = test.loc[0, "lesion_id"]
    with pytest.raises(RuntimeError, match="Test lesion leakage"):
        validate_cv(development, test, cv)


def test_validation_detects_changed_label():
    development, test = development_and_test()
    cv = create_cv_manifest(development)
    cv.loc[0, "dx"] = "mel" if cv.loc[0, "dx"] != "mel" else "nv"
    with pytest.raises(RuntimeError, match="modified"):
        validate_cv(development, test, cv)
