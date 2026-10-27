"""Analyze agreement and error overlap between final Xception and ViT models.

Phase 2, Task 7.

Uses saved held-out test predictions only. No training, inference,
calibration fitting, threshold tuning, or ensemble selection occurs.

Outputs:
    experiments/test/agreement/agreement_cases.csv
    experiments/test/agreement/agreement_summary.json

Run:
    python -m src.evaluation.model_agreement
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src import config
from src.data.training_utils import CLASSES

TEST_DIR = config.ROOT / "experiments" / "test"
OUTPUT_DIR = TEST_DIR / "agreement"
EXPECTED_TEST_IMAGES = 2004
MELANOMA = "mel"


def load_predictions(model: str) -> pd.DataFrame:
    """Load and validate the final model's saved test predictions."""
    path = TEST_DIR / model / "test_predictions.csv"

    if not path.is_file():
        raise FileNotFoundError(f"Missing test predictions: {path}")

    frame = pd.read_csv(path)

    required = {"image_id", "true", "pred_argmax"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{model}: missing columns {sorted(missing)}")

    if len(frame) != EXPECTED_TEST_IMAGES:
        raise ValueError(
            f"{model}: expected {EXPECTED_TEST_IMAGES} rows, found {len(frame)}"
        )

    if frame["image_id"].isna().any() or not frame["image_id"].is_unique:
        raise ValueError(f"{model}: invalid or duplicate image IDs")

    if frame[["true", "pred_argmax"]].isna().any().any():
        raise ValueError(f"{model}: missing diagnostic labels")

    for column in ("true", "pred_argmax"):
        unknown = set(frame[column]) - set(CLASSES)
        if unknown:
            raise ValueError(f"{model}: unknown labels in {column}: {sorted(unknown)}")

    return frame[["image_id", "true", "pred_argmax"]].rename(
        columns={"pred_argmax": f"pred_{model}"}
    )


def build_agreement_table() -> pd.DataFrame:
    """Align predictions and classify each image by error overlap."""
    xception = load_predictions("xception")
    vit = load_predictions("vit")

    merged = xception.merge(
        vit,
        on="image_id",
        how="outer",
        suffixes=("_xception", "_vit"),
        validate="one_to_one",
        indicator=True,
    )

    if not merged["_merge"].eq("both").all():
        raise RuntimeError("Xception and ViT test predictions cover different images.")

    if not merged["true_xception"].equals(merged["true_vit"]):
        raise RuntimeError("Ground-truth labels differ between Xception and ViT.")

    merged = merged.drop(columns=["_merge", "true_vit"]).rename(
        columns={"true_xception": "true"}
    )

    merged["xception_correct"] = merged["pred_xception"] == merged["true"]
    merged["vit_correct"] = merged["pred_vit"] == merged["true"]
    merged["models_agree"] = merged["pred_xception"] == merged["pred_vit"]

    both_correct = merged["xception_correct"] & merged["vit_correct"]
    xception_only = merged["xception_correct"] & ~merged["vit_correct"]
    vit_only = ~merged["xception_correct"] & merged["vit_correct"]

    merged["error_category"] = np.select(
        [both_correct, xception_only, vit_only],
        [
            "both_correct",
            "xception_only_correct",
            "vit_only_correct",
        ],
        default="both_wrong",
    )

    merged["is_melanoma"] = merged["true"].eq(MELANOMA)
    merged["xception_detected_mel"] = merged["is_melanoma"] & merged[
        "pred_xception"
    ].eq(MELANOMA)
    merged["vit_detected_mel"] = merged["is_melanoma"] & merged["pred_vit"].eq(MELANOMA)

    return merged.sort_values("image_id").reset_index(drop=True)


def summarize_agreement(frame: pd.DataFrame) -> dict:
    """Calculate prediction agreement and overlapping classification errors."""
    both_correct = frame["error_category"].eq("both_correct")
    xception_only = frame["error_category"].eq("xception_only_correct")
    vit_only = frame["error_category"].eq("vit_only_correct")
    both_wrong = frame["error_category"].eq("both_wrong")

    agree = frame["models_agree"]
    disagree = ~agree

    melanoma = frame.loc[frame["is_melanoma"]]
    x_detected = melanoma["xception_detected_mel"]
    v_detected = melanoma["vit_detected_mel"]

    error_counts = {
        "both_correct": int(both_correct.sum()),
        "xception_only_correct": int(xception_only.sum()),
        "vit_only_correct": int(vit_only.sum()),
        "both_wrong": int(both_wrong.sum()),
    }

    melanoma_counts = {
        "n_images": int(len(melanoma)),
        "both_detected": int((x_detected & v_detected).sum()),
        "xception_only_detected": int((x_detected & ~v_detected).sum()),
        "vit_only_detected": int((~x_detected & v_detected).sum()),
        "both_missed": int((~x_detected & ~v_detected).sum()),
    }

    if sum(error_counts.values()) != EXPECTED_TEST_IMAGES:
        raise RuntimeError("Error categories do not sum to test set size.")

    if (
        sum(value for key, value in melanoma_counts.items() if key != "n_images")
        != melanoma_counts["n_images"]
    ):
        raise RuntimeError("Melanoma overlap counts are inconsistent.")

    if melanoma_counts["n_images"] == 0:
        raise RuntimeError("No melanoma cases in the test set.")

    accuracy_when_agree = (
        float(frame.loc[agree, "xception_correct"].mean()) if agree.any() else None
    )

    agreement_by_class = {
        name: {
            "n_images": int(frame["true"].eq(name).sum()),
            "agreement_rate": float(
                frame.loc[frame["true"].eq(name), "models_agree"].mean()
            ),
        }
        for name in CLASSES
    }

    summary = {
        "analysis": "descriptive held-out test agreement",
        "n_images": int(len(frame)),
        "prediction_agreement": float(agree.mean()),
        "n_agree": int(agree.sum()),
        "n_disagree": int(disagree.sum()),
        "cohen_kappa": float(
            cohen_kappa_score(
                frame["pred_xception"],
                frame["pred_vit"],
                labels=list(CLASSES),
            )
        ),
        "accuracy_when_agree": accuracy_when_agree,
        "error_overlap": error_counts,
        "agreement_by_true_class": agreement_by_class,
        "melanoma": melanoma_counts,
        "melanoma_detection_rates": {
            "xception": float(x_detected.mean()),
            "vit": float(v_detected.mean()),
            "either_model": float((x_detected | v_detected).mean()),
            "both_models": float((x_detected & v_detected).mean()),
        },
    }

    return summary


def main() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Agreement output directory already exists: {OUTPUT_DIR}. "
            "Inspect existing results before rerunning."
        )

    frame = build_agreement_table()
    summary = summarize_agreement(frame)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    frame.to_csv(OUTPUT_DIR / "agreement_cases.csv", index=False)

    (OUTPUT_DIR / "agreement_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n========== XCEPTION vs ViT AGREEMENT ==========")
    print(f"Images: {summary['n_images']}")
    print(f"Prediction agreement: {summary['prediction_agreement']:.3f}")
    print(f"Cohen's kappa: {summary['cohen_kappa']:.3f}")
    print(f"Agreements: {summary['n_agree']}")
    print(f"Disagreements: {summary['n_disagree']}")

    if summary["accuracy_when_agree"] is not None:
        print(f"Accuracy when agreeing: {summary['accuracy_when_agree']:.3f}")

    print("\nError overlap:")
    for category, count in summary["error_overlap"].items():
        print(f"  {category}: {count}")

    print("\nMelanoma detection overlap:")
    for category, count in summary["melanoma"].items():
        print(f"  {category}: {count}")

    print("\nAgreement by true class:")
    for name, values in summary["agreement_by_true_class"].items():
        print(f"  {name:6s} {values['agreement_rate']:.3f} (n={values['n_images']})")

    print(f"\nSaved to: {OUTPUT_DIR}")
    print("No model training or test-based parameter selection performed.")


if __name__ == "__main__":
    main()
