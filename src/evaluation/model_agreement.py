"""Model agreement, error overlap and ensemble analysis (Phase 2, Task 7).

All rules are fixed on the out-of-fold (OOF) development predictions, then
applied once to the held-out test predictions. Nothing is fitted on test data.

- Probabilities: each model's frozen temperature T (from calibration.json).
- Agreement: Xception and ViT predict the same argmax class.
- Ensemble: equal-weight mean of the two calibrated probability vectors (no
  weights tuned). Its melanoma threshold is chosen on OOF with the same rule
  as calibrate.py.
- Model comparison on test: paired image-level bootstrap of macro-F1 differences.

OOF results are the ones used to design the Phase 3 agent rules; test results
are reported only.

Outputs (experiments/agreement/):
    agreement_results.json   OOF + test summaries, ensemble, bootstrap
    test_agreement.csv       one row per test image (input for Phase 3)

Run:
    python -m src.evaluation.model_agreement
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src import config
from src.data.training_utils import CLASSES
from src.evaluation.calibrate import (
    apply_temperature,
    choose_threshold,
    decision_metrics,
    ece,
    predict,
)

MODELS = ("xception", "vit")
MEL = list(CLASSES).index("mel")
PROB_COLUMNS = [f"prob_{c}" for c in CLASSES]
EXPECTED_IMAGES = {"oof": 8011, "test": 2004}
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 42
OUTPUT_DIR = config.ROOT / "experiments" / "agreement"


def prediction_path(model: str, split: str):
    if split == "oof":
        return config.ROOT / "experiments" / "cv" / model / "oof_predictions.csv"
    return config.ROOT / "experiments" / "test" / model / "test_predictions.csv"


def load_predictions(model: str, split: str) -> pd.DataFrame:
    """Load and validate one model's saved predictions for one split."""
    path = prediction_path(model, split)
    if not path.is_file():
        raise FileNotFoundError(f"Missing predictions: {path}")
    frame = pd.read_csv(path)

    missing = {"image_id", "true", *PROB_COLUMNS} - set(frame.columns)
    if missing:
        raise ValueError(f"{model}/{split}: missing columns {sorted(missing)}")
    if len(frame) != EXPECTED_IMAGES[split]:
        raise ValueError(
            f"{model}/{split}: expected {EXPECTED_IMAGES[split]} rows, "
            f"found {len(frame)}"
        )
    if frame["image_id"].isna().any() or not frame["image_id"].is_unique:
        raise ValueError(f"{model}/{split}: invalid or duplicate image IDs")
    unknown = set(frame["true"]) - set(CLASSES)
    if unknown:
        raise ValueError(f"{model}/{split}: unknown labels {sorted(unknown)}")

    return frame.sort_values("image_id").reset_index(drop=True)


def load_pair(split: str):
    """Image IDs, labels and calibrated probabilities of both models, aligned."""
    tables = {model: load_predictions(model, split) for model in MODELS}
    first, second = (tables[m] for m in MODELS)
    if not first["image_id"].equals(second["image_id"]):
        raise RuntimeError(f"{split}: the two models cover different images.")
    if not first["true"].equals(second["true"]):
        raise RuntimeError(f"{split}: the two models have different labels.")

    y = first["true"].map(list(CLASSES).index).to_numpy()
    probs = {}
    for model, table in tables.items():
        calibration = config.ROOT / "experiments" / "cv" / model / "calibration.json"
        temperature = json.loads(calibration.read_text())["temperature"]
        raw = table[PROB_COLUMNS].to_numpy(dtype=np.float64)
        raw = raw / raw.sum(axis=1, keepdims=True)
        probs[model] = apply_temperature(raw, temperature)
    return first["image_id"].tolist(), y, probs


def agreement_metrics(y: np.ndarray, probs: dict) -> dict:
    """How often the models agree, and what agreement says about correctness."""
    pred_x = probs["xception"].argmax(axis=1)
    pred_v = probs["vit"].argmax(axis=1)
    agree = pred_x == pred_v
    disagree = ~agree
    correct_x, correct_v = pred_x == y, pred_v == y

    is_mel = y == MEL
    x_mel = pred_x[is_mel] == MEL
    v_mel = pred_v[is_mel] == MEL

    return {
        "n_images": int(len(y)),
        "agreement_rate": float(agree.mean()),
        "cohen_kappa": float(
            cohen_kappa_score(pred_x, pred_v, labels=np.arange(len(CLASSES)))
        ),
        "accuracy_when_agree": float(correct_x[agree].mean()),
        "accuracy_overall": {
            "xception": float(correct_x.mean()),
            "vit": float(correct_v.mean()),
        },
        "error_overlap": {
            "both_correct": int((correct_x & correct_v).sum()),
            "xception_only_correct": int((correct_x & ~correct_v).sum()),
            "vit_only_correct": int((~correct_x & correct_v).sum()),
            "both_wrong_disagree": int((~correct_x & ~correct_v & disagree).sum()),
            "both_wrong_agree": int((~correct_x & agree).sum()),
        },
        "errors_flagged_by_disagreement": {
            "xception": float((~correct_x & disagree).sum() / (~correct_x).sum()),
            "vit": float((~correct_v & disagree).sum() / (~correct_v).sum()),
        },
        "agreement_rate_by_true_class": {
            name: float(agree[y == i].mean()) for i, name in enumerate(CLASSES)
        },
        "melanoma": {
            "n_images": int(is_mel.sum()),
            "both_detected": int((x_mel & v_mel).sum()),
            "xception_only_detected": int((x_mel & ~v_mel).sum()),
            "vit_only_detected": int((~x_mel & v_mel).sum()),
            "both_missed": int((~x_mel & ~v_mel).sum()),
            "either_detected_rate": float((x_mel | v_mel).mean()),
        },
    }


def model_decisions(y: np.ndarray, probs: dict, ensemble_threshold) -> dict:
    """Metrics of each model and the ensemble, plus the ensemble threshold rule."""
    ensemble = (probs["xception"] + probs["vit"]) / 2
    out = {
        name: {**decision_metrics(y, predict(p)), "ece": ece(y, p)}
        for name, p in (*probs.items(), ("ensemble", ensemble))
    }
    out["ensemble_mel_threshold"] = decision_metrics(
        y, predict(ensemble, ensemble_threshold)
    )
    return out


def paired_bootstrap(y: np.ndarray, probs: dict) -> dict:
    """95% CI of macro-F1 differences, same resampled images for every model."""
    preds = {m: p.argmax(axis=1) for m, p in probs.items()}
    preds["ensemble"] = ((probs["xception"] + probs["vit"]) / 2).argmax(axis=1)
    pairs = (("vit", "xception"), ("ensemble", "xception"), ("ensemble", "vit"))

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    diffs = {pair: [] for pair in pairs}
    n = len(y)
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, size=n)
        f1 = {m: decision_metrics(y[idx], p[idx])["macro_f1"] for m, p in preds.items()}
        for a, b in pairs:
            diffs[(a, b)].append(f1[a] - f1[b])

    full = {m: decision_metrics(y, p)["macro_f1"] for m, p in preds.items()}
    result = {}
    for (a, b), values in diffs.items():
        low, high = np.percentile(values, [2.5, 97.5])
        result[f"{a}_minus_{b}"] = {
            "difference": float(full[a] - full[b]),
            "ci95": [float(low), float(high)],
            "excludes_zero": bool(low > 0 or high < 0),
        }
    return result


def make_test_table(ids, y, probs, ensemble_threshold) -> pd.DataFrame:
    """One row per test image: predictions, confidences, agreement, ensemble."""
    ensemble = (probs["xception"] + probs["vit"]) / 2
    pred_x = probs["xception"].argmax(axis=1)
    pred_v = probs["vit"].argmax(axis=1)
    correct_x, correct_v = pred_x == y, pred_v == y

    table = pd.DataFrame(
        {
            "image_id": ids,
            "true": [CLASSES[i] for i in y],
            "pred_xception": [CLASSES[i] for i in pred_x],
            "pred_vit": [CLASSES[i] for i in pred_v],
            "conf_xception": probs["xception"].max(axis=1),
            "conf_vit": probs["vit"].max(axis=1),
            "agree": pred_x == pred_v,
            "error_category": np.select(
                [correct_x & correct_v, correct_x & ~correct_v, ~correct_x & correct_v],
                ["both_correct", "xception_only_correct", "vit_only_correct"],
                default="both_wrong",
            ),
            "pred_ensemble": [CLASSES[i] for i in ensemble.argmax(axis=1)],
            "pred_ensemble_mel_threshold": [
                CLASSES[i] for i in predict(ensemble, ensemble_threshold)
            ],
        }
    )
    for i, name in enumerate(CLASSES):
        table[f"ens_prob_{name}"] = ensemble[:, i]
    return table


def print_summary(split: str, agreement: dict, decisions: dict) -> None:
    print(f"\n========== {split.upper()} ({agreement['n_images']} images) ==========")
    print(
        f"Agreement rate: {agreement['agreement_rate']:.3f} | "
        f"Cohen's kappa: {agreement['cohen_kappa']:.3f}"
    )
    acc = agreement["accuracy_overall"]
    print(
        f"Accuracy when models agree: {agreement['accuracy_when_agree']:.3f} "
        f"(overall: Xception {acc['xception']:.3f}, ViT {acc['vit']:.3f})"
    )
    print("Error overlap:")
    for name, count in agreement["error_overlap"].items():
        print(f"  {name:24s} {count}")
    flagged = agreement["errors_flagged_by_disagreement"]
    print(
        "Share of each model's errors flagged by disagreement: "
        f"Xception {flagged['xception']:.3f} | ViT {flagged['vit']:.3f}"
    )
    mel = agreement["melanoma"]
    print(
        f"Melanomas (n={mel['n_images']}): both detected {mel['both_detected']} | "
        f"Xception only {mel['xception_only_detected']} | "
        f"ViT only {mel['vit_only_detected']} | both missed {mel['both_missed']} | "
        f"either {mel['either_detected_rate']:.3f}"
    )
    print("\nDecision                 macro_F1  bal_acc  mel_recall  mel_prec   ECE")
    for name in ("xception", "vit", "ensemble", "ensemble_mel_threshold"):
        r = decisions[name]
        ece_text = f"{r['ece']:.3f}" if "ece" in r else "  -  "
        print(
            f"  {name:22s} {r['macro_f1']:.3f}    {r['balanced_accuracy']:.3f}"
            f"     {r['melanoma_recall']:.3f}      {r['melanoma_precision']:.3f}"
            f"    {ece_text}"
        )


def main() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"{OUTPUT_DIR} already exists. Inspect it before rerunning."
        )

    _, y_oof, probs_oof = load_pair("oof")
    ensemble_threshold = choose_threshold(
        y_oof, (probs_oof["xception"] + probs_oof["vit"]) / 2
    )

    ids_test, y_test, probs_test = load_pair("test")

    results = {
        "rules": {
            "agreement": "same argmax class from Xception and ViT",
            "ensemble": "equal-weight mean of temperature-calibrated probabilities",
            "ensemble_mel_threshold": ensemble_threshold,
            "ensemble_mel_threshold_rule": "chosen on OOF, same rule as calibrate.py",
            "bootstrap": f"paired image-level, {N_BOOTSTRAP} resamples, seed "
            f"{BOOTSTRAP_SEED}",
        },
        "oof": {
            "agreement": agreement_metrics(y_oof, probs_oof),
            "decisions": model_decisions(y_oof, probs_oof, ensemble_threshold),
        },
        "test": {
            "agreement": agreement_metrics(y_test, probs_test),
            "decisions": model_decisions(y_test, probs_test, ensemble_threshold),
            "paired_bootstrap_macro_f1": paired_bootstrap(y_test, probs_test),
        },
    }
    table = make_test_table(ids_test, y_test, probs_test, ensemble_threshold)

    OUTPUT_DIR.mkdir(parents=True)
    (OUTPUT_DIR / "agreement_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    table.to_csv(OUTPUT_DIR / "test_agreement.csv", index=False)

    print(f"Ensemble melanoma threshold (chosen on OOF): {ensemble_threshold}")
    for split in ("oof", "test"):
        print_summary(split, results[split]["agreement"], results[split]["decisions"])

    print("\nPaired bootstrap on test, macro-F1 difference [95% CI]:")
    for name, r in results["test"]["paired_bootstrap_macro_f1"].items():
        flag = "significant" if r["excludes_zero"] else "not significant"
        print(
            f"  {name:22s} {r['difference']:+.3f} "
            f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]  {flag}"
        )
    print(f"\nSaved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()