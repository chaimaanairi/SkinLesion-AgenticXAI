"""Evaluate the frozen Stage 3 ensemble on the HAM10000 test partition.

No model is run here. The ensemble is built from the per-image test
probabilities that evaluate_test.py saved for each member (each member was
evaluated once, with its frozen settings). All ensemble settings are read from
configs/frozen_ensemble.json (decision D-P2-07), which was committed before
this script was run:

    member probs -> member temperature -> equal-weight mean
    -> ensemble temperature -> melanoma threshold (else argmax)

Reports argmax and threshold metrics, calibration before/after the ensemble
temperature, image-level bootstrap CIs, and paired bootstrap differences
between the ensemble and each member. Lesion-level CIs follow in the
reliability analysis. Refuses to run if results already exist.

Run (after every member has been tested):
    python -m src.evaluation.evaluate_ensemble_test
"""

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src import config
from src.data.training_utils import CLASSES
from src.evaluation.calibrate import (
    apply_temperature,
    decision_metrics,
    ece,
    nll,
    predict,
)
from src.evaluation.fusion_study import brier, combine
from src.evaluation.metrics import compute_metrics

FROZEN_ENSEMBLE = config.ROOT / "configs" / "frozen_ensemble.json"
TEST_DIR = config.ROOT / "experiments" / "test"
OUTPUT_DIR = TEST_DIR / "ensemble"
EXPECTED_TEST_IMAGES = 2004
PROB_COLUMNS = [f"prob_{c}" for c in CLASSES]
MEL = list(CLASSES).index("mel")
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 42
TEMPERATURE_TOLERANCE = 1e-3


def load_members(members, member_temperatures):
    """Aligned raw test probabilities of every member, with consistency checks."""
    tables = {}
    for model in members:
        metrics = json.loads((TEST_DIR / model / "test_metrics.json").read_text())
        if metrics["n_test_images"] != EXPECTED_TEST_IMAGES:
            raise RuntimeError(f"{model}: unexpected number of test images.")
        if abs(float(metrics["temperature"]) - member_temperatures[model]) > (
            TEMPERATURE_TOLERANCE
        ):
            raise RuntimeError(
                f"{model}: tested with T={metrics['temperature']}, "
                f"frozen ensemble uses T={member_temperatures[model]}."
            )
        table = pd.read_csv(TEST_DIR / model / "test_predictions.csv")

        if len(table) != EXPECTED_TEST_IMAGES:
            raise RuntimeError(f"{model}: incorrect test image count.")
        if not table["image_id"].is_unique:
            raise RuntimeError(f"{model}: duplicate image IDs.")
        if table["image_id"].isna().any() or table["true"].isna().any():
            raise RuntimeError(f"{model}: missing image IDs or labels.")
        if table[PROB_COLUMNS].isna().any().any():
            raise RuntimeError(f"{model}: missing probabilities.")

        tables[model] = table.sort_values("image_id").reset_index(drop=True)

    reference = tables[members[0]]
    if len(reference) != EXPECTED_TEST_IMAGES or not reference["image_id"].is_unique:
        raise RuntimeError("Invalid test image coverage.")
    for model, table in tables.items():
        for column in ("image_id", "true"):
            if not table[column].equals(reference[column]):
                raise RuntimeError(f"{model}: '{column}' differs from {members[0]}.")

    y = reference["true"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy(int)
    raw = {}
    for model, table in tables.items():
        p = table[PROB_COLUMNS].to_numpy(dtype=np.float64)
        if not np.isfinite(p).all():
            raise RuntimeError(f"{model}: non-finite probabilities.")
        if np.any(p < 0) or np.any(p > 1):
            raise RuntimeError(f"{model}: probabilities outside [0, 1].")
        if not np.allclose(p.sum(axis=1), 1.0, atol=1e-3):
            raise RuntimeError(f"{model}: probabilities do not sum to one.")
        raw[model] = p / p.sum(axis=1, keepdims=True)
    return reference["image_id"].tolist(), y, raw


def bootstrap(y, predictions: dict, seed=BOOTSTRAP_SEED):
    """Image-level percentile CIs for each rule and paired differences.

    The same resampled images are used for every prediction set.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    keys = ("macro_f1", "balanced_accuracy", "melanoma_recall")
    samples = {f"{name}_{k}": [] for name in predictions for k in keys}
    diffs = {name: [] for name in predictions if name.startswith("member:")}
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        if not np.any(y[idx] == MEL):
            continue
        scores = {
            name: decision_metrics(y[idx], pred[idx])
            for name, pred in predictions.items()
        }
        for name, s in scores.items():
            for k in keys:
                samples[f"{name}_{k}"].append(s[k])
        for name in diffs:
            diffs[name].append(
                scores["ensemble_argmax"]["macro_f1"] - scores[name]["macro_f1"]
            )

    ci = {
        name: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        for name, v in samples.items()
    }
    paired = {}
    for name, values in diffs.items():
        low, high = np.percentile(values, [2.5, 97.5])
        point = (
            decision_metrics(y, predictions["ensemble_argmax"])["macro_f1"]
            - decision_metrics(y, predictions[name])["macro_f1"]
        )
        paired[f"ensemble_minus_{name.split(':')[1]}"] = {
            "difference": float(point),
            "ci95": [float(low), float(high)],
            "excludes_zero": bool(low > 0 or high < 0),
        }
    return ci, paired


def main() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"{OUTPUT_DIR} exists: the ensemble was already evaluated on the test set."
        )

    frozen = json.loads(FROZEN_ENSEMBLE.read_text(encoding="utf-8"))["ensemble"]
    members = frozen["members"]
    weights = np.asarray(frozen["weights"], dtype=np.float64)
    member_t = {m: float(t) for m, t in frozen["member_temperatures"].items()}
    t_ens = float(frozen["ensemble_temperature"])
    mel_threshold = frozen["mel_threshold"]
    if (
        len(weights) != len(members)
        or len(set(members)) != len(members)
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or not np.isclose(weights.sum(), 1.0)
    ):
        raise RuntimeError("Invalid frozen ensemble weights or members.")

    if any(m not in member_t for m in members):
        raise RuntimeError("Missing member temperatures.")
    if any(not np.isfinite(member_t[m]) or member_t[m] <= 0 for m in members):
        raise RuntimeError("Invalid member temperatures.")
    if not np.isfinite(t_ens) or t_ens <= 0:
        raise RuntimeError("Invalid ensemble temperature.")
    if mel_threshold is not None and (
        not np.isfinite(float(mel_threshold)) or not 0 <= float(mel_threshold) <= 1
    ):
        raise RuntimeError("Invalid melanoma threshold.")

    image_ids, y, raw = load_members(members, member_t)

    calibrated = {m: apply_temperature(raw[m], member_t[m]) for m in members}
    averaged = combine(np.stack([calibrated[m] for m in members]), weights)
    ensemble = apply_temperature(averaged, t_ens)

    pred_argmax = predict(ensemble)
    pred_threshold = predict(ensemble, mel_threshold)
    if not np.array_equal(pred_argmax, predict(averaged)):
        raise RuntimeError("Ensemble temperature changed argmax predictions.")

    argmax_metrics = compute_metrics(y, ensemble, CLASSES)
    threshold_metrics = {
        **decision_metrics(y, pred_threshold),
        "confusion_matrix": confusion_matrix(
            y, pred_threshold, labels=np.arange(len(CLASSES))
        ).tolist(),
    }
    calibration = {
        "before_ensemble_temperature": {
            "nll": nll(y, averaged),
            "ece": ece(y, averaged),
            "brier": brier(y, averaged),
        },
        "after_ensemble_temperature": {
            "nll": nll(y, ensemble),
            "ece": ece(y, ensemble),
            "brier": brier(y, ensemble),
        },
    }

    member_predictions = {f"member:{m}": predict(raw[m]) for m in members}
    members_table = {
        m: decision_metrics(y, member_predictions[f"member:{m}"]) for m in members
    }
    ci, paired = bootstrap(
        y,
        {
            "ensemble_argmax": pred_argmax,
            "ensemble_threshold": pred_threshold,
            **member_predictions,
        },
    )

    results = {
        "ensemble": "frozen Stage 3 ensemble (D-P2-07)",
        "test_partition_history": (
            "Previously examined in exploratory Phase 2 Xception/ViT experiments."
        ),
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "frozen_config": FROZEN_ENSEMBLE.name,
        "n_test_images": len(y),
        "settings": frozen,
        "argmax": argmax_metrics,
        "mel_threshold_decision": threshold_metrics,
        "calibration": calibration,
        "members_argmax": members_table,
        "bootstrap": {
            "method": "image-level percentile bootstrap",
            "n_resamples": N_BOOTSTRAP,
            "seed": BOOTSTRAP_SEED,
        },
        "bootstrap_95ci": ci,
        "paired_macro_f1_differences": paired,
    }

    table = pd.DataFrame(
        {
            "image_id": image_ids,
            "true": [CLASSES[i] for i in y],
            "pred_argmax": [CLASSES[i] for i in pred_argmax],
            "pred_mel_threshold": [CLASSES[i] for i in pred_threshold],
        }
    )
    for i, c in enumerate(CLASSES):
        table[f"ens_prob_{c}"] = ensemble[:, i]
    for m in members:
        table[f"pred_{m}"] = [CLASSES[i] for i in member_predictions[f"member:{m}"]]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    table.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)
    (OUTPUT_DIR / "test_metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    print(f"\n========== FROZEN ENSEMBLE HELD-OUT TEST ({len(y)} images) ==========")
    print(f"Members: {members}")
    print(f"\nAccuracy:          {argmax_metrics['accuracy']:.3f}")
    print(f"Balanced accuracy: {argmax_metrics['balanced_accuracy']:.3f}")
    print(f"Macro-F1:          {argmax_metrics['macro_f1']:.3f}")
    print(f"Macro AUC:         {argmax_metrics['macro_auc']:.3f}")

    print("\nDecision          macro_F1 [95% CI]        bal_acc  mel_recall [95% CI]")
    for label, key, scores in (
        ("argmax", "ensemble_argmax", decision_metrics(y, pred_argmax)),
        ("mel threshold", "ensemble_threshold", threshold_metrics),
    ):
        f1_ci, mel_ci = ci[f"{key}_macro_f1"], ci[f"{key}_melanoma_recall"]
        print(
            f"  {label:14s}  {scores['macro_f1']:.3f} [{f1_ci[0]:.3f}-{f1_ci[1]:.3f}]"
            f"   {scores['balanced_accuracy']:.3f}    {scores['melanoma_recall']:.3f}"
            f" [{mel_ci[0]:.3f}-{mel_ci[1]:.3f}]"
        )
    print(
        "\nMelanoma precision: argmax "
        f"{decision_metrics(y, pred_argmax)['melanoma_precision']:.3f}"
        f" -> threshold {threshold_metrics['melanoma_precision']:.3f}"
    )

    before = calibration["before_ensemble_temperature"]
    after = calibration["after_ensemble_temperature"]
    print(
        f"\nEnsemble calibration (T_ens = {t_ens:.3f}): "
        f"ECE {before['ece']:.3f} -> {after['ece']:.3f} | "
        f"NLL {before['nll']:.3f} -> {after['nll']:.3f} | "
        f"Brier {before['brier']:.3f} -> {after['brier']:.3f}"
    )

    print("\nEnsemble vs each member (macro-F1 difference [95% CI], paired):")
    for name, r in paired.items():
        member = name.replace("ensemble_minus_", "")
        print(
            f"  {member:12s} member {members_table[member]['macro_f1']:.3f} | "
            f"{r['difference']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
            f"{'  *' if r['excludes_zero'] else ''}"
        )

    print("\nPer-class recall (argmax):")
    for name in CLASSES:
        pc = argmax_metrics["per_class"][name]
        print(f"  {name:6s} {pc['recall']:.3f} (n={pc['support']})")
    print(f"\nSaved to: {OUTPUT_DIR}")
    print("Held-out test evaluation completed. Do not tune using these results.")


if __name__ == "__main__":
    main()
