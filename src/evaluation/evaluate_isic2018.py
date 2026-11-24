"""ISIC 2018 Task 3 cross-benchmark evaluation (Stage 3), run ONCE.

The seven final models and the frozen ensemble are applied, unchanged, to the
1,512 official ISIC 2018 Task 3 test images. Nothing is fitted on these images:
member temperatures, melanoma thresholds, ensemble members, weights and the
ensemble temperature all come from the frozen configurations.

Before this script may run, the overlap audits must be complete:
  - check_isic2018_overlap.py / _refined.py: no shared IDs or duplicated images
  - check_isic2018_lesions.py: lesion-level overlap via ISIC Archive lesion IDs,
    which also writes excluded_images.csv (images whose lesion is in HAM10000)

Analyses:
  primary      all 1,512 official images (comparable with the challenge)
  sensitivity  without the images in excluded_images.csv (skipped if empty)

Metrics: balanced accuracy (the challenge's ranking metric), macro-F1,
accuracy, macro AUC, melanoma recall/precision (argmax and frozen threshold),
per-class recall, ECE / NLL / Brier, and 95% lesion-cluster bootstrap CIs
(archive lesion IDs), including paired differences ensemble minus each model.

Step 1 (inference) saves per-image probabilities per model and is reused if a
model's predictions already exist. Step 2 (analysis) refuses to overwrite.

Run:
    python -m src.evaluation.evaluate_isic2018
"""

import argparse
import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from src import config
from src.data.check_isic2018_overlap import IMAGE_DIR, OUTPUT_DIR, load_ground_truth
from src.data.training_utils import CLASSES
from src.data.transforms import MODEL_NAMES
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
FROZEN_MODELS = config.ROOT / "configs" / "frozen_phase2b.json"
LESION_IDS = OUTPUT_DIR / "lesion_check" / "archive_lesion_ids.csv"
EXCLUDED = OUTPUT_DIR / "excluded_images.csv"
PRED_DIR = OUTPUT_DIR / "predictions"
RESULTS_DIR = OUTPUT_DIR / "results"
PROB_COLUMNS = [f"prob_{c}" for c in CLASSES]
MEL = list(CLASSES).index("mel")
EXPECTED_IMAGES = 1512
EVAL_BATCH_SIZE = 32
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 42


# ---------------------------------------------------------------- inputs


def load_manifest() -> pd.DataFrame:
    """image_id, archive lesion_id and label for the 1,512 official images."""
    for path in (LESION_IDS, EXCLUDED):
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run the overlap audits first.")
    labels = load_ground_truth()
    lesions = pd.read_csv(LESION_IDS)
    lesions = lesions[lesions["source"] == "isic2018_test"][
        ["image_id", "archive_lesion_id"]
    ].rename(columns={"archive_lesion_id": "lesion_id"})
    manifest = labels.merge(lesions, on="image_id", how="left")
    if len(manifest) != EXPECTED_IMAGES or manifest["lesion_id"].isna().any():
        raise RuntimeError("Every ISIC 2018 test image needs a lesion ID.")
    return manifest.sort_values("image_id").reset_index(drop=True)


# ---------------------------------------------------------------- step 1


def run_inference(models, manifest, num_workers: int) -> None:
    """Raw softmax probabilities of each final model, saved per model."""
    todo = [m for m in models if not (PRED_DIR / f"{m}.csv").exists()]
    for m in models:
        if m not in todo:
            print(f"  {m}: predictions exist, reused")
    if not todo:
        return

    from src.data.datasets import HAM10000Dataset, get_evaluation_transform, make_loader
    from src.evaluation.evaluate_test import (
        collect_logits,
        load_final_model,
        load_frozen_settings,
        softmax,
    )
    from src.training.train import get_device

    device = get_device()
    image_index = {p.stem: p for p in IMAGE_DIR.glob("*.jpg")}
    for model_name in todo:
        out = PRED_DIR / f"{model_name}.csv"
        frozen, settings, _, _ = load_frozen_settings(model_name)
        model = load_final_model(model_name, frozen, settings, device)
        dataset = HAM10000Dataset(
            manifest[["image_id", "lesion_id", "dx"]],
            get_evaluation_transform(model_name),
            image_index,
        )
        loader = make_loader(
            dataset, batch_size=EVAL_BATCH_SIZE, shuffle=False, num_workers=num_workers
        )
        logits, y, image_ids = collect_logits(model, loader, device)
        if len(set(image_ids)) != EXPECTED_IMAGES:
            raise RuntimeError(f"{model_name}: expected {EXPECTED_IMAGES} images.")
        table = pd.DataFrame({"image_id": image_ids, "true": [CLASSES[i] for i in y]})
        probs = softmax(logits)
        for i, column in enumerate(PROB_COLUMNS):
            table[column] = probs[:, i]
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        print(f"  {model_name}: done")
        del model


# ---------------------------------------------------------------- step 2


def load_predictions(models, manifest):
    y = manifest["dx"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy(int)
    raw = {}
    for model_name in models:
        table = pd.read_csv(PRED_DIR / f"{model_name}.csv").sort_values("image_id")
        table = table.reset_index(drop=True)
        if not table["image_id"].equals(manifest["image_id"]):
            raise RuntimeError(f"{model_name}: image IDs do not match the manifest.")
        if not table["true"].equals(manifest["dx"]):
            raise RuntimeError(f"{model_name}: labels do not match the manifest.")
        p = table[PROB_COLUMNS].to_numpy(dtype=np.float64)
        raw[model_name] = p / p.sum(axis=1, keepdims=True)
    return y, raw


def summary(y, probs, mel_threshold):
    argmax = compute_metrics(y, probs, CLASSES)
    pred_thr = predict(probs, mel_threshold)
    thr = decision_metrics(y, pred_thr)
    arg = decision_metrics(y, predict(probs))
    return {
        "balanced_accuracy": arg["balanced_accuracy"],
        "macro_f1": arg["macro_f1"],
        "accuracy": float(argmax["accuracy"]),
        "macro_auc": float(argmax["macro_auc"]),
        "mel_recall": arg["melanoma_recall"],
        "mel_precision": arg["melanoma_precision"],
        "thr_balanced_accuracy": thr["balanced_accuracy"],
        "thr_macro_f1": thr["macro_f1"],
        "thr_mel_recall": thr["melanoma_recall"],
        "thr_mel_precision": thr["melanoma_precision"],
        "ece": ece(y, probs),
        "nll": nll(y, probs),
        "brier": brier(y, probs),
        "per_class_recall": {
            c: float(argmax["per_class"][c]["recall"]) for c in CLASSES
        },
    }


def lesion_bootstrap(y, lesions, preds: dict, reference: str):
    """Lesion-cluster CIs per prediction set, and paired differences vs reference."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    groups = pd.Series(np.arange(len(y))).groupby(lesions).apply(np.asarray).tolist()
    keys = ("balanced_accuracy", "macro_f1", "melanoma_recall")
    samples = {f"{n}|{k}": [] for n in preds for k in keys}
    diffs = {n: {k: [] for k in keys[:2]} for n in preds if n != reference}
    for _ in range(N_BOOTSTRAP):
        idx = np.concatenate(
            [groups[g] for g in rng.integers(0, len(groups), len(groups))]
        )
        if not np.any(y[idx] == MEL):
            continue
        scores = {n: decision_metrics(y[idx], p[idx]) for n, p in preds.items()}
        for n, s in scores.items():
            for k in keys:
                samples[f"{n}|{k}"].append(s[k])
        for n in diffs:
            for k in keys[:2]:
                diffs[n][k].append(scores[reference][k] - scores[n][k])

    def ci(values):
        return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]

    intervals = {name: ci(v) for name, v in samples.items()}
    paired = {}
    for n, per_metric in diffs.items():
        paired[n] = {}
        for k, values in per_metric.items():
            point = (
                decision_metrics(y, preds[reference])[k]
                - decision_metrics(y, preds[n])[k]
            )
            low, high = ci(values)
            paired[n][k] = {
                "difference": float(point),
                "ci95": [low, high],
                "excludes_zero": bool(low > 0 or high < 0),
            }
    return intervals, paired, len(groups)


def analyse(models, manifest, subset_mask, label):
    """All metrics for one image subset (primary or sensitivity)."""
    y_all, raw_all = load_predictions(models, manifest)
    y = y_all[subset_mask]
    raw = {m: p[subset_mask] for m, p in raw_all.items()}
    lesions = manifest["lesion_id"].to_numpy()[subset_mask]

    frozen_models = json.loads(FROZEN_MODELS.read_text())["models"]
    frozen = json.loads(FROZEN_ENSEMBLE.read_text())["ensemble"]

    per_model = {}
    calibrated = {}
    for m in models:
        t = float(frozen_models[m]["temperature"])
        calibrated[m] = apply_temperature(raw[m], t)
        per_model[m] = summary(y, calibrated[m], frozen_models[m]["mel_threshold"])

    members = frozen["members"]
    averaged = combine(
        np.stack(
            [
                apply_temperature(raw[m], float(frozen["member_temperatures"][m]))
                for m in members
            ]
        ),
        np.asarray(frozen["weights"], dtype=np.float64),
    )
    ensemble = apply_temperature(averaged, float(frozen["ensemble_temperature"]))
    ensemble_summary = summary(y, ensemble, frozen["mel_threshold"])
    ensemble_summary["ece_before_ensemble_temperature"] = ece(y, averaged)

    preds = {
        "ensemble": predict(ensemble),
        "ensemble_threshold": predict(ensemble, frozen["mel_threshold"]),
        **{m: predict(calibrated[m]) for m in models},
    }
    intervals, paired, n_lesions = lesion_bootstrap(y, lesions, preds, "ensemble")
    return {
        "analysis": label,
        "n_images": int(len(y)),
        "n_lesions": int(n_lesions),
        "class_counts": {c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
        "ensemble": ensemble_summary,
        "models": per_model,
        "lesion_bootstrap_95ci": intervals,
        "ensemble_minus_model": paired,
    }


def print_report(result, models):
    e = result["ensemble"]
    ci = result["lesion_bootstrap_95ci"]
    print(
        f"\n========== ISIC 2018 TASK 3 ({result['analysis']}: "
        f"{result['n_images']} images, {result['n_lesions']} lesions) =========="
    )
    print(f"Class counts: {result['class_counts']}")
    print(
        "\n                    bal_acc [95% CI]       macro_F1  mel_rec  mel_prec  ECE"
    )

    def row(name, s, key):
        b = ci[f"{key}|balanced_accuracy"]
        print(
            f"  {name:16s}  {s['balanced_accuracy']:.3f} [{b[0]:.3f}-{b[1]:.3f}]"
            f"   {s['macro_f1']:.3f}    {s['mel_recall']:.3f}    "
            f"{s['mel_precision']:.3f}   {s['ece']:.3f}"
        )

    row("ENSEMBLE", e, "ensemble")
    for m in sorted(models, key=lambda m: -result["models"][m]["balanced_accuracy"]):
        row(m, result["models"][m], m)
    print(
        f"\nEnsemble with melanoma threshold: bal_acc {e['thr_balanced_accuracy']:.3f}"
        f" | macro-F1 {e['thr_macro_f1']:.3f} | mel recall {e['thr_mel_recall']:.3f}"
        f" | mel precision {e['thr_mel_precision']:.3f}"
    )
    print(
        f"Ensemble calibration: ECE {e['ece_before_ensemble_temperature']:.3f} -> "
        f"{e['ece']:.3f} (ensemble temperature) | Brier {e['brier']:.3f}"
    )
    print(f"Macro AUC: {e['macro_auc']:.3f} | accuracy {e['accuracy']:.3f}")
    print("\nEnsemble minus model (lesion-cluster paired bootstrap):")
    print("                    balanced accuracy           macro-F1")
    for m, d in result["ensemble_minus_model"].items():
        if m == "ensemble_threshold":
            continue
        b, f = d["balanced_accuracy"], d["macro_f1"]
        print(
            f"  {m:16s}  {b['difference']:+.3f} [{b['ci95'][0]:+.3f}, "
            f"{b['ci95'][1]:+.3f}]{'*' if b['excludes_zero'] else ' '}   "
            f"{f['difference']:+.3f} [{f['ci95'][0]:+.3f}, {f['ci95'][1]:+.3f}]"
            f"{'*' if f['excludes_zero'] else ''}"
        )
    print("\nPer-class recall, ensemble (argmax):")
    for c, r in e["per_class_recall"].items():
        print(f"  {c:6s} {r:.3f} (n={result['class_counts'][c]})")


def main() -> None:
    parser = argparse.ArgumentParser(description="ISIC 2018 Task 3 evaluation.")
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    if (RESULTS_DIR / "isic2018_results.json").exists():
        raise FileExistsError(f"{RESULTS_DIR} exists: already evaluated.")

    manifest = load_manifest()
    excluded = set(pd.read_csv(EXCLUDED)["image_id"])
    models = sorted(MODEL_NAMES)

    print("Step 1: inference of the seven final models on 1,512 images")
    run_inference(models, manifest, args.num_workers)

    print("Step 2: analysis with the frozen settings")
    results = {
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "frozen_configs": [FROZEN_MODELS.name, FROZEN_ENSEMBLE.name],
        "note": "no parameter fitted on ISIC 2018; lesion IDs from the ISIC Archive",
        "primary": analyse(models, manifest, np.ones(len(manifest), bool), "primary"),
    }
    if excluded:
        mask = ~manifest["image_id"].isin(excluded).to_numpy()
        results["sensitivity"] = analyse(models, manifest, mask, "sensitivity")
    else:
        results["sensitivity"] = "not needed: no ISIC 2018 lesion occurs in HAM10000"

    RESULTS_DIR.mkdir(parents=True)
    (RESULTS_DIR / "isic2018_results.json").write_text(json.dumps(results, indent=2))
    print_report(results["primary"], models)
    if excluded:
        print_report(results["sensitivity"], models)
    else:
        print(f"\nSensitivity analysis: {results['sensitivity']}")
    print(f"\nSaved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
