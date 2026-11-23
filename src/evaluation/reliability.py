"""Reliability analysis of the frozen Stage 3 ensemble (Stage 3).

Questions answered for the five ensemble members and the ensemble:
  1. Disagreement: how often do members disagree, and does disagreement flag
     ensemble errors? (basis for the disagreement-aware agent, H2)
  2. Shared errors: which images do all members get wrong (invisible to
     disagreement)?
  3. Uncertainty: do confidence, entropy and member spread separate correct
     from wrong predictions? What does abstaining on the least certain cases buy?
  4. Discrimination: one-vs-rest ROC-AUC and PR-AUC per class.
  5. Lesion-level 95% CIs: the bootstrap resamples lesions, not images, because
     images of the same lesion are correlated. Includes the paired difference
     between the ensemble and the best single model.

Splits:
  oof   development OOF predictions; member temperatures, ensemble temperature
        and melanoma threshold are cross-fitted (fit on 4 folds, apply to 5th).
        Members are the frozen ensemble's members in every fold.
  test  test predictions with the frozen settings of configs/frozen_ensemble.json.
        Only after the one-time ensemble test evaluation has been run.

Run:
    python -m src.evaluation.reliability --split oof
    python -m src.evaluation.reliability --split test
"""

import argparse
import json
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)

from src import config
from src.data.training_utils import CLASSES
from src.data.transforms import MODEL_NAMES
from src.evaluation.calibrate import (
    apply_temperature,
    choose_threshold,
    decision_metrics,
    ece,
    fit_temperature,
    predict,
)
from src.evaluation.fusion_study import brier, combine, load_all
from src.models.factory import model_family

FROZEN_ENSEMBLE = config.ROOT / "configs" / "frozen_ensemble.json"
SELECTION = config.ROOT / "experiments" / "fusion" / "fusion_selection.json"
SPLITS_DIR = config.ROOT / "data" / "splits"
OUTPUT_ROOT = config.ROOT / "experiments" / "reliability"
MEL = list(CLASSES).index("mel")
N_CLASSES = len(CLASSES)
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 42
COVERAGES = (1.0, 0.9, 0.8, 0.7, 0.6)
N_CALIBRATION_BINS = 15


# ---------------------------------------------------------------- inputs


def oof_inputs(members, best_single):
    """Cross-fitted OOF ensemble with the frozen members."""
    image_ids, y, folds, raw = load_all()
    needed = list(dict.fromkeys([*members, best_single]))
    ensemble = np.empty_like(raw[members[0]])
    single = np.empty_like(ensemble)
    pred_thr = np.empty(len(y), dtype=int)
    member_cal = {m: np.empty_like(raw[m]) for m in members}
    for fold in np.unique(folds):
        fit, held = folds != fold, folds == fold
        cal = {
            m: apply_temperature(raw[m], fit_temperature(y[fit], raw[m][fit]))
            for m in needed
        }
        averaged = combine(
            np.stack([cal[m] for m in members]), np.full(len(members), 1 / len(members))
        )
        recal = apply_temperature(averaged, fit_temperature(y[fit], averaged[fit]))
        threshold = choose_threshold(y[fit], recal[fit])
        ensemble[held] = recal[held]
        single[held] = cal[best_single][held]
        pred_thr[held] = predict(recal[held], threshold)
        for m in members:
            member_cal[m][held] = cal[m][held]
    member_probs = {m: raw[m] for m in members}
    return list(image_ids), y, ensemble, pred_thr, member_probs, single, member_cal


def test_inputs(members, best_single, frozen):
    """Frozen ensemble on the test predictions saved by evaluate_test.py."""
    from src.evaluation.evaluate_ensemble_test import OUTPUT_DIR, load_members

    if not OUTPUT_DIR.exists():
        raise RuntimeError(
            "Run the one-time ensemble test evaluation before the test reliability "
            "analysis."
        )
    temps = {m: float(t) for m, t in frozen["member_temperatures"].items()}
    image_ids, y, raw = load_members(members, temps)
    member_cal = {m: apply_temperature(raw[m], temps[m]) for m in members}
    calibrated = combine(
        np.stack([member_cal[m] for m in members]),
        np.asarray(frozen["weights"], dtype=np.float64),
    )
    ensemble = apply_temperature(calibrated, float(frozen["ensemble_temperature"]))
    pred_thr = predict(ensemble, frozen["mel_threshold"])

    if best_single in raw:
        single = raw[best_single]
    else:
        metrics = json.loads(
            (
                config.ROOT / "experiments" / "test" / best_single / "test_metrics.json"
            ).read_text()
        )
        single_t = {best_single: float(metrics["temperature"])}
        single_ids, single_y, single_raw = load_members([best_single], single_t)
        if single_ids != image_ids:
            raise RuntimeError("Best single-model test image IDs do not match.")
        if not np.array_equal(single_y, y):
            raise RuntimeError("Best single model covers different test labels.")
        single = single_raw[best_single]
    return image_ids, y, ensemble, pred_thr, raw, single, member_cal


def lesion_ids(image_ids, split):
    path = SPLITS_DIR / ("development.csv" if split == "oof" else "test.csv")
    meta = pd.read_csv(path).set_index("image_id")["lesion_id"]
    missing = set(image_ids) - set(meta.index)
    if missing:
        raise RuntimeError(f"{len(missing)} images have no lesion_id in {path.name}.")
    return meta.loc[image_ids].to_numpy()


# ---------------------------------------------------------------- analyses


def safe_auroc(labels, scores):
    labels = np.asarray(labels, dtype=int)
    if labels.min() == labels.max():
        return None
    return float(roc_auc_score(labels, scores))


def disagreement(y, ensemble_pred, member_preds):
    """Vote structure of the members and what it says about ensemble errors."""
    names = list(member_preds)
    votes = np.stack([member_preds[m] for m in names], axis=1)
    k = votes.shape[1]
    top_votes = np.array([np.bincount(row, minlength=N_CLASSES).max() for row in votes])
    wrong = ensemble_pred != y
    unanimous = top_votes == k

    by_level = {}
    for level in range(k, 0, -1):
        mask = top_votes == level
        if mask.any():
            by_level[f"{level}_of_{k}"] = {
                "n_images": int(mask.sum()),
                "share_of_images": float(mask.mean()),
                "ensemble_accuracy": float((~wrong[mask]).mean()),
                "share_of_ensemble_errors": float(
                    wrong[mask].sum() / max(wrong.sum(), 1)
                ),
            }

    kappas = {}
    for a, b in combinations(names, 2):
        kappas[f"{a}|{b}"] = float(cohen_kappa_score(member_preds[a], member_preds[b]))
    same_family = [
        v
        for key, v in kappas.items()
        if model_family(key.split("|")[0]) == model_family(key.split("|")[1])
    ]
    cross_family = [
        v
        for key, v in kappas.items()
        if model_family(key.split("|")[0]) != model_family(key.split("|")[1])
    ]

    mel = y == MEL
    mel_votes = (votes[mel] == MEL).sum(axis=1)
    return {
        "unanimous_rate": float(unanimous.mean()),
        "accuracy_when_unanimous": float((~wrong[unanimous]).mean()),
        "accuracy_when_not_unanimous": float((~wrong[~unanimous]).mean()),
        "ensemble_errors_flagged_by_any_disagreement": float(
            (wrong & ~unanimous).sum() / max(wrong.sum(), 1)
        ),
        "auroc_disagreement_for_error": safe_auroc(wrong, k - top_votes),
        "by_agreement_level": by_level,
        "pairwise_kappa": kappas,
        "mean_kappa_same_family": float(np.mean(same_family)) if same_family else None,
        "mean_kappa_cross_family": float(np.mean(cross_family))
        if cross_family
        else None,
        "true_melanoma_member_votes": {
            f"{v}_of_{k}": int((mel_votes == v).sum()) for v in range(k, -1, -1)
        },
        "true_melanoma_detected_by_any_member": float((mel_votes > 0).mean()),
    }, top_votes


def shared_errors(y, member_preds, ensemble_pred):
    names = list(member_preds)
    all_wrong = np.all(np.stack([member_preds[m] != y for m in names]), axis=0)
    return {
        "n_all_members_wrong": int(all_wrong.sum()),
        "share_of_images": float(all_wrong.mean()),
        "share_of_ensemble_errors": float(
            (all_wrong & (ensemble_pred != y)).sum()
            / max((ensemble_pred != y).sum(), 1)
        ),
        "by_true_class": {
            c: int((all_wrong & (y == i)).sum()) for i, c in enumerate(CLASSES)
        },
    }, all_wrong


def uncertainty(y, ensemble, member_probs_cal, top_votes):
    pred = ensemble.argmax(axis=1)
    wrong = pred != y
    confidence = ensemble.max(axis=1)
    entropy = -(ensemble * np.log(np.clip(ensemble, 1e-12, 1))).sum(axis=1) / np.log(
        N_CLASSES
    )
    stack = np.stack(list(member_probs_cal.values()))
    spread = stack.var(axis=0).sum(axis=1)  # disagreement in probability space

    scores = {
        "low_confidence": 1 - confidence,
        "entropy": entropy,
        "member_probability_spread": spread,
        "vote_disagreement": len(member_probs_cal) - top_votes,
    }
    auroc = {name: safe_auroc(wrong, s) for name, s in scores.items()}

    selective = []
    order = np.argsort(-confidence, kind="stable")
    for coverage in COVERAGES:
        keep = order[: int(round(coverage * len(y)))]
        selective.append(
            {
                "coverage": coverage,
                "n_kept": int(len(keep)),
                "accuracy": float((pred[keep] == y[keep]).mean()),
                "macro_f1": float(
                    f1_score(
                        y[keep],
                        pred[keep],
                        labels=np.arange(N_CLASSES),
                        average="macro",
                        zero_division=0,
                    )
                ),
                "melanomas_deferred": int(
                    ((y == MEL) & ~np.isin(np.arange(len(y)), keep)).sum()
                ),
            }
        )
    per_image = {
        "confidence": confidence,
        "entropy": entropy,
        "member_spread": spread,
    }
    return {
        "error_detection_auroc": auroc,
        "selective_prediction": selective,
    }, per_image


def discrimination(y, ensemble):
    per_class = {}
    for i, c in enumerate(CLASSES):
        positive = (y == i).astype(int)
        per_class[c] = {
            "roc_auc": safe_auroc(positive, ensemble[:, i]),
            "pr_auc": float(average_precision_score(positive, ensemble[:, i])),
            "prevalence": float(positive.mean()),
        }
    return {
        "per_class": per_class,
        "macro_roc_auc": float(np.mean([v["roc_auc"] for v in per_class.values()])),
        "macro_pr_auc": float(np.mean([v["pr_auc"] for v in per_class.values()])),
    }


def calibration_bins(y, probs, n_bins=N_CALIBRATION_BINS):
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        mask = (confidence > low) & (confidence <= high)
        rows.append(
            {
                "bin_low": low,
                "bin_high": high,
                "n": int(mask.sum()),
                "mean_confidence": float(confidence[mask].mean())
                if mask.any()
                else None,
                "accuracy": float(correct[mask].mean()) if mask.any() else None,
            }
        )
    return pd.DataFrame(rows)


def lesion_bootstrap(y, lesions, ensemble, pred_thr, single):
    """Lesion-cluster percentile bootstrap (all images of a drawn lesion are kept)."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    groups = pd.Series(np.arange(len(y))).groupby(lesions).apply(np.asarray).tolist()
    n_lesions = len(groups)
    pred = ensemble.argmax(axis=1)
    single_pred = single.argmax(axis=1)

    def metrics(idx):
        arg = decision_metrics(y[idx], pred[idx])
        thr = decision_metrics(y[idx], pred_thr[idx])
        one = decision_metrics(y[idx], single_pred[idx])
        return {
            "macro_f1": arg["macro_f1"],
            "balanced_accuracy": arg["balanced_accuracy"],
            "mel_recall": arg["melanoma_recall"],
            "thr_macro_f1": thr["macro_f1"],
            "thr_mel_recall": thr["melanoma_recall"],
            "ece": ece(y[idx], ensemble[idx]),
            "brier": brier(y[idx], ensemble[idx]),
            "macro_f1_minus_best_single": arg["macro_f1"] - one["macro_f1"],
        }

    point = metrics(np.arange(len(y)))
    samples = {k: [] for k in point}
    for _ in range(N_BOOTSTRAP):
        drawn = rng.integers(0, n_lesions, n_lesions)
        idx = np.concatenate([groups[g] for g in drawn])
        if not np.any(y[idx] == MEL):
            continue
        for k, v in metrics(idx).items():
            samples[k].append(v)
    return {
        "n_images": int(len(y)),
        "n_lesions": int(n_lesions),
        "n_resamples": len(samples["macro_f1"]),
        "seed": BOOTSTRAP_SEED,
        "metrics": {
            k: {
                "point": float(point[k]),
                "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
            }
            for k, v in samples.items()
        },
    }


# ---------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description="Reliability of the frozen ensemble.")
    parser.add_argument("--split", required=True, choices=["oof", "test"])
    args = parser.parse_args()

    output_dir = OUTPUT_ROOT / args.split
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} exists. Inspect or archive it first.")

    frozen = json.loads(FROZEN_ENSEMBLE.read_text(encoding="utf-8"))["ensemble"]
    members = frozen["members"]
    best_single = json.loads(SELECTION.read_text())["best_single_model"].split(":")[1]
    if best_single not in MODEL_NAMES:
        raise RuntimeError(f"Unknown best single model: {best_single}")

    if args.split == "oof":
        image_ids, y, ensemble, pred_thr, member_raw, single, member_cal = oof_inputs(
            members, best_single
        )
    else:
        image_ids, y, ensemble, pred_thr, member_raw, single, member_cal = test_inputs(
            members, best_single, frozen
        )
    lesions = lesion_ids(image_ids, args.split)

    member_preds = {m: member_raw[m].argmax(axis=1) for m in members}
    pred = ensemble.argmax(axis=1)

    dis, top_votes = disagreement(y, pred, member_preds)
    shared, all_wrong = shared_errors(y, member_preds, pred)
    unc, per_image_scores = uncertainty(y, ensemble, member_cal, top_votes)
    disc = discrimination(y, ensemble)
    boot = lesion_bootstrap(y, lesions, ensemble, pred_thr, single)

    results = {
        "split": args.split,
        "members": members,
        "best_single_model": best_single,
        "notes": {
            "oof": "member T, ensemble T and threshold cross-fitted; frozen members",
            "test": "frozen settings from frozen_ensemble.json",
            "member_spread": (
                "cross-fitted member temperatures on OOF; "
                "frozen member temperatures on test"
            ),
        },
        "ensemble_summary": {
            **decision_metrics(y, pred),
            "ece": ece(y, ensemble),
            "brier": brier(y, ensemble),
            "threshold_rule": decision_metrics(y, pred_thr),
        },
        "disagreement": dis,
        "shared_errors": shared,
        "uncertainty": unc,
        "discrimination": disc,
        "lesion_bootstrap": boot,
    }

    table = pd.DataFrame(
        {
            "image_id": image_ids,
            "lesion_id": lesions,
            "true": [CLASSES[i] for i in y],
            "pred_ensemble": [CLASSES[i] for i in pred],
            "pred_mel_threshold": [CLASSES[i] for i in pred_thr],
            "ensemble_correct": pred == y,
            "member_top_votes": top_votes,
            "all_members_wrong": all_wrong,
            **{k: v for k, v in per_image_scores.items()},
            **{f"pred_{m}": [CLASSES[i] for i in member_preds[m]] for m in members},
        }
    )

    output_dir.mkdir(parents=True)
    (output_dir / "reliability.json").write_text(json.dumps(results, indent=2))
    table.to_csv(output_dir / "per_image.csv", index=False)
    calibration_bins(y, ensemble).to_csv(
        output_dir / "calibration_bins.csv", index=False
    )

    k = len(members)
    print(
        f"\n========== RELIABILITY ({args.split.upper()}, {len(y)} images, "
        f"{boot['n_lesions']} lesions) =========="
    )
    print(f"Members: {members}")

    print("\n1. Disagreement")
    print(
        f"  Unanimous ({k}/{k}): {dis['unanimous_rate']:.3f} of images | accuracy "
        f"{dis['accuracy_when_unanimous']:.3f} vs "
        f"{dis['accuracy_when_not_unanimous']:.3f} when not unanimous"
    )
    print(
        f"  Ensemble errors in non-unanimous cases: "
        f"{dis['ensemble_errors_flagged_by_any_disagreement']:.3f}"
    )
    for level, r in dis["by_agreement_level"].items():
        print(
            f"    {level}: {r['share_of_images']:.3f} of images, accuracy "
            f"{r['ensemble_accuracy']:.3f}, "
            f"{r['share_of_ensemble_errors']:.3f} of errors"
        )
    print(
        f"  Mean pairwise kappa: same family {dis['mean_kappa_same_family']:.3f} | "
        f"cross family {dis['mean_kappa_cross_family']:.3f}"
    )
    print(
        f"  True melanomas seen by >=1 member: "
        f"{dis['true_melanoma_detected_by_any_member']:.3f}"
    )

    print("\n2. Shared errors (all members wrong)")
    print(
        f"  {shared['n_all_members_wrong']} images "
        f"({shared['share_of_ensemble_errors']:.3f} of ensemble errors); by class: "
        f"{shared['by_true_class']}"
    )

    print("\n3. Uncertainty: AUROC for detecting ensemble errors")
    for name, value in unc["error_detection_auroc"].items():
        print(f"  {name:26s} {value:.3f}")
    print("  Selective prediction (abstain on least confident):")
    for r in unc["selective_prediction"]:
        print(
            f"    coverage {r['coverage']:.0%}: accuracy {r['accuracy']:.3f}, "
            f"macro-F1 {r['macro_f1']:.3f}, "
            f"melanomas deferred {r['melanomas_deferred']}"
        )

    print("\n4. Discrimination (one-vs-rest)")
    for c, r in disc["per_class"].items():
        print(
            f"  {c:6s} ROC-AUC {r['roc_auc']:.3f} | PR-AUC {r['pr_auc']:.3f} "
            f"(prevalence {r['prevalence']:.3f})"
        )
    print(
        f"  macro  ROC-AUC {disc['macro_roc_auc']:.3f} | "
        f"PR-AUC {disc['macro_pr_auc']:.3f}"
    )

    print(f"\n5. Lesion-level 95% CIs ({boot['n_resamples']} resamples)")
    for name, r in boot["metrics"].items():
        print(
            f"  {name:28s} {r['point']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]"
        )
    print(f"\nSaved to {output_dir}")


if __name__ == "__main__":
    main()
