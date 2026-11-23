"""Fusion study (Stage 3, H1): which combination of models works best?

Uses only the out-of-fold (OOF) predictions of the seven models. The test set
is not touched. Every choice that depends on data (temperatures, ensemble
members, weights, melanoma threshold) is cross-fitted: fitted on 4 CV folds and
applied to the 5th, so no reported number is measured on the data it was
fitted on.

Compared configurations (each with and without temperature calibration):
  - every single model
  - CNN ensemble: all three CNNs
  - transformer ensembles: best three (ranked on the fitting folds) and all four
  - cross-family: best CNN + best transformer; three CNNs + best three
    transformers; all seven models
  - searched subset: best equal-weight subset of the seven models, searched on
    the fitting folds (all 120 subsets of size 2-7)
Ensembles are weighted means of probability vectors, with equal weights or
weights that minimise the NLL on the fitting folds.

Pre-specified selection rule for the final ensemble (calibrated rows only):
highest cross-fitted OOF macro-F1; any configuration within SIMPLER_MARGIN of
the best that uses fewer models (then equal weights) is preferred.

Run:
    python -m src.evaluation.fusion_study
"""

import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src import config
from src.data.training_utils import CLASSES
from src.data.transforms import MODEL_NAMES
from src.evaluation.calibrate import (
    PROB_COLUMNS,
    apply_temperature,
    choose_threshold,
    decision_metrics,
    ece,
    fit_temperature,
    load_oof,
    nll,
    predict,
)
from src.models.factory import model_family

FROZEN_CONFIG = config.ROOT / "configs" / "frozen_phase2b.json"
OUTPUT_DIR = config.ROOT / "experiments" / "fusion"
MODELS = sorted(MODEL_NAMES)
CNNS = [m for m in MODELS if model_family(m) == "cnn"]
TRANSFORMERS = [m for m in MODELS if model_family(m) == "transformer"]
SIMPLER_MARGIN = 0.005
N_BOOTSTRAP = 1000
BOOTSTRAP_SEED = 42


# ---------------------------------------------------------------- data


def load_all():
    """Aligned OOF probabilities of all models (same images, labels, folds)."""
    tables = {}
    for model in MODELS:
        load_oof(model)  # reuse the validation checks of calibrate.py
        path = config.ROOT / "experiments" / "cv" / model / "oof_predictions.csv"
        tables[model] = pd.read_csv(path).sort_values("image_id").reset_index(drop=True)

    reference = tables[MODELS[0]]
    for model, table in tables.items():
        for column in ("image_id", "true", "fold"):
            if not table[column].equals(reference[column]):
                raise RuntimeError(f"{model}: '{column}' differs from {MODELS[0]}.")

    y = reference["true"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy(int)
    folds = reference["fold"].to_numpy()
    probs = {}
    for model, table in tables.items():
        p = table[PROB_COLUMNS].to_numpy(dtype=np.float64)
        probs[model] = p / p.sum(axis=1, keepdims=True)
    return reference["image_id"].to_numpy(), y, folds, probs


# ---------------------------------------------------------------- metrics


def brier(y: np.ndarray, probs: np.ndarray) -> float:
    onehot = np.eye(probs.shape[1])[y]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def macro_f1(y: np.ndarray, probs: np.ndarray) -> float:
    return decision_metrics(y, predict(probs))["macro_f1"]


# ---------------------------------------------------------------- fusion


def combine(stack: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted mean of probability vectors; stack has shape (k, n, classes)."""
    return np.tensordot(weights, stack, axes=1)


def fit_weights(y: np.ndarray, stack: np.ndarray) -> np.ndarray:
    """Non-negative weights summing to one that minimise NLL (softmax form).

    L-BFGS-B can report failure after reaching the optimum (line-search stall),
    so the result is accepted if its NLL is finite and no worse than equal
    weights; otherwise the study stops.
    """
    k = stack.shape[0]
    if k == 1:
        return np.ones(1)

    def to_weights(theta):
        w = np.exp(theta - theta.max())
        return w / w.sum()

    result = minimize(
        lambda theta: nll(y, combine(stack, to_weights(theta))),
        np.zeros(k),
        method="L-BFGS-B",
    )
    weights = to_weights(result.x)
    fitted = nll(y, combine(stack, weights))
    equal = nll(y, combine(stack, np.full(k, 1 / k)))
    if not np.isfinite(weights).all() or not np.isfinite(fitted):
        raise RuntimeError("Fusion weights or their NLL are not finite.")
    if fitted > equal + 1e-9:
        raise RuntimeError(
            f"Weight optimisation failed ({result.message}): "
            f"NLL {fitted:.5f} worse than equal weights {equal:.5f}."
        )
    if not result.success:
        print(f"    note: optimiser reported '{result.message}', NLL accepted")
    return weights


def ranked(y, probs, candidates):
    """Candidates sorted by argmax macro-F1 on the given (fitting) data."""
    return sorted(candidates, key=lambda m: macro_f1(y, probs[m]), reverse=True)


def best_subset(y, probs):
    """Best equal-weight subset (size >= 2) by macro-F1 on the given data."""
    best, best_f1 = None, -1.0
    for size in range(2, len(MODELS) + 1):
        for subset in combinations(MODELS, size):
            stack = np.stack([probs[m] for m in subset])
            f1 = macro_f1(y, combine(stack, np.full(size, 1 / size)))
            if f1 > best_f1 + 1e-12:
                best, best_f1 = subset, f1
    return best


# Each selector returns the ensemble members, using fitting data only.
SELECTORS = {
    **{f"single:{m}": (lambda y, p, m=m: (m,)) for m in MODELS},
    "cnn:all3": lambda y, p: tuple(CNNS),
    "transformer:top3": lambda y, p: tuple(ranked(y, p, TRANSFORMERS)[:3]),
    "transformer:all4": lambda y, p: tuple(TRANSFORMERS),
    "cross:best_cnn+best_transformer": lambda y, p: (
        ranked(y, p, CNNS)[0],
        ranked(y, p, TRANSFORMERS)[0],
    ),
    "cross:3cnn+top3_transformer": lambda y, p: (
        tuple(CNNS) + tuple(ranked(y, p, TRANSFORMERS)[:3])
    ),
    "cross:all7": lambda y, p: tuple(MODELS),
    "search:best_subset": best_subset,
}


def run_configuration(name, calibrated, weighting, y, folds, raw, temps):
    """Cross-fit one configuration; return OOF ensemble probs and fold details."""
    oof = np.empty_like(raw[MODELS[0]])
    oof_thresholded = np.empty(len(y), dtype=int)
    details = []

    for fold in np.unique(folds):
        fit, held = folds != fold, folds == fold
        probs = (
            {m: apply_temperature(raw[m], temps[fold][m]) for m in MODELS}
            if calibrated
            else raw
        )
        members = SELECTORS[name](y[fit], {m: probs[m][fit] for m in MODELS})
        stack = np.stack([probs[m] for m in members])
        if weighting == "equal":
            weights = np.full(len(members), 1 / len(members))
        else:
            weights = fit_weights(y[fit], stack[:, fit])
        ensemble = combine(stack, weights)
        threshold = choose_threshold(y[fit], ensemble[fit])

        oof[held] = ensemble[held]
        oof_thresholded[held] = predict(ensemble[held], threshold)
        details.append(
            {
                "held_out_fold": int(fold),
                "members": list(members),
                "weights": [round(float(w), 4) for w in weights],
                "mel_threshold": threshold,
            }
        )
    return oof, oof_thresholded, details


def summarise(name, calibrated, weighting, y, folds, oof, oof_thr, details):
    argmax = decision_metrics(y, predict(oof))
    thresholded = decision_metrics(y, oof_thr)
    per_fold = [macro_f1(y[folds == f], oof[folds == f]) for f in np.unique(folds)]
    member_sets = {tuple(d["members"]) for d in details}
    return {
        "configuration": name,
        "calibrated": calibrated,
        "weights": weighting,
        "n_members": float(np.mean([len(d["members"]) for d in details])),
        "members_stable_across_folds": len(member_sets) == 1,
        "members": " + ".join(details[0]["members"])
        if len(member_sets) == 1
        else "varies by fold",
        "macro_f1": argmax["macro_f1"],
        "macro_f1_fold_mean": float(np.mean(per_fold)),
        "macro_f1_fold_sd": float(np.std(per_fold, ddof=1)),
        "balanced_accuracy": argmax["balanced_accuracy"],
        "mel_recall": argmax["melanoma_recall"],
        "mel_precision": argmax["melanoma_precision"],
        "thr_macro_f1": thresholded["macro_f1"],
        "thr_mel_recall": thresholded["melanoma_recall"],
        "thr_mel_precision": thresholded["melanoma_precision"],
        "nll": nll(y, oof),
        "ece": ece(y, oof),
        "brier": brier(y, oof),
    }


def select(results: pd.DataFrame) -> pd.Series:
    """Apply the pre-specified selection rule to calibrated configurations."""
    pool = results[results["calibrated"]]
    best = pool["macro_f1"].max()
    near = pool[pool["macro_f1"] >= best - SIMPLER_MARGIN].copy()
    near["equal_first"] = near["weights"] != "equal"
    near = near.sort_values(
        ["n_members", "equal_first", "macro_f1"], ascending=[True, True, False]
    )
    return near.iloc[0]


def paired_bootstrap(y, pred_a, pred_b):
    """95% CI of macro-F1(a) - macro-F1(b), resampling OOF images."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(y)
    diffs = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        diffs.append(
            decision_metrics(y[idx], pred_a[idx])["macro_f1"]
            - decision_metrics(y[idx], pred_b[idx])["macro_f1"]
        )
    low, high = np.percentile(diffs, [2.5, 97.5])
    point = (
        decision_metrics(y, pred_a)["macro_f1"]
        - decision_metrics(y, pred_b)["macro_f1"]
    )
    return {
        "difference": float(point),
        "ci95": [float(low), float(high)],
        "excludes_zero": bool(low > 0 or high < 0),
        "note": "image-level bootstrap on OOF; lesion-level CIs come later",
    }


# ---------------------------------------------------------------- main


def main() -> None:
    outputs = (
        "fusion_results.csv",
        "fusion_crossfit_details.json",
        "fusion_selection.json",
        "oof_chosen_ensemble.csv",
    )

    existing = [name for name in outputs if (OUTPUT_DIR / name).exists()]

    if existing:
        raise FileExistsError(
            f"Existing fusion results in {OUTPUT_DIR}: {existing}. "
            "Inspect or archive them before rerunning."
        )

    image_ids, y, folds, raw = load_all()
    temps = {
        fold: {
            m: fit_temperature(y[folds != fold], raw[m][folds != fold]) for m in MODELS
        }
        for fold in np.unique(folds)
    }

    rows, all_details, oof_store = [], {}, {}
    for name in SELECTORS:
        weightings = ["equal"] if name.startswith("single:") else ["equal", "nll"]
        for calibrated in (True, False):
            for weighting in weightings:
                oof, oof_thr, details = run_configuration(
                    name, calibrated, weighting, y, folds, raw, temps
                )
                row = summarise(
                    name, calibrated, weighting, y, folds, oof, oof_thr, details
                )
                rows.append(row)
                key = f"{name}|{'cal' if calibrated else 'raw'}|{weighting}"
                all_details[key] = details
                oof_store[key] = oof
                print(f"  done: {key:55s} macro-F1 {row['macro_f1']:.3f}")

    results = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    chosen = select(results)
    chosen_key = f"{chosen['configuration']}|cal|{chosen['weights']}"

    singles = results[
        results["configuration"].str.startswith("single:") & results["calibrated"]
    ]
    best_single = singles.iloc[0]
    best_single_key = f"{best_single['configuration']}|cal|equal"
    comparison = paired_bootstrap(
        y, predict(oof_store[chosen_key]), predict(oof_store[best_single_key])
    )

    # Final refit on all OOF predictions, with the frozen per-model temperatures,
    # so the test evaluation uses exactly the settings in frozen_phase2b.json.
    frozen = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))["models"]
    calibrated_all = {
        m: apply_temperature(raw[m], frozen[m]["temperature"]) for m in MODELS
    }
    members = SELECTORS[chosen["configuration"]](y, calibrated_all)
    stack = np.stack([calibrated_all[m] for m in members])
    weights = (
        np.full(len(members), 1 / len(members))
        if chosen["weights"] == "equal"
        else fit_weights(y, stack)
    )
    final_ensemble = combine(stack, weights)
    final_threshold = choose_threshold(y, final_ensemble)

    selection = {
        "provenance": {
            "script": "src/evaluation/fusion_study.py",
            "inputs": "experiments/cv/<model>/oof_predictions.csv",
            "frozen_config": FROZEN_CONFIG.name,
            "models": MODELS,
            "cv_folds": int(len(np.unique(folds))),
            "bootstrap": {"n": N_BOOTSTRAP, "seed": BOOTSTRAP_SEED, "unit": "image"},
            "status": "development / model selection on OOF; not a final estimate",
        },
        "selection_rule": (
            "calibrated configurations only; highest cross-fitted OOF macro-F1; "
            f"within {SIMPLER_MARGIN} of the best: fewer models, then equal weights"
        ),
        "chosen_configuration": chosen["configuration"],
        "weights_rule": chosen["weights"],
        "crossfit_oof_metrics": {
            k: chosen[k]
            for k in (
                "macro_f1",
                "macro_f1_fold_mean",
                "macro_f1_fold_sd",
                "balanced_accuracy",
                "mel_recall",
                "thr_macro_f1",
                "thr_mel_recall",
                "thr_mel_precision",
                "nll",
                "ece",
                "brier",
            )
        },
        "best_single_model": best_single["configuration"],
        "chosen_minus_best_single_oof": comparison,
        "final": {
            "members": list(members),
            "weights": [float(w) for w in weights],
            "temperatures": {m: frozen[m]["temperature"] for m in members},
            "mel_threshold": final_threshold,
        },
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_DIR / "fusion_results.csv", index=False)
    (OUTPUT_DIR / "fusion_crossfit_details.json").write_text(
        json.dumps(all_details, indent=2)
    )
    (OUTPUT_DIR / "fusion_selection.json").write_text(json.dumps(selection, indent=2))
    table = pd.DataFrame(
        {
            "image_id": image_ids,
            "true": [CLASSES[i] for i in y],
            "fold": folds,
        }
    )
    for i, c in enumerate(CLASSES):
        table[f"ens_prob_{c}"] = oof_store[chosen_key][:, i]
    table.to_csv(OUTPUT_DIR / "oof_chosen_ensemble.csv", index=False)

    columns = [
        "configuration",
        "calibrated",
        "weights",
        "members",
        "macro_f1",
        "macro_f1_fold_sd",
        "balanced_accuracy",
        "thr_mel_recall",
        "ece",
        "brier",
    ]
    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 45)
    print("\n========== FUSION STUDY (OOF, cross-fitted) — calibrated ==========")
    print(
        results[results["calibrated"]][columns].to_string(
            index=False, float_format="{:.3f}".format
        )
    )
    print("\n========== Same configurations without calibration ==========")
    print(
        results[~results["calibrated"]][columns].to_string(
            index=False, float_format="{:.3f}".format
        )
    )

    print("\n========== SELECTED ENSEMBLE ==========")
    print(f"Configuration: {chosen['configuration']} ({chosen['weights']} weights)")
    print(
        f"Cross-fitted OOF macro-F1: {chosen['macro_f1']:.3f} "
        f"(fold SD {chosen['macro_f1_fold_sd']:.3f})"
    )
    print(
        f"vs best single model ({best_single['configuration']}): "
        f"{comparison['difference']:+.3f} [{comparison['ci95'][0]:+.3f}, "
        f"{comparison['ci95'][1]:+.3f}]"
    )
    print(f"Final members: {list(members)}")
    print(f"Final weights: {[round(float(w), 3) for w in weights]}")
    print(f"Final melanoma threshold: {final_threshold}")
    print(f"\nSaved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
