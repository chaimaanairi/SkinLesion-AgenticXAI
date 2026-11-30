"""Patient metadata as independent evidence (Stage 4), out of fold.

Question: can age, sex and body site, which no image model uses, flag what the
frozen ensemble gets wrong, in particular the shared errors (all five members
wrong) and missed melanomas? The retrieval study showed that neighbours found
with the members' own embeddings inherit their blind spots.

Data: all development images, with the five lesion-level CV folds. dx_type (how
the diagnosis was confirmed) is NOT used: it reveals the label (e.g. follow-up
is only used for nevi).

Metadata model: multinomial logistic regression on age (standardised; missing
-> mean, plus an indicator), sex and localisation (one-hot, unknown kept as a
category). For fold k it is trained on the other four folds only.

Ensemble: the cross-fitted out-of-fold probabilities of the frozen ensemble,
rebuilt from the stored member predictions exactly as in gradcam_oof.py
(member temperatures and ensemble temperature fitted without fold k).

Pre-specified analysis (fixed before the run):
  1. metadata alone: balanced accuracy and melanoma AUROC;
  2. fusion: a fold-wise stacked multinomial logistic regression on the
     ensemble's and the metadata model's log-probabilities, against the
     ensemble alone (balanced accuracy, macro-F1, melanoma recall at argmax);
  3. missed melanoma: among images the ensemble does NOT call melanoma, does
     the metadata melanoma probability add to the ensemble's own melanoma
     probability for finding the true melanomas? (fold-wise CV AUROC);
  4. error detection: does metadata support for the predicted class add to
     confidence and vote disagreement? (fold-wise CV AUROC, as before);
  5. shared errors: metadata support for the predicted class and how often the
     metadata model's top class is the true one, against unanimous correct
     predictions.

Run:
    python -m src.explainability.metadata_oof --check
    python -m src.explainability.metadata_oof
"""

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from src import config
from src.data.training_utils import CLASSES
from src.evaluation.calibrate import PROB_COLUMNS, apply_temperature
from src.evaluation.fusion_study import combine
from src.explainability.gradcam import FROZEN_ENSEMBLE
from src.explainability.gradcam_oof import fold_parameters, oof_tables

OOF_GRADCAM = (
    config.ROOT / "experiments" / "explainability" / "gradcam_oof" / "oof_gradcam.csv"
)
OUTPUT_DIR = config.ROOT / "experiments" / "metadata" / "oof"
META_COLUMNS = ("age", "sex", "localization")
EPS = 1e-6
MEL = CLASSES.index("mel")


def load_metadata(image_ids) -> tuple[pd.DataFrame, str]:
    """age, sex, localization for the given images: the first CSV under data/
    (split manifest first, then *metadata*.csv) that covers all of them."""
    found = sorted(
        config.ROOT.joinpath("data").rglob("*metadata*.csv"),
        key=lambda p: ("ham10000" not in p.name.lower(), str(p)),
    )
    candidates = [config.ROOT / "data" / "splits" / "split_manifest.csv", *found]
    for path in candidates:
        if not path.exists():
            continue
        table = pd.read_csv(path)
        if not {"image_id", *META_COLUMNS} <= set(table.columns):
            continue
        table = table.drop_duplicates("image_id").set_index("image_id")
        if pd.Index(image_ids).isin(table.index).all():
            return table.loc[image_ids, list(META_COLUMNS)], str(
                path.relative_to(config.ROOT)
            )
    raise FileNotFoundError(
        "No CSV under data/ has image_id, age, sex and localization for all "
        "development images. Put HAM10000_metadata.csv under data/."
    )


def design(meta: pd.DataFrame, fit: np.ndarray):
    """Feature matrix; scaling and categories taken from the training rows only."""
    age = meta["age"].astype(float)
    mean, std = age[fit].mean(), age[fit].std()
    columns = {
        "age": ((age.fillna(mean) - mean) / std).to_numpy(),
        "age_missing": age.isna().astype(float).to_numpy(),
    }
    for col in ("sex", "localization"):
        values = meta[col].fillna("unknown").astype(str)
        for level in sorted(values[fit].unique()):
            columns[f"{col}={level}"] = (values == level).astype(float).to_numpy()
    return np.column_stack(list(columns.values())), list(columns)


def oof_metadata_probs(meta, folds, y):
    probs = np.zeros((len(y), len(CLASSES)))
    for fold in sorted(set(folds)):
        fit = folds != fold
        x, _ = design(meta, fit)
        model = LogisticRegression(max_iter=5000).fit(x[fit], y[fit])
        p = np.zeros((int((~fit).sum()), len(CLASSES)))
        p[:, model.classes_] = model.predict_proba(x[~fit])
        probs[~fit] = p
    return probs


def oof_ensemble_probs(tables, members, weights, member_t, ens_t, folds):
    probs = np.zeros((len(folds), len(CLASSES)))
    reference = tables[members[0]].index
    raw = {m: tables[m].loc[reference, PROB_COLUMNS].to_numpy(float) for m in members}
    for fold in sorted(set(folds)):
        rows = folds == fold
        calibrated = np.stack(
            [apply_temperature(raw[m][rows], member_t[m][fold]) for m in members]
        )
        probs[rows] = apply_temperature(combine(calibrated, weights), ens_t[fold])
    votes = np.stack([raw[m].argmax(axis=1) for m in members], axis=1)
    top_votes = np.array([np.bincount(v, minlength=len(CLASSES)).max() for v in votes])
    return probs, top_votes, votes


def cv_predict(features, target, folds, multiclass=False):
    out = np.zeros((len(target), len(CLASSES))) if multiclass else np.zeros(len(target))
    for fold in sorted(set(folds)):
        fit = folds != fold
        model = LogisticRegression(max_iter=5000).fit(features[fit], target[fit])
        p = model.predict_proba(features[~fit])
        if multiclass:
            full = np.zeros((len(p), len(CLASSES)))
            full[:, model.classes_] = p
            out[~fit] = full
        else:
            out[~fit] = p[:, 1]
    return out


def classification(y, probs):
    pred = probs.argmax(axis=1)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "melanoma_recall": float((pred[y == MEL] == MEL).mean()),
        "melanoma_auroc": float(roc_auc_score(y == MEL, probs[:, MEL])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Metadata as independent evidence.")
    parser.add_argument(
        "--check", action="store_true", help="data and sanity checks only"
    )
    args = parser.parse_args()
    if not args.check and (OUTPUT_DIR / "metadata_summary.json").exists():
        raise FileExistsError(f"{OUTPUT_DIR / 'metadata_summary.json'} exists.")

    frozen = json.loads(FROZEN_ENSEMBLE.read_text())["ensemble"]
    members = list(frozen["members"])
    weights = np.asarray(frozen["weights"], dtype=np.float64)
    tables = oof_tables(members)
    member_t, ens_t = fold_parameters(members, tables, weights)
    reference = tables[members[0]]
    folds = reference["fold"].to_numpy()
    y = reference["true"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()

    meta, source = load_metadata(reference.index)

    ens, top_votes, votes = oof_ensemble_probs(
        tables, members, weights, member_t, ens_t, folds
    )
    gradcam = pd.read_csv(OOF_GRADCAM).set_index("image_id")
    position = {image_id: k for k, image_id in enumerate(reference.index)}
    rows = [position[i] for i in gradcam.index]
    check = float(
        np.abs(ens[rows].max(axis=1) - gradcam["confidence"].to_numpy()).max()
    )

    print(f"Metadata: {source}")
    print(f"Development images: {len(y)} | age missing {meta['age'].isna().sum()}")
    print(f"Sex: {meta['sex'].value_counts(dropna=False).to_dict()}")
    print(f"Sites: {meta['localization'].nunique(dropna=False)} categories")
    print(f"Ensemble OOF rebuilt vs oof_gradcam.csv confidence: max diff {check:.1e}")
    if args.check:
        print("CHECK OK" if check < 1e-3 else "CHECK FAILED: ensemble not reproduced")
        return

    meta_p = oof_metadata_probs(meta, folds, y)
    pred = ens.argmax(axis=1)
    correct = pred == y
    confidence = ens.max(axis=1)
    shared = (votes != y[:, None]).all(axis=1)
    unanimous_ok = correct & (top_votes == len(members))
    support = meta_p[np.arange(len(y)), pred]

    # 2. Fusion by stacking.
    stack = np.column_stack([np.log(ens + EPS), np.log(meta_p + EPS)])
    fused = cv_predict(stack, y, folds, multiclass=True)

    # 3. Missed melanoma among images the ensemble does not call melanoma.
    negative = pred != MEL
    target = (y[negative] == MEL).astype(int)
    ens_mel = np.log(ens[negative, MEL] + EPS)[:, None]
    both = np.column_stack([ens_mel[:, 0], np.log(meta_p[negative, MEL] + EPS)])
    auc_ens = roc_auc_score(target, cv_predict(ens_mel, target, folds[negative]))
    auc_both = roc_auc_score(target, cv_predict(both, target, folds[negative]))

    # 4. Error detection.
    wrong = (~correct).astype(int)
    base = np.column_stack([confidence, top_votes])
    plus = np.column_stack([confidence, top_votes, support])

    summary = {
        "metadata_source": source,
        "features": "age (+ missing indicator), sex, localization; dx_type excluded",
        "n_images": len(y),
        "ensemble_reconstruction_max_diff": check,
        "metadata_alone": classification(y, meta_p),
        "ensemble_alone": classification(y, ens),
        "ensemble_plus_metadata_stacked": classification(y, fused),
        "missed_melanoma": {
            "ensemble_negatives": int(negative.sum()),
            "melanomas_among_them": int(target.sum()),
            "auroc_ensemble_mel_prob_cv": float(auc_ens),
            "auroc_plus_metadata_cv": float(auc_both),
            "auroc_metadata_alone": float(roc_auc_score(target, meta_p[negative, MEL])),
        },
        "error_detection_auroc": {
            "low_metadata_support_alone": float(roc_auc_score(wrong, -support)),
            "confidence_plus_votes_cv": float(
                roc_auc_score(wrong, cv_predict(base, wrong, folds))
            ),
            "plus_metadata_support_cv": float(
                roc_auc_score(wrong, cv_predict(plus, wrong, folds))
            ),
        },
        "shared_errors": {
            "n": int(shared.sum()),
            "n_unanimous_correct": int(unanimous_ok.sum()),
            "metadata_support_shared_errors": float(support[shared].mean()),
            "metadata_support_unanimous_correct": float(support[unanimous_ok].mean()),
            "metadata_top_class_true_on_shared_errors": int(
                (meta_p[shared].argmax(axis=1) == y[shared]).sum()
            ),
            "stacked_right_on_shared_errors": int(
                (fused[shared].argmax(axis=1) == y[shared]).sum()
            ),
            "by_true_class": pd.Series(np.array(CLASSES)[y[shared]])
            .value_counts()
            .to_dict(),
        },
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(
        {
            "image_id": reference.index,
            "fold": folds,
            "true": reference["true"].to_numpy(),
            "ensemble_pred": np.array(CLASSES)[pred],
            "ensemble_confidence": confidence,
            "top_votes": top_votes,
            "shared_error": shared,
            "stacked_pred": np.array(CLASSES)[fused.argmax(axis=1)],
            **{f"meta_p_{c}": meta_p[:, i] for i, c in enumerate(CLASSES)},
        }
    )
    out.to_csv(OUTPUT_DIR / "metadata_oof.csv", index=False)
    (OUTPUT_DIR / "metadata_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
