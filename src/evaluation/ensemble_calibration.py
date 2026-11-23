"""Ensemble-level temperature for the selected fusion configuration (Stage 3).

The fusion study selected its ensemble on argmax macro-F1, which a temperature
cannot change. Averaging temperature-calibrated member probabilities, however,
can worsen ensemble calibration (higher ECE in our fusion study). This script
adds one temperature T_ens on the averaged probabilities, then re-chooses the
melanoma threshold on the recalibrated output. Members, weights and argmax
predictions stay exactly as selected.

Cross-fitted like the fusion study: member temperatures, T_ens and the
threshold are fitted on 4 CV folds and applied to the 5th, with the members
and weights recorded for that fold in fusion_crossfit_details.json. The final
T_ens and threshold are then refitted on all OOF predictions, using the frozen
member temperatures.

Run (after src.evaluation.fusion_study):
    python -m src.evaluation.ensemble_calibration
"""

import json

import numpy as np

from src.evaluation.calibrate import (
    apply_temperature,
    choose_threshold,
    decision_metrics,
    ece,
    fit_temperature,
    nll,
    predict,
)
from src.evaluation.fusion_study import (
    FROZEN_CONFIG,
    MODELS,
    OUTPUT_DIR,
    brier,
    combine,
    load_all,
)

OUTPUT = OUTPUT_DIR / "ensemble_calibration.json"


def scores(y, probs, pred_threshold):
    argmax = decision_metrics(y, predict(probs))
    thresholded = decision_metrics(y, pred_threshold)
    return {
        "nll": nll(y, probs),
        "ece": ece(y, probs),
        "brier": brier(y, probs),
        "macro_f1": argmax["macro_f1"],
        "thr_macro_f1": thresholded["macro_f1"],
        "thr_mel_recall": thresholded["melanoma_recall"],
        "thr_mel_precision": thresholded["melanoma_precision"],
    }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} exists. Inspect or archive it first.")

    selection = json.loads((OUTPUT_DIR / "fusion_selection.json").read_text())
    details = json.loads((OUTPUT_DIR / "fusion_crossfit_details.json").read_text())
    if selection["weights_rule"] != "equal":
        raise NotImplementedError("Only equal-weight selections are handled here.")
    key = f"{selection['chosen_configuration']}|cal|equal"
    folds_detail = {d["held_out_fold"]: d for d in details[key]}

    _, y, folds, raw = load_all()

    before = np.empty_like(raw[MODELS[0]])
    after = np.empty_like(before)
    pred_before = np.empty(len(y), dtype=int)
    pred_after = np.empty(len(y), dtype=int)
    per_fold = []

    for fold in np.unique(folds):
        fit, held = folds != fold, folds == fold
        members = folds_detail[int(fold)]["members"]
        calibrated = [
            apply_temperature(raw[m], fit_temperature(y[fit], raw[m][fit]))
            for m in members
        ]
        ensemble = combine(
            np.stack(calibrated), np.full(len(members), 1 / len(members))
        )

        t_before = choose_threshold(y[fit], ensemble[fit])
        t_ens = fit_temperature(y[fit], ensemble[fit])
        if not np.isfinite(t_ens) or t_ens <= 0:
            raise RuntimeError(f"Fold {fold}: invalid ensemble temperature {t_ens}")
        recalibrated = apply_temperature(ensemble, t_ens)
        t_after = choose_threshold(y[fit], recalibrated[fit])

        before[held], after[held] = ensemble[held], recalibrated[held]
        pred_before[held] = predict(ensemble[held], t_before)
        pred_after[held] = predict(recalibrated[held], t_after)
        per_fold.append(
            {
                "held_out_fold": int(fold),
                "members": members,
                "ensemble_temperature": t_ens,
                "mel_threshold_before": t_before,
                "mel_threshold_after": t_after,
            }
        )

    if not np.array_equal(predict(before), predict(after)):
        raise RuntimeError("Ensemble temperature changed argmax predictions.")

    # Final refit on all OOF predictions with the frozen member temperatures.
    frozen = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))["models"]
    members = selection["final"]["members"]
    weights = np.asarray(selection["final"]["weights"])
    ensemble_all = combine(
        np.stack(
            [apply_temperature(raw[m], frozen[m]["temperature"]) for m in members]
        ),
        weights,
    )
    final_t_ens = fit_temperature(y, ensemble_all)
    final_threshold = choose_threshold(y, apply_temperature(ensemble_all, final_t_ens))

    result = {
        "configuration": selection["chosen_configuration"],
        "method": "one temperature on the equal-weight mean of calibrated members",
        "crossfit_per_fold": per_fold,
        "crossfit_oof": {
            "before": scores(y, before, pred_before),
            "after": scores(y, after, pred_after),
        },
        "final": {
            "members": members,
            "weights": weights.tolist(),
            "member_temperatures": {m: frozen[m]["temperature"] for m in members},
            "ensemble_temperature": final_t_ens,
            "mel_threshold": final_threshold,
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2))

    print("\n========== ENSEMBLE CALIBRATION (OOF, cross-fitted) ==========")
    print("\nPer fold:")
    for row in per_fold:
        print(
            f"  fold {row['held_out_fold']}: T_ens {row['ensemble_temperature']:.3f}"
            f" | mel threshold {row['mel_threshold_before']} -> "
            f"{row['mel_threshold_after']}"
        )
    print("\n              NLL    ECE    Brier  macroF1  thrF1  thrMelRec  thrMelPrec")
    for name in ("before", "after"):
        s = result["crossfit_oof"][name]
        print(
            f"  {name:10s}  {s['nll']:.3f}  {s['ece']:.3f}  {s['brier']:.3f}"
            f"   {s['macro_f1']:.3f}   {s['thr_macro_f1']:.3f}    "
            f"{s['thr_mel_recall']:.3f}        {s['thr_mel_precision']:.3f}"
        )
    print("\nFinal (fitted on all OOF, used on the test set):")
    print(f"  members: {members}")
    print(f"  ensemble temperature T_ens = {final_t_ens:.3f}")
    print(f"  melanoma threshold t = {final_threshold}")
    print(f"\nSaved to {OUTPUT}")


if __name__ == "__main__":
    main()
