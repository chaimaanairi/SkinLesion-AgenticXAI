"""Freeze the agent's referral rules on out-of-fold development data (Stage 4).

The rules turn the frozen ensemble's outputs into a recommendation. They are
system policy (not literature) and are fixed here, once, on the cross-fitted
out-of-fold predictions of all 8,011 development images. No test image is used.
Stage 5 evaluates the frozen rules once on the HAM10000 test set.

Decision: argmax of the ensemble probabilities, except that the frozen melanoma
threshold (Stage 3) assigns melanoma when p(mel) >= threshold.

Referral rules (a case is referred if any rule fires):
  R1 malignant  the decision is mel, bcc or akiec (needs biopsy or treatment)
  R2 escalation at least one of the five members votes melanoma, but the
                decision is not melanoma (Stage 3 reliability analysis)
  R3 uncertain  ensemble confidence below T_CONF
  R4 nevus      all five members vote nevus, the decision is nevus, and
                confidence is below T_NV (D-P4-02: catches most unanimous
                nevus errors, which are mostly melanomas)

T_CONF is the confidence quantile that refers a chosen share of development
images by R3 alone; T_NV is the 10th percentile of confidence among unanimous
nevus decisions (fixed in D-P4-02).

Run:
    python -m scripts.freeze_agent_rules                  # report only
    python -m scripts.freeze_agent_rules --freeze 0.15    # write the config
"""

import argparse
import json
from datetime import UTC, datetime

import numpy as np

from src import config
from src.data.training_utils import CLASSES
from src.explainability.gradcam import FROZEN_ENSEMBLE
from src.explainability.gradcam_oof import fold_parameters, oof_tables
from src.explainability.metadata_oof import oof_ensemble_probs

OUTPUT = config.ROOT / "configs" / "frozen_agent.json"
LEVELS = (0.05, 0.10, 0.15, 0.20, 0.25)
NV_QUANTILE = 0.10
MALIGNANT = ("mel", "bcc", "akiec")
IDX = {c: i for i, c in enumerate(CLASSES)}


def decide(probs, mel_threshold):
    pred = probs.argmax(axis=1)
    if mel_threshold is not None:
        pred[probs[:, IDX["mel"]] >= float(mel_threshold)] = IDX["mel"]
    return pred


def rules(pred, probs, votes, t_conf, t_nv):
    conf = probs.max(axis=1)
    malignant = np.isin(pred, [IDX[c] for c in MALIGNANT])
    any_mel = (votes == IDX["mel"]).any(axis=1)
    unanimous_nv = (votes == IDX["nv"]).all(axis=1) & (pred == IDX["nv"])
    return {
        "R1_malignant": malignant,
        "R2_escalation": any_mel & (pred != IDX["mel"]),
        "R3_uncertain": conf < t_conf,
        "R4_nevus": unanimous_nv & (conf < t_nv),
    }


def outcome(y, pred, fired):
    referred = np.any(np.stack(list(fired.values())), axis=0)
    true_malignant = np.isin(y, [IDX[c] for c in MALIGNANT])
    mel = y == IDX["mel"]
    retained = ~referred
    return {
        "referred_share": float(referred.mean()),
        "benign_referred_share": float(referred[~true_malignant].mean()),
        "malignant_not_referred": int((true_malignant & retained).sum()),
        "melanoma_not_referred": int((mel & retained).sum()),
        "accuracy_retained": float((pred[retained] == y[retained]).mean()),
        "errors_referred_share": float(referred[pred != y].mean()),
        "per_rule_share": {k: float(v.mean()) for k, v in fired.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze the agent's referral rules.")
    parser.add_argument("--freeze", type=float, help="R3 referral share, e.g. 0.15")
    args = parser.parse_args()

    frozen = json.loads(FROZEN_ENSEMBLE.read_text())["ensemble"]
    members = list(frozen["members"])
    weights = np.asarray(frozen["weights"], dtype=np.float64)
    mel_threshold = frozen.get("mel_threshold")
    tables = oof_tables(members)
    member_t, ens_t = fold_parameters(members, tables, weights)
    reference = tables[members[0]]
    folds = reference["fold"].to_numpy()
    y = reference["true"].map(IDX).to_numpy()
    probs, _, votes = oof_ensemble_probs(
        tables, members, weights, member_t, ens_t, folds
    )

    pred = decide(probs, mel_threshold)
    conf = probs.max(axis=1)
    unanimous_nv = (votes == IDX["nv"]).all(axis=1) & (pred == IDX["nv"])
    t_nv = float(np.quantile(conf[unanimous_nv], NV_QUANTILE))
    n_mal = int(np.isin(y, [IDX[c] for c in MALIGNANT]).sum())
    n_mel = int((y == IDX["mel"]).sum())

    print(f"Development images: {len(y)} | melanoma {n_mel} | malignant {n_mal}")
    print(f"Melanoma threshold (frozen, Stage 3): {mel_threshold}")
    print(f"Decision accuracy: {(pred == y).mean():.3f}")
    print(f"T_NV (10th percentile, unanimous nevus): {t_nv:.4f}\n")
    header = (
        f"{'R3 share':>8s} {'T_CONF':>7s} {'referred':>8s} {'benign ref':>10s} "
        f"{'acc kept':>8s} {'errors ref':>10s} {'malig. missed':>13s} {'mel missed':>10s}"
    )
    print(header)
    results = {}
    for level in LEVELS:
        t_conf = float(np.quantile(conf, level))
        r = outcome(y, pred, rules(pred, probs, votes, t_conf, t_nv))
        results[level] = (t_conf, r)
        print(
            f"{level:8.0%} {t_conf:7.4f} {r['referred_share']:8.1%} "
            f"{r['benign_referred_share']:10.1%} {r['accuracy_retained']:8.3f} "
            f"{r['errors_referred_share']:10.1%} "
            f"{r['malignant_not_referred']:6d}/{n_mal:<6d} "
            f"{r['melanoma_not_referred']:4d}/{n_mel}"
        )
    no_r3 = outcome(y, pred, rules(pred, probs, votes, -1.0, t_nv))
    print(
        f"{'no R3':>8s} {'-':>7s} {no_r3['referred_share']:8.1%} "
        f"{no_r3['benign_referred_share']:10.1%} {no_r3['accuracy_retained']:8.3f} "
        f"{no_r3['errors_referred_share']:10.1%} "
        f"{no_r3['malignant_not_referred']:6d}/{n_mal:<6d} "
        f"{no_r3['melanoma_not_referred']:4d}/{n_mel}"
    )

    if args.freeze is None:
        print("\nReport only. Freeze with --freeze <R3 share>, e.g. --freeze 0.15")
        return
    if OUTPUT.exists():
        raise FileExistsError(f"{OUTPUT} exists; frozen configs are never overwritten.")
    level = float(args.freeze)
    t_conf = float(np.quantile(conf, level))
    r = outcome(y, pred, rules(pred, probs, votes, t_conf, t_nv))
    config_out = {
        "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data": "out-of-fold predictions of all development images (no test image)",
        "ensemble_config": str(FROZEN_ENSEMBLE.relative_to(config.ROOT)),
        "decision": {
            "rule": "argmax, melanoma if p(mel) >= mel_threshold",
            "mel_threshold": mel_threshold,
        },
        "referral_rules": {
            "R1_malignant": {"classes": list(MALIGNANT)},
            "R2_escalation": {"description": "any member votes mel, decision not mel"},
            "R3_uncertain": {"t_conf": t_conf, "development_share": level},
            "R4_nevus": {"t_nv": t_nv, "quantile_within_unanimous_nevus": NV_QUANTILE},
        },
        "development_outcome": r,
    }
    OUTPUT.write_text(json.dumps(config_out, indent=2))
    print(f"\nWrote {OUTPUT.relative_to(config.ROOT)} (R3 share {level:.0%}).")


if __name__ == "__main__":
    main()
