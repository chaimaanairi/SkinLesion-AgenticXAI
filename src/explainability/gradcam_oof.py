"""Out-of-fold Grad-CAM for the frozen ensemble members (Stage 4 development).

The final models were trained on every development image, so their maps on
development images describe memorised cases. Here each image is explained by
the cross-validation models that did NOT see it: for fold k, the five frozen
ensemble members trained without fold k explain the images of fold k. No test
image is used.

Everything that turns logits into the ensemble prediction is cross-fitted, as
in Stage 3: member temperatures come from calibrate.py (fitted on the other four
folds); the ensemble temperature is refitted here on the other four folds' OOF
predictions for the frozen five members.

Sanity check: for every explained image, the fold model's probabilities must
reproduce the saved OOF predictions (max abs difference reported).

Per image (CSV): fold, label, ensemble prediction and confidence, member votes,
map agreement (mean pairwise correlation of member maps), ensemble-map
concentration and border mass. Maps are saved at 1/8 resolution (NPZ, not in Git).

Run:
    python -m src.explainability.gradcam_oof --check
    python -m src.explainability.gradcam_oof --per-fold 300
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from sklearn.metrics import roc_auc_score

from src import config
from src.data.datasets import build_image_index
from src.data.training_utils import CLASSES, get_evaluation_transform
from src.evaluation.calibrate import PROB_COLUMNS, apply_temperature, fit_temperature
from src.evaluation.fusion_study import combine
from src.explainability.gradcam import (
    FROZEN_ENSEMBLE,
    EnsembleExplainer,
    reshape_transform,
    target_layer,
)
from src.models.factory import create_model

OUTPUT_DIR = config.ROOT / "experiments" / "explainability" / "gradcam_oof"
SEED = 42
DOWNSAMPLE = 8
BORDER = 0.10


def oof_tables(members):
    """Raw OOF probabilities of each member, indexed by image_id."""
    tables = {}
    for name in members:
        path = config.ROOT / "experiments" / "cv" / name / "oof_predictions.csv"
        tables[name] = pd.read_csv(path).set_index("image_id")
    return tables


def fold_parameters(members, tables, weights):
    """Cross-fitted member temperatures and ensemble temperature per fold."""
    member_t = {}
    for name in members:
        calib = json.loads(
            (config.ROOT / "experiments" / "cv" / name / "calibration.json").read_text()
        )
        member_t[name] = {
            int(r["held_out_fold"]): float(r["temperature"])
            for r in calib["crossfit_per_fold"]
        }
    reference = tables[members[0]]
    folds = reference["fold"].to_numpy()
    y = reference["true"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    ens_t = {}
    for fold in sorted(set(folds)):
        fit = folds != fold
        averaged = combine(
            np.stack(
                [
                    apply_temperature(
                        tables[m].loc[reference.index, PROB_COLUMNS].to_numpy(float),
                        member_t[m][fold],
                    )
                    for m in members
                ]
            ),
            weights,
        )
        ens_t[int(fold)] = fit_temperature(y[fit], averaged[fit])
    return member_t, ens_t


class FoldExplainer(EnsembleExplainer):
    """The frozen members' cross-validation models for one fold."""

    def __init__(self, fold, member_t, ens_t, device="cpu"):
        self.device = torch.device(device)
        frozen = json.loads(FROZEN_ENSEMBLE.read_text())["ensemble"]
        self.members = list(frozen["members"])
        self.weights = np.asarray(frozen["weights"], dtype=np.float64)
        self.member_t = {m: member_t[m][fold] for m in self.members}
        self.t_ens = ens_t[fold]
        self.models, self.transforms, self.cams = {}, {}, {}
        for name in self.members:
            path = (
                config.ROOT
                / "experiments"
                / "cv"
                / name
                / f"fold{fold}"
                / "best_model.pt"
            )
            ck = torch.load(path, map_location="cpu", weights_only=False)
            if ck.get("model_name") != name or int(ck.get("fold", -1)) != fold:
                raise RuntimeError(
                    f"{path}: checkpoint does not match {name} fold {fold}"
                )
            if ck.get("classes") != list(CLASSES):
                raise RuntimeError(f"{path}: class order differs")
            model = create_model(name, num_classes=len(CLASSES), pretrained=False)
            model.load_state_dict(ck["model_state_dict"], strict=True)
            model.to(self.device).eval()
            self.models[name] = model
            self.transforms[name] = get_evaluation_transform(name)
            self.cams[name] = GradCAM(
                model=model,
                target_layers=[target_layer(name, model)],
                reshape_transform=reshape_transform(name, model),
            )


def map_statistics(ens_map, common):
    """Concentration and border mass of the ensemble map on the common region."""
    rows = np.where(common.any(axis=1))[0]
    cols = np.where(common.any(axis=0))[0]
    region = np.nan_to_num(ens_map[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1])
    total = region.sum()
    if total <= 0:
        return {"top10_mass": float("nan"), "border_mass": float("nan")}
    flat = np.sort(region.ravel())[::-1]
    top = flat[: max(1, int(0.10 * flat.size))].sum() / total
    h, w = region.shape
    bh, bw = max(1, int(BORDER * h)), max(1, int(BORDER * w))
    inner = region[bh : h - bh, bw : w - bw].sum()
    return {"top10_mass": float(top), "border_mass": float(1 - inner / total)}


def downsample(heat):
    h, w = heat.shape
    small = np.nan_to_num(heat, nan=-1.0)[: h - h % DOWNSAMPLE, : w - w % DOWNSAMPLE]
    small = small.reshape(h // DOWNSAMPLE, DOWNSAMPLE, w // DOWNSAMPLE, DOWNSAMPLE)
    return small.mean(axis=(1, 3)).astype(np.float16)


def sample_images(tables, members, per_fold):
    reference = tables[members[0]].reset_index()
    picks = []
    for fold, group in reference.groupby("fold"):
        n = len(group) if per_fold <= 0 else min(per_fold, len(group))
        picks.append(group.sample(n, random_state=SEED + int(fold)))
    return pd.concat(picks)[["image_id", "fold", "true"]].reset_index(drop=True)


def summarise(table: pd.DataFrame) -> dict:
    wrong = (~table["correct"]).astype(int)
    out = {
        "n_images": int(len(table)),
        "accuracy": float(table["correct"].mean()),
        "map_agreement_mean": float(table["map_agreement"].mean()),
        "map_agreement_correct": float(
            table.loc[table["correct"], "map_agreement"].mean()
        ),
        "map_agreement_wrong": float(
            table.loc[~table["correct"], "map_agreement"].mean()
        ),
        "max_oof_reproduction_error": float(table["oof_max_abs_diff"].max()),
    }
    if 0 < wrong.sum() < len(wrong):
        out["auroc_error"] = {
            "low_map_agreement": float(roc_auc_score(wrong, -table["map_agreement"])),
            "low_confidence": float(roc_auc_score(wrong, -table["confidence"])),
            "vote_disagreement": float(roc_auc_score(wrong, -table["top_votes"])),
        }
        corr = table[["map_agreement", "confidence", "top_votes"]].corr("spearman")
        out["spearman_map_agreement"] = {
            "confidence": float(corr.loc["map_agreement", "confidence"]),
            "top_votes": float(corr.loc["map_agreement", "top_votes"]),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Out-of-fold Grad-CAM.")
    parser.add_argument("--check", action="store_true", help="3 images of fold 0")
    parser.add_argument("--per-fold", type=int, default=300, help="0 = all images")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    frozen = json.loads(FROZEN_ENSEMBLE.read_text())["ensemble"]
    members = list(frozen["members"])
    weights = np.asarray(frozen["weights"], dtype=np.float64)
    tables = oof_tables(members)
    member_t, ens_t = fold_parameters(members, tables, weights)
    index = build_image_index()

    sample = sample_images(tables, members, 3 if args.check else args.per_fold)
    if args.check:
        sample = sample[sample["fold"] == 0]
    elif (OUTPUT_DIR / "oof_gradcam.csv").exists():
        raise FileExistsError(f"{OUTPUT_DIR / 'oof_gradcam.csv'} exists.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for fold, group in sample.groupby("fold"):
        explainer = FoldExplainer(int(fold), member_t, ens_t, args.device)
        maps = {}
        start = time.perf_counter()
        for k, row in enumerate(group.itertuples(), start=1):
            with Image.open(index[row.image_id]) as image:
                image = image.convert("RGB")
                result = explainer.explain(image)
            diffs = [
                np.abs(
                    result["member_probs"][m]
                    - tables[m].loc[row.image_id, PROB_COLUMNS].to_numpy(float)
                ).max()
                for m in members
            ]
            votes = [int(result["member_probs"][m].argmax()) for m in members]
            top_votes = int(np.bincount(votes, minlength=len(CLASSES)).max())
            rows.append(
                {
                    "image_id": row.image_id,
                    "fold": int(fold),
                    "true": row.true,
                    "predicted": result["predicted_class"],
                    "correct": result["predicted_class"] == row.true,
                    "confidence": float(result["ensemble_probs"].max()),
                    "top_votes": top_votes,
                    "map_agreement": result["map_agreement"],
                    **map_statistics(result["ensemble_map"], result["common_region"]),
                    "oof_max_abs_diff": float(max(diffs)),
                }
            )
            maps[row.image_id] = np.stack(
                [downsample(result["ensemble_map"])]
                + [downsample(result["member_maps"][m]) for m in members]
            )
            if args.check:
                print(
                    f"  {row.image_id} ({row.true} -> {result['predicted_class']}, "
                    f"conf {rows[-1]['confidence']:.2f}) agreement "
                    f"{result['map_agreement']:.2f} | OOF reproduction error "
                    f"{max(diffs):.2e}"
                )
            elif k % 50 == 0:
                rate = (time.perf_counter() - start) / k
                print(f"  fold {fold}: {k}/{len(group)} ({rate:.1f} s/image)")
        if not args.check:
            np.savez_compressed(
                OUTPUT_DIR / f"maps_fold{fold}.npz",
                image_ids=np.array(list(maps)),
                maps=np.stack(list(maps.values())),
                layers=np.array(["ensemble", *members]),
            )
        del explainer

    table = pd.DataFrame(rows)
    if args.check:
        worst = table["oof_max_abs_diff"].max()
        status = "CHECK OK" if worst < 1e-2 else "CHECK FAILED: OOF not reproduced"
        print(f"Max OOF reproduction error: {worst:.2e}\n{status}")
        return

    table.to_csv(OUTPUT_DIR / "oof_gradcam.csv", index=False)
    summary = {
        "members": members,
        "per_fold": args.per_fold,
        "seed": SEED,
        "ensemble_temperature_per_fold": ens_t,
        **summarise(table),
    }
    (OUTPUT_DIR / "oof_gradcam_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
