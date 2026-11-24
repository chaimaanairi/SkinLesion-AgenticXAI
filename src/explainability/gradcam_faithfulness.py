"""Faithfulness of the ensemble Grad-CAM maps: deletion and insertion tests.

For a seeded subset of development images (per fold, explained by the
out-of-fold models exactly as in gradcam_oof.py), the region all members see is
divided into BLOCK x BLOCK pixel blocks. Blocks are ranked by the mean ensemble
map in three orders:
  gradcam  most important first (MoRF)
  reverse  least important first (LeRF), a control with the same spatial
           structure (contiguous regions, the lesion removed as one piece)
  random   a random order (scattered blocks; a weaker control, because many
           small blurred patches create edges the models never saw)

  Deletion:  blocks are replaced by a blurred copy of the image in that order.
             A faithful map makes the probability of the predicted class fall
             faster for gradcam than for reverse (lower area under the curve).
  Insertion: start with all blocks blurred and restore them in that order.
             A faithful map makes the probability rise faster (higher AUC).

The probability is the cross-fitted ensemble probability of the class the
ensemble predicts on the intact image. Pixels outside the analysed blocks are
never changed, so deletion at 0% and insertion at 100% are the intact image.
Curves are sampled at FRACTIONS of the blocks; AUC uses the trapezoid rule.

Run:
    python -m src.explainability.gradcam_faithfulness --check
    python -m src.explainability.gradcam_faithfulness --per-fold 40
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from scipy.stats import wilcoxon

from src import config
from src.data.datasets import build_image_index
from src.data.training_utils import CLASSES
from src.evaluation.calibrate import apply_temperature
from src.explainability.gradcam import FROZEN_ENSEMBLE
from src.explainability.gradcam_oof import (
    FoldExplainer,
    fold_parameters,
    oof_tables,
)

OOF_DIR = config.ROOT / "experiments" / "explainability" / "gradcam_oof"
OUTPUT_DIR = config.ROOT / "experiments" / "explainability" / "gradcam_faithfulness"
BLOCK = 16
BLUR_RADIUS = 10
FRACTIONS = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0])
SEED = 42
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def predict_batch(explainer, images) -> np.ndarray:
    """Cross-fitted ensemble probabilities for a list of PIL images."""
    calibrated = []
    for name in explainer.members:
        x = torch.stack([explainer.transforms[name](im) for im in images])
        with torch.no_grad():
            logits = explainer.models[name](x.to(explainer.device))
        logits = logits.float().cpu().numpy().astype(np.float64)
        shifted = logits - logits.max(axis=1, keepdims=True)
        raw = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
        calibrated.append(apply_temperature(raw, explainer.member_t[name]))
    averaged = np.tensordot(explainer.weights, np.stack(calibrated), axes=1)
    return apply_temperature(averaged, explainer.t_ens)


def ranked_blocks(ensemble_map, common, rng):
    """Blocks fully inside the common region in the three orders."""
    h, w = common.shape
    rows, cols = h // BLOCK, w // BLOCK

    def blocks(a):
        return (
            a[: rows * BLOCK, : cols * BLOCK]
            .reshape(rows, BLOCK, cols, BLOCK)
            .mean(axis=(1, 3))
        )

    inside = blocks(common.astype(np.float32)) >= 0.999
    scores = blocks(np.nan_to_num(ensemble_map))[inside]
    positions = np.argwhere(inside)
    by_cam = positions[np.argsort(-scores, kind="stable")]
    by_random = positions[rng.permutation(len(positions))]
    return {"gradcam": by_cam, "reverse": by_cam[::-1], "random": by_random}


def compose(base: np.ndarray, source: np.ndarray, blocks) -> np.ndarray:
    out = base.copy()
    for r, c in blocks:
        sl = (slice(r * BLOCK, (r + 1) * BLOCK), slice(c * BLOCK, (c + 1) * BLOCK))
        out[sl] = source[sl]
    return out


ORDERS = ("gradcam", "reverse", "random")


def curves(explainer, image, orders, target) -> np.ndarray:
    """Probability curves, shape (order: ORDERS, test: deletion/insertion, F)."""
    original = np.asarray(image)
    blurred = np.asarray(image.filter(ImageFilter.GaussianBlur(BLUR_RADIUS)))
    blurred = compose(original, blurred, orders["gradcam"])  # analysed blocks only
    counts = np.round(FRACTIONS * len(orders["gradcam"])).astype(int)
    batch = []
    for order in (orders[name] for name in ORDERS):
        batch += [compose(original, blurred, order[:k]) for k in counts]  # deletion
        batch += [compose(blurred, original, order[:k]) for k in counts]  # insertion
    probs = predict_batch(explainer, [Image.fromarray(a) for a in batch])[:, target]
    return probs.reshape(len(ORDERS), 2, len(FRACTIONS))


def sample(per_fold: int) -> pd.DataFrame:
    table = pd.read_csv(OOF_DIR / "oof_gradcam.csv")
    picks = [
        g.sample(min(per_fold, len(g)), random_state=SEED + int(fold))
        for fold, g in table.groupby("fold")
    ]
    return pd.concat(picks).reset_index(drop=True)


def paired(cam, control, better_low: bool) -> dict:
    diff = cam - control
    return {
        "gradcam_mean": float(cam.mean()),
        "control_mean": float(control.mean()),
        "mean_difference": float(diff.mean()),
        "share_gradcam_better": float(
            ((diff < 0) if better_low else (diff > 0)).mean()
        ),
        "wilcoxon_p": float(wilcoxon(cam, control).pvalue) if len(cam) > 5 else None,
    }


def compare(table: pd.DataFrame) -> dict:
    out = {}
    for control in ("reverse", "random"):
        out[f"deletion_vs_{control}"] = paired(
            table["del_gradcam"], table[f"del_{control}"], better_low=True
        )
        out[f"insertion_vs_{control}"] = paired(
            table["ins_gradcam"], table[f"ins_{control}"], better_low=False
        )
    return out


def summarise(table: pd.DataFrame) -> dict:
    out = {
        "n_images": len(table),
        "max_intact_check_error": float(table["intact_check_error"].max()),
        "all": compare(table),
    }
    for label, group in (
        ("correct", table[table["correct"]]),
        ("wrong", table[~table["correct"]]),
    ):
        if len(group) > 5:
            out[label] = compare(group)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Deletion/insertion faithfulness.")
    parser.add_argument("--check", action="store_true", help="2 images of fold 0")
    parser.add_argument("--per-fold", type=int, default=40)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if not args.check and (OUTPUT_DIR / "faithfulness_summary.json").exists():
        raise FileExistsError(f"{OUTPUT_DIR / 'faithfulness_summary.json'} exists.")

    frozen = json.loads(FROZEN_ENSEMBLE.read_text())["ensemble"]
    members = list(frozen["members"])
    weights = np.asarray(frozen["weights"], dtype=np.float64)
    member_t, ens_t = fold_parameters(members, oof_tables(members), weights)
    index = build_image_index()

    chosen = sample(2 if args.check else args.per_fold)
    if args.check:
        chosen = chosen[chosen["fold"] == 0]

    rows, all_curves = [], []
    for fold, group in chosen.groupby("fold"):
        explainer = FoldExplainer(int(fold), member_t, ens_t, args.device)
        start = time.perf_counter()
        for k, row in enumerate(group.itertuples(), start=1):
            rng = np.random.default_rng(SEED + k + 1000 * int(fold))
            with Image.open(index[row.image_id]) as image:
                image = image.convert("RGB")
                result = explainer.explain(image)
                target = CLASSES.index(result["predicted_class"])
                orders = ranked_blocks(
                    result["ensemble_map"], result["common_region"], rng
                )
                c = curves(explainer, image, orders, target)
            intact = float(result["ensemble_probs"][target])
            rows.append(
                {
                    "image_id": row.image_id,
                    "fold": int(fold),
                    "true": row.true,
                    "predicted": result["predicted_class"],
                    "correct": result["predicted_class"] == row.true,
                    "p_intact": intact,
                    "intact_check_error": max(
                        abs(c[0, 0, 0] - intact), abs(c[0, 1, -1] - intact)
                    ),
                    "n_blocks": len(orders["gradcam"]),
                    **{
                        f"{test}_{name}": float(_trapezoid(c[i, j], FRACTIONS))
                        for i, name in enumerate(ORDERS)
                        for j, test in enumerate(("del", "ins"))
                    },
                }
            )
            all_curves.append(c)
            if args.check:
                r = rows[-1]
                print(
                    f"  {row.image_id} ({row.true} -> {r['predicted']}, p {intact:.2f}, "
                    f"{r['n_blocks']} blocks, {time.perf_counter() - start:.0f} s)\n"
                    f"    deletion  AUC gradcam {r['del_gradcam']:.3f} | reverse "
                    f"{r['del_reverse']:.3f} | random {r['del_random']:.3f}\n"
                    f"    insertion AUC gradcam {r['ins_gradcam']:.3f} | reverse "
                    f"{r['ins_reverse']:.3f} | random {r['ins_random']:.3f}"
                    f"  (intact check {r['intact_check_error']:.1e})"
                )
                start = time.perf_counter()
            elif k % 10 == 0:
                rate = (time.perf_counter() - start) / k
                print(f"  fold {fold}: {k}/{len(group)} ({rate:.1f} s/image)")
        del explainer

    table = pd.DataFrame(rows)
    if args.check:
        worst = table["intact_check_error"].max()
        print(f"Intact-image check: {worst:.1e}")
        print(
            "CHECK OK"
            if worst < 1e-3
            else "CHECK FAILED: curves do not start at the prediction"
        )
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / "faithfulness.csv", index=False)
    stacked = np.stack(all_curves)
    np.savez_compressed(
        OUTPUT_DIR / "curves.npz",
        image_ids=table["image_id"].to_numpy(),
        curves=stacked,
        fractions=FRACTIONS,
        axes=np.array(
            [f"order: {'/'.join(ORDERS)}", "test: deletion/insertion", "fraction"]
        ),
    )
    summary = {
        "per_fold": args.per_fold,
        "seed": SEED,
        "block_px": BLOCK,
        "blur_radius": BLUR_RADIUS,
        "fractions": FRACTIONS.tolist(),
        "mean_curves": {
            f"{test}_{name}": stacked[:, i, j].mean(axis=0).round(4).tolist()
            for i, name in enumerate(ORDERS)
            for j, test in enumerate(("deletion", "insertion"))
        },
        **summarise(table),
    }
    (OUTPUT_DIR / "faithfulness_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
