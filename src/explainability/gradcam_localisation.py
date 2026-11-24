"""Localisation of the out-of-fold Grad-CAM maps on the HAM10000 lesion masks.

Uses the maps saved by gradcam_oof.py (1/8 resolution, original image
coordinates) and the official HAM10000 lesion segmentations (Harvard Dataverse,
doi:10.7910/DVN/DBW86T). No model is run.

Per image, for the ensemble map and each member map:
  lesion_energy  share of the map's total activation that lies on the lesion
  lesion_area    share of the analysed region covered by the lesion
                 (the lesion_energy a uniform map would get)
  enrichment     lesion_energy / lesion_area (> 1: the map prefers the lesion)
  pointing_hit   the map's maximum lies on the lesion

The analysed region is the area where the ensemble map is defined (seen by all
members), shrunk by one block so that blocks straddling its edge are left out.
Member maps are analysed on the same region, so all maps are comparable.

Run:
    python -m src.explainability.gradcam_localisation
"""

import json

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

from src import config

DOWNSAMPLE = 8  # must match gradcam_oof.py
OOF_DIR = config.ROOT / "experiments" / "explainability" / "gradcam_oof"
MASK_DIR = config.ROOT / "data" / "external" / "ham10000_masks"
OUTPUT_DIR = config.ROOT / "experiments" / "explainability" / "gradcam_localisation"
SMALL_LESION = 0.25


def mask_index() -> dict:
    """image_id -> mask path (macOS '._' metadata files are skipped)."""
    index = {}
    for path in MASK_DIR.rglob("*_segmentation.png"):
        if path.name.startswith("._"):
            continue
        index[path.name.removesuffix("_segmentation.png")] = path
    return index


def mask_blocks(path, shape) -> np.ndarray:
    """Lesion fraction of every DOWNSAMPLE x DOWNSAMPLE block."""
    h, w = shape
    with Image.open(path) as image:
        mask = np.asarray(image.convert("L")) > 127
    if mask.shape[0] // DOWNSAMPLE != h or mask.shape[1] // DOWNSAMPLE != w:
        raise RuntimeError(
            f"{path.name}: mask {mask.shape} does not match maps {shape}"
        )
    mask = mask[: h * DOWNSAMPLE, : w * DOWNSAMPLE].astype(np.float32)
    return mask.reshape(h, DOWNSAMPLE, w, DOWNSAMPLE).mean(axis=(1, 3))


def analysed_region(ensemble_map: np.ndarray) -> np.ndarray:
    """Blocks where the map is defined, minus a one-block margin."""
    valid = ensemble_map >= 0  # undefined blocks were stored as -1
    inner = valid.copy()
    inner[1:, :] &= valid[:-1, :]
    inner[:-1, :] &= valid[1:, :]
    inner[:, 1:] &= valid[:, :-1]
    inner[:, :-1] &= valid[:, 1:]
    return inner


def localisation(heat, lesion, region) -> dict:
    values = np.clip(heat[region].astype(np.float64), 0, None)
    fraction = lesion[region].astype(np.float64)
    area = float(fraction.mean()) if fraction.size else float("nan")
    total = values.sum()
    if total <= 0:
        energy, hit = float("nan"), float("nan")
    else:
        energy = float((values * fraction).sum() / total)
        hit = float(fraction[values.argmax()] >= 0.5)
    return {
        "lesion_energy": energy,
        "lesion_area": area,
        "enrichment": energy / area if area > 0 else float("nan"),
        "pointing_hit": hit,
    }


def layer_summary(group: pd.DataFrame) -> dict:
    ok = group["lesion_energy"].notna()
    g = group[ok]
    wrong = (~g["correct"]).astype(int)
    out = {
        "n_images": len(g),
        "lesion_energy_mean": float(g["lesion_energy"].mean()),
        "lesion_area_mean": float(g["lesion_area"].mean()),
        "enrichment_median": float(g["enrichment"].median()),
        "share_prefers_lesion": float((g["enrichment"] > 1).mean()),
        "pointing_rate": float(g["pointing_hit"].mean()),
        "lesion_energy_correct": float(g.loc[g["correct"], "lesion_energy"].mean()),
        "lesion_energy_wrong": float(g.loc[~g["correct"], "lesion_energy"].mean()),
        "pointing_rate_correct": float(g.loc[g["correct"], "pointing_hit"].mean()),
        "pointing_rate_wrong": float(g.loc[~g["correct"], "pointing_hit"].mean()),
    }
    if 0 < wrong.sum() < len(wrong):
        out["auroc_error_low_lesion_energy"] = float(
            roc_auc_score(wrong, -g["lesion_energy"])
        )
        out["auroc_error_low_enrichment"] = float(
            roc_auc_score(wrong, -g["enrichment"])
        )
    return out


def main() -> None:
    if (OUTPUT_DIR / "localisation_summary.json").exists():
        raise FileExistsError(f"{OUTPUT_DIR / 'localisation_summary.json'} exists.")

    oof = pd.read_csv(OOF_DIR / "oof_gradcam.csv").set_index("image_id")
    masks = mask_index()
    print(f"Masks found: {len(masks)}")

    rows = []
    for path in sorted(OOF_DIR.glob("maps_fold*.npz")):
        data = np.load(path)
        layers = [str(x) for x in data["layers"]]
        for image_id, maps in zip(data["image_ids"], data["maps"], strict=True):
            image_id = str(image_id)
            if image_id not in masks:
                raise RuntimeError(f"No lesion mask for {image_id}")
            maps = maps.astype(np.float32)
            region = analysed_region(maps[0])
            lesion = mask_blocks(masks[image_id], maps.shape[1:])
            info = oof.loc[image_id]
            for layer, heat in zip(layers, maps, strict=True):
                rows.append(
                    {
                        "image_id": image_id,
                        "layer": layer,
                        "fold": int(info["fold"]),
                        "true": info["true"],
                        "predicted": info["predicted"],
                        "correct": bool(info["correct"]),
                        "confidence": float(info["confidence"]),
                        **localisation(heat, lesion, region),
                    }
                )
    table = pd.DataFrame(rows)
    n_images = table["image_id"].nunique()
    if n_images != len(oof):
        raise RuntimeError(
            f"{n_images} images with maps, {len(oof)} in oof_gradcam.csv"
        )

    ensemble = table[table["layer"] == "ensemble"]
    small = ensemble[ensemble["lesion_area"] < SMALL_LESION]
    by_class = (
        ensemble.groupby("true")
        .agg(
            n=("image_id", "size"),
            error_rate=("correct", lambda s: 1 - s.mean()),
            lesion_area=("lesion_area", "mean"),
            lesion_energy=("lesion_energy", "mean"),
            enrichment_median=("enrichment", "median"),
            pointing_rate=("pointing_hit", "mean"),
        )
        .round(3)
    )
    summary = {
        "masks": "HAM10000 lesion segmentations, doi:10.7910/DVN/DBW86T",
        "maps": "gradcam_oof.py, 1/8 resolution, out-of-fold models",
        "layers": {
            layer: layer_summary(group)
            for layer, group in table.groupby("layer", sort=False)
        },
        "ensemble_by_class": by_class.to_dict(orient="index"),
        f"ensemble_lesions_below_{SMALL_LESION}": layer_summary(small),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / "localisation.csv", index=False)
    (OUTPUT_DIR / "localisation_summary.json").write_text(json.dumps(summary, indent=2))

    print(
        f"\n{n_images} images, lesion area in analysed region: "
        f"mean {ensemble['lesion_area'].mean():.2f}"
    )
    print(
        f"{'map':12s} {'on lesion':>9s} {'uniform':>8s} {'enrich.':>8s} "
        f"{'prefers':>8s} {'pointing':>8s} {'AUROC err':>9s}"
    )
    for layer, s in summary["layers"].items():
        print(
            f"{layer:12s} {s['lesion_energy_mean']:9.3f} {s['lesion_area_mean']:8.3f} "
            f"{s['enrichment_median']:8.2f} {s['share_prefers_lesion']:8.2f} "
            f"{s['pointing_rate']:8.2f} {s.get('auroc_error_low_lesion_energy', float('nan')):9.3f}"
        )
    e = summary["layers"]["ensemble"]
    print(
        f"\nEnsemble, correct vs wrong: on lesion {e['lesion_energy_correct']:.3f} vs "
        f"{e['lesion_energy_wrong']:.3f} | pointing {e['pointing_rate_correct']:.2f} vs "
        f"{e['pointing_rate_wrong']:.2f}"
    )
    s = summary[f"ensemble_lesions_below_{SMALL_LESION}"]
    print(
        f"Small lesions (< {SMALL_LESION:.0%} of region, n={s['n_images']}): on lesion "
        f"{s['lesion_energy_mean']:.3f} vs uniform {s['lesion_area_mean']:.3f}, "
        f"pointing {s['pointing_rate']:.2f}"
    )
    print("\nEnsemble by true class:")
    print(by_class.to_string())


if __name__ == "__main__":
    main()
