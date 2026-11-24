"""Grad-CAM for the frozen Stage 3 ensemble (Stage 4, visual attribution).

For one image, each of the five frozen ensemble members produces a Grad-CAM map
for the class the ENSEMBLE predicts. Every map is mapped back to the original
image (600 x 450), because the members see slightly different centre crops:
timm evaluation resizes the shorter side to floor(input_size / crop_pct) and
then crops input_size x input_size from the centre. The ensemble map is the
equal-weight mean of the member maps on the region all members see (the same
equal weights as the frozen ensemble).

Target layers (last feature map of each member):
  densenet201  features          1920 x 7 x 7
  xception     act4              2048 x 10 x 10
  vit          blocks[-1].norm1  196 patch tokens -> 14 x 14
  vit_hybrid   blocks[-1].norm1  196 patch tokens -> 14 x 14
  swinv2       layers[-1]        8 x 8 x 768 (channels last) -> 768 x 8 x 8

Run on development images only while the method is being set up:
    python -m src.explainability.gradcam --check
    python -m src.explainability.gradcam --examples 14
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from src import config
from src.data.datasets import build_image_index
from src.data.training_utils import CLASSES, get_evaluation_transform
from src.data.transforms import get_data_config
from src.evaluation.calibrate import apply_temperature
from src.evaluation.evaluate_test import load_final_model, load_frozen_settings

FROZEN_ENSEMBLE = config.ROOT / "configs" / "frozen_ensemble.json"
OUTPUT_DIR = config.ROOT / "experiments" / "explainability" / "gradcam_examples"
SEED = 42


# ---------------------------------------------------------------- targets


def target_layer(name: str, model: torch.nn.Module) -> torch.nn.Module:
    if name == "densenet201":
        return model.features
    if name == "xception":
        return model.act4
    if name in ("vit", "vit_hybrid"):
        return model.blocks[-1].norm1
    if name == "swinv2":
        return model.layers[-1]
    raise ValueError(f"No Grad-CAM target defined for {name}")


def reshape_transform(name: str, model: torch.nn.Module):
    """Turn transformer activations into (batch, channels, height, width)."""
    if name in ("vit", "vit_hybrid"):
        prefix = int(getattr(model, "num_prefix_tokens", 1))

        def tokens_to_grid(tensor):
            tokens = tensor[:, prefix:, :]
            side = int(math.isqrt(tokens.shape[1]))
            if side * side != tokens.shape[1]:
                raise RuntimeError(f"{name}: {tokens.shape[1]} tokens are not a square")
            return tokens.reshape(tensor.shape[0], side, side, -1).permute(0, 3, 1, 2)

        return tokens_to_grid
    if name == "swinv2":
        return lambda tensor: tensor.permute(0, 3, 1, 2)
    return None


def crop_box(name: str, width: int, height: int):
    """Square region of the original image that the model actually sees."""
    data = get_data_config(name)
    size = int(data["input_size"][-1])
    if data.get("crop_mode", "center") != "center":
        raise RuntimeError(f"{name}: only centre crops are supported")
    scale_size = math.floor(size / data["crop_pct"])
    side = size * min(width, height) / scale_size
    left, top = (width - side) / 2, (height - side) / 2
    return left, top, side


# ---------------------------------------------------------------- explainer


class EnsembleExplainer:
    """Frozen members, their transforms and Grad-CAM objects."""

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        frozen = json.loads(FROZEN_ENSEMBLE.read_text())["ensemble"]
        self.members = list(frozen["members"])
        self.weights = np.asarray(frozen["weights"], dtype=np.float64)
        self.member_t = {
            m: float(frozen["member_temperatures"][m]) for m in self.members
        }
        self.t_ens = float(frozen["ensemble_temperature"])
        self.mel_threshold = frozen["mel_threshold"]
        self.models, self.transforms, self.cams = {}, {}, {}
        for name in self.members:
            settings_all, settings, _, _ = load_frozen_settings(name)
            model = load_final_model(name, settings_all, settings, self.device)
            model.eval()
            self.models[name] = model
            self.transforms[name] = get_evaluation_transform(name)
            self.cams[name] = GradCAM(
                model=model,
                target_layers=[target_layer(name, model)],
                reshape_transform=reshape_transform(name, model),
            )

    def predict(self, image: Image.Image):
        """Raw member probabilities and the frozen ensemble probabilities."""
        raw = {}
        for name in self.members:
            x = self.transforms[name](image.copy()).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.models[name](x).float().cpu().numpy().astype(np.float64)
            shifted = logits - logits.max(axis=1, keepdims=True)
            raw[name] = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
        calibrated = [apply_temperature(raw[m], self.member_t[m]) for m in self.members]
        averaged = np.tensordot(self.weights, np.stack(calibrated), axes=1)
        ensemble = apply_temperature(averaged, self.t_ens)[0]
        return {m: p[0] for m, p in raw.items()}, ensemble

    def explain(self, image: Image.Image, target_class: int | None = None) -> dict:
        """Member and ensemble Grad-CAM maps in original image coordinates."""
        member_probs, ensemble = self.predict(image)
        predicted = int(ensemble.argmax())
        target = predicted if target_class is None else int(target_class)
        width, height = image.size

        maps, coverage = {}, np.zeros((height, width), dtype=int)
        for name in self.members:
            x = self.transforms[name](image.copy()).unsqueeze(0).to(self.device)
            cam = self.cams[name](
                input_tensor=x, targets=[ClassifierOutputTarget(target)]
            )
            cam = np.asarray(cam[0], dtype=np.float32)
            left, top, side = crop_box(name, width, height)
            full = np.full((height, width), np.nan, dtype=np.float32)
            x0, y0 = round(left), round(top)
            x1, y1 = min(width, round(left + side)), min(height, round(top + side))
            patch = Image.fromarray(cam).resize((x1 - x0, y1 - y0), Image.BILINEAR)
            full[y0:y1, x0:x1] = np.asarray(patch, dtype=np.float32)
            maps[name] = full
            coverage += ~np.isnan(full)

        common = coverage == len(self.members)
        stack = np.stack([maps[m] for m in self.members])
        ens_map = np.full((height, width), np.nan, dtype=np.float32)
        ens_map[common] = np.tensordot(self.weights, stack[:, common], axes=1)
        values = ens_map[common]
        if values.size and values.max() > values.min():
            ens_map[common] = (values - values.min()) / (values.max() - values.min())

        flat = {m: maps[m][common] for m in self.members}
        pairs = [
            np.corrcoef(flat[a], flat[b])[0, 1]
            for i, a in enumerate(self.members)
            for b in self.members[i + 1 :]
            if flat[a].std() > 0 and flat[b].std() > 0
        ]
        return {
            "predicted_class": CLASSES[predicted],
            "target_class": CLASSES[target],
            "ensemble_probs": ensemble,
            "member_probs": member_probs,
            "member_maps": maps,
            "ensemble_map": ens_map,
            "common_region": common,
            "map_agreement": float(np.mean(pairs)) if pairs else float("nan"),
        }


# ---------------------------------------------------------------- figures


def save_figure(image, result, true_label, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["ensemble", *result["member_maps"]]
    fig, axes = plt.subplots(1, len(names) + 1, figsize=(3 * (len(names) + 1), 3.2))
    rgb = np.asarray(image.convert("RGB"))
    axes[0].imshow(rgb)
    axes[0].set_title(f"true: {true_label}", fontsize=9)
    for ax, name in zip(axes[1:], names, strict=True):
        heat = (
            result["ensemble_map"]
            if name == "ensemble"
            else result["member_maps"][name]
        )
        ax.imshow(rgb)
        ax.imshow(np.ma.masked_invalid(heat), cmap="jet", alpha=0.45, vmin=0, vmax=1)
        if name == "ensemble":
            p = result["ensemble_probs"].max()
            title = f"ensemble: {result['predicted_class']} ({p:.2f})"
        else:
            probs = result["member_probs"][name]
            title = f"{name}: {CLASSES[int(probs.argmax())]} ({probs.max():.2f})"
        ax.set_title(title, fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(
        f"{path.stem} | Grad-CAM for '{result['target_class']}' | "
        f"member map agreement r = {result['map_agreement']:.2f}",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def development_sample(n: int) -> pd.DataFrame:
    """Up to n development images, spread over the seven classes (seeded)."""
    dev = pd.read_csv(config.ROOT / "data" / "splits" / "development.csv")
    per_class = max(1, n // len(CLASSES))
    picks = [
        group.sample(min(per_class, len(group)), random_state=SEED)
        for _, group in dev.groupby("dx")
    ]
    return pd.concat(picks).head(n).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Grad-CAM for the frozen ensemble.")
    parser.add_argument("--check", action="store_true", help="one image, print shapes")
    parser.add_argument(
        "--examples", type=int, default=0, help="save n example figures"
    )
    parser.add_argument("--device", default="cpu", help="cpu (default) or mps")
    args = parser.parse_args()

    explainer = EnsembleExplainer(args.device)
    index = build_image_index()

    if args.check:
        sample = development_sample(1)
        row = sample.iloc[0]
        with Image.open(index[row["image_id"]]) as image:
            image = image.convert("RGB")
            result = explainer.explain(image)
        print(f"Image {row['image_id']} ({row['dx']}), size {image.size}")
        print(f"Ensemble prediction: {result['predicted_class']}")
        for name, heat in result["member_maps"].items():
            left, top, side = crop_box(name, *image.size)
            print(
                f"  {name:12s} crop x={left:5.1f} y={top:5.1f} side={side:5.1f} | "
                f"map range {np.nanmin(heat):.2f}-{np.nanmax(heat):.2f} | "
                f"predicts {CLASSES[int(result['member_probs'][name].argmax())]}"
            )
        print(
            f"Region seen by all members: {result['common_region'].mean():.1%} of image"
        )
        print(f"Member map agreement (mean pairwise r): {result['map_agreement']:.3f}")
        print("CHECK OK")

    if args.examples:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        rows = []
        for row in development_sample(args.examples).itertuples():
            with Image.open(index[row.image_id]) as image:
                image = image.convert("RGB")
                result = explainer.explain(image)
            save_figure(image, result, row.dx, OUTPUT_DIR / f"{row.image_id}.png")
            rows.append(
                {
                    "image_id": row.image_id,
                    "true": row.dx,
                    "predicted": result["predicted_class"],
                    "confidence": float(result["ensemble_probs"].max()),
                    "map_agreement": result["map_agreement"],
                }
            )
            print(f"  {row.image_id} ({row.dx} -> {result['predicted_class']}) saved")
        pd.DataFrame(rows).to_csv(OUTPUT_DIR / "examples.csv", index=False)
        print(f"Saved {len(rows)} figures to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
