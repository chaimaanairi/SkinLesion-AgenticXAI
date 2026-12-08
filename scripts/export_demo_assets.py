"""Export Grad-CAM pictures for the curated Jury Demo cases (run once, on the Mac).

The Jury Demo must work without loading the models. This script runs the live
pipeline once for each case in app/demo_cases.json with the same final models
that built the Stage 5 packages, checks that the decision matches the saved
package, and saves the Grad-CAM panel to app/assets/demo/<image_id>_gradcam.png.

Run from the project root:
    python -m scripts.export_demo_assets            # device mps
    python -m scripts.export_demo_assets --device cpu
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src import config
from src.agent.case_package import CaseBuilder
from src.data.datasets import build_image_index

MEMBERS = {"densenet201": "DenseNet201", "swinv2": "Swin V2", "vit": "ViT",
           "vit_hybrid": "ViT-hybrid", "xception": "Xception"}
OUT = config.ROOT / "app" / "assets" / "demo"
PACKAGES = config.ROOT / "experiments" / "agent" / "stage5" / "packages"


def figure(image, maps, package):
    rgb = np.asarray(image.convert("RGB"))
    panels = [("Ensemble", maps["ensemble"])] + [(MEMBERS.get(m, m), h) for m, h in maps["members"].items()]
    votes = {MEMBERS.get(m, m): v for m, v in package["member_votes"].items()}
    fig, axes = plt.subplots(1, len(panels) + 1, figsize=(3 * (len(panels) + 1), 3.3), facecolor="#F7F3EA")
    axes[0].imshow(rgb)
    axes[0].set_title("Image", fontsize=10, color="#1F2430")
    axes[0].axis("off")
    for ax, (name, heat) in zip(axes[1:], panels, strict=True):
        ax.imshow(rgb)
        ax.imshow(np.ma.masked_invalid(heat), cmap="inferno", alpha=0.5, vmin=0, vmax=1)
        ax.set_title(name if name == "Ensemble" else f"{name} · {votes.get(name, '')}", fontsize=10, color="#1F2430")
        ax.axis("off")
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    cases = json.loads((config.ROOT / "app" / "demo_cases.json").read_text())["cases"]
    OUT.mkdir(parents=True, exist_ok=True)
    index = build_image_index()
    builder = CaseBuilder(fold=None, device=args.device, load_gallery=False)
    for c in cases:
        image_id = c["id"]
        saved = json.loads((PACKAGES / f"{image_id}.json").read_text())
        with Image.open(index[image_id]) as im:
            image = im.convert("RGB")
        package, maps = builder.build(image, image_id=image_id)
        same = package["decision"]["class"] == saved["decision"]["class"]
        fig = figure(image, maps, package)
        path = OUT / f"{image_id}_gradcam.png"
        fig.savefig(path, dpi=130, facecolor=fig.get_facecolor(), bbox_inches="tight")
        plt.close(fig)
        print(f"{image_id}: decision {package['decision']['class']} "
              f"({'matches' if same else 'DIFFERS FROM'} saved package) -> {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
