"""Train the final models on the full development set (Phase 2, Task 6).

All settings are read from configs/frozen_phase2b.json, which was committed before
the test set was used. Each model is trained once on all 8,011 development images
for its frozen number of epochs (1 head-only warm-up epoch, then full fine-tuning),
without validation or early stopping. The last epoch is kept.

Run:
    python -m src.training.train_final --model xception
    python -m src.training.train_final --model vit --smoke   # quick pipeline check
"""

import argparse
import json
import time
from datetime import UTC, datetime

import torch
from torch import nn

from src import config
from src.data.datasets import make_development_loader
from src.data.training_utils import CLASSES
from src.data.transforms import MODEL_NAMES
from src.models.factory import create_model, parameter_groups
from src.training.train import (
    get_device,
    set_seed,
    set_trainable_layers,
    train_one_epoch,
)

FROZEN_CONFIG = config.ROOT / "configs" / "frozen_phase2b.json"
EXPECTED_DEVELOPMENT_IMAGES = 8011


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Final training on the development set."
    )
    parser.add_argument("--model", required=True, choices=sorted(MODEL_NAMES))
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="2 epochs x 3 batches, saved separately; only checks the pipeline.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    frozen = json.loads(FROZEN_CONFIG.read_text(encoding="utf-8"))
    common = frozen["common_training"]
    settings = frozen["models"][args.model]

    epochs = 2 if args.smoke else settings["final_epochs"]
    freeze_epochs = common["head_warmup_epochs"]
    if not 0 <= freeze_epochs < epochs:
        raise ValueError(
            f"Invalid training schedule: epochs={epochs}, "
            f"warm-up epochs={freeze_epochs}"
        )
    max_batches = 3 if args.smoke else None

    output_dir = config.ROOT / "experiments" / "final" / args.model
    if args.smoke:
        output_dir = config.ROOT / "experiments" / "final" / "smoke" / args.model
    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_dir}. "
            "Inspect it before starting another training run."
        )

    output_dir.mkdir(parents=True, exist_ok=False)

    set_seed(common["seed"])
    device = get_device()

    print("\n========== HAM10000 FINAL TRAINING ==========")
    print(f"Model: {args.model} ({settings['timm_name']})")
    print(f"Device: {device}")
    print(f"Epochs: {epochs} (warm-up {freeze_epochs})")
    print(f"Batch size: {settings['batch_size']}")
    print(f"Smoke run: {args.smoke}")

    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else (4 if args.model == "xception" else 2)
    )

    loader, class_weights = make_development_loader(
        args.model,
        batch_size=settings["batch_size"],
        num_workers=num_workers,
    )
    n_images = len(loader.dataset)
    if n_images != EXPECTED_DEVELOPMENT_IMAGES:
        raise RuntimeError(
            f"Expected {EXPECTED_DEVELOPMENT_IMAGES} development images, "
            f"found {n_images}."
        )
    print(f"Development images: {n_images}")
    print(f"Class weights: {[round(w, 3) for w in class_weights.tolist()]}")

    model = create_model(
        args.model,
        num_classes=len(CLASSES),
        pretrained=True,
        drop_rate=common["drop_rate"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        parameter_groups(
            model,
            backbone_lr=settings["backbone_lr"],
            head_lr=settings["head_lr"],
            weight_decay=common["weight_decay"],
        )
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    history = []
    start = time.perf_counter()
    for epoch in range(epochs):
        freeze_backbone = epoch < freeze_epochs
        set_trainable_layers(model, freeze_backbone=freeze_backbone)
        stage = "head_warmup" if freeze_backbone else "finetuning"

        print(f"\n========== EPOCH {epoch + 1}/{epochs} ({stage}) ==========")
        stats = train_one_epoch(
            model, loader, criterion, optimizer, device, max_batches=max_batches
        )
        history.append({"epoch": epoch + 1, "stage": stage, **stats})
        print(
            f"Training loss: {stats['train_loss']:.4f} | "
            f"{stats['train_images_per_second']:.1f} img/s"
        )

    total_minutes = (time.perf_counter() - start) / 60

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": args.model,
            "timm_model_name": settings["timm_name"],
            "classes": list(CLASSES),
            "epochs": epochs,
            "frozen_config": frozen,
            "smoke": args.smoke,
        },
        output_dir / "final_model.pt",
    )
    (output_dir / "history.json").write_text(json.dumps(history, indent=2))
    summary = {
        "model": args.model,
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "epochs": epochs,
        "development_images": n_images,
        "final_train_loss": history[-1]["train_loss"],
        "total_minutes": round(total_minutes, 1),
        "smoke": args.smoke,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n========== FINAL TRAINING COMPLETE ==========")
    print(f"Final training loss: {history[-1]['train_loss']:.4f}")
    print(f"Total time: {total_minutes:.1f} min")
    print(f"Saved: {output_dir}")
    if args.smoke:
        print("NOTE: smoke run only (experiments/final/smoke/), not a final model.")


if __name__ == "__main__":
    main()
