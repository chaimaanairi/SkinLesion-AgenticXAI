"""Unified HAM10000 training for the CNN and transformer candidate models.

Phase 2 - Model training and cross-validation.

Models: xception, inceptionv3, densenet201 (CNN);
        vit, vit_hybrid, dinov2, swinv2 (transformer).

Examples:
    python -m src.training.train --model xception --fold 0 --smoke
    python -m src.training.train --model densenet201 --fold 0 --smoke \
        --backbone-lr 1e-4 --head-lr 1e-3
    python -m src.training.train --model swinv2 --fold 0 --smoke

The held-out HAM10000 test set is never loaded by this script.
Model selection uses validation macro-F1 exclusively.
Checkpoints store model weights only (training is never resumed).
"""

import argparse
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src import config
from src.data.datasets import make_cv_loaders
from src.data.training_utils import CLASSES
from src.data.transforms import MODEL_NAMES
from src.evaluation.metrics import compute_metrics, format_summary
from src.models.factory import create_model, parameter_groups

DEFAULT_SEED = 42


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    """Use Apple Metal when available, otherwise CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")

    print("WARNING: MPS unavailable. Falling back to CPU.")
    return torch.device("cpu")


def set_trainable_layers(
    model: nn.Module,
    *,
    freeze_backbone: bool,
) -> None:
    """Configure full fine-tuning or classification-head warm-up.

    During warm-up the backbone remains in evaluation mode,
    preventing its BatchNorm running statistics from changing.
    """
    if freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad_(False)

        classifier = model.get_classifier()

        for parameter in classifier.parameters():
            parameter.requires_grad_(True)

        model.eval()
        classifier.train()
    else:
        for parameter in model.parameters():
            parameter.requires_grad_(True)

        model.train()


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    max_batches: int | None = None,
    log_every: int = 100,
) -> dict:
    """Run training batches and return loss and throughput."""
    total_loss = 0.0
    total_images = 0
    processed_batches = 0

    start = time.perf_counter()

    for batch_index, (images, labels, _) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break

        images = images.to(device)
        labels = labels.to(device, dtype=torch.long)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, labels)

        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite training loss in batch {batch_index}")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        batch_images = labels.size(0)
        total_loss += loss.item() * batch_images
        total_images += batch_images
        processed_batches += 1

        if processed_batches % log_every == 0:
            print(
                f"  Batch {processed_batches}: "
                f"mean training loss = {total_loss / total_images:.4f}",
                flush=True,
            )

    elapsed = time.perf_counter() - start

    if total_images == 0:
        raise RuntimeError("No training images were processed")

    return {
        "train_loss": total_loss / total_images,
        "train_images_processed": total_images,
        "train_batches_processed": processed_batches,
        "train_seconds": elapsed,
        "train_images_per_second": total_images / elapsed,
    }


@torch.inference_mode()
def validate_one_epoch(
    model: nn.Module,
    loader,
    device: torch.device,
    *,
    max_batches: int | None = None,
) -> dict:
    """Run deterministic validation and calculate classification metrics."""
    model.eval()

    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_images = 0

    all_labels = []
    all_probabilities = []
    all_ids = []

    start = time.perf_counter()

    for batch_index, (images, labels, image_ids) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break

        images = images.to(device)
        labels = labels.to(device, dtype=torch.long)

        logits = model(images)
        loss = criterion(logits, labels)

        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite validation loss in batch {batch_index}")

        probabilities = torch.softmax(logits, dim=1)

        if not torch.isfinite(probabilities).all().item():
            raise RuntimeError(f"Non-finite predictions in batch {batch_index}")

        batch_images = labels.size(0)

        total_loss += loss.item() * batch_images
        total_images += batch_images

        all_labels.extend(labels.cpu().tolist())
        all_ids.extend(image_ids)
        all_probabilities.append(probabilities.cpu().numpy())

    elapsed = time.perf_counter() - start

    if total_images == 0:
        raise RuntimeError("No validation images were processed")

    metrics = compute_metrics(
        y_true=np.asarray(all_labels, dtype=np.int64),
        probabilities=np.concatenate(
            all_probabilities,
            axis=0,
        ),
        classes=CLASSES,
    )

    probabilities_array = np.concatenate(all_probabilities, axis=0)

    if len(all_ids) != len(all_labels):
        raise RuntimeError("Validation image IDs and labels do not match")

    if len(all_ids) != len(set(all_ids)):
        raise RuntimeError("Duplicate image IDs in validation predictions")

    predictions = pd.DataFrame(
        probabilities_array,
        columns=[f"prob_{name}" for name in CLASSES],
    )

    predictions.insert(0, "image_id", all_ids)
    predictions.insert(1, "true", [CLASSES[i] for i in all_labels])
    predictions.insert(
        2,
        "pred",
        [CLASSES[i] for i in probabilities_array.argmax(axis=1)],
    )

    return {
        "val_loss": total_loss / total_images,
        "val_seconds": elapsed,
        "validation_images_evaluated": total_images,
        **metrics,
    }, predictions


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    epoch: int,
    metrics: dict,
    experiment_config: dict,
) -> None:
    """Save the best model and the information needed to reproduce it."""
    checkpoint = {
        "model_state_dict": {
            name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
        },
        "epoch": epoch,
        "model_name": experiment_config["model_name"],
        "timm_model_name": MODEL_NAMES[experiment_config["model_name"]],
        "classes": list(CLASSES),
        "fold": experiment_config["fold"],
        "validation_metrics": metrics,
        "config": experiment_config,
    }

    torch.save(checkpoint, path)


def parse_args() -> argparse.Namespace:
    """Parse command-line training configuration."""
    parser = argparse.ArgumentParser(
        description="Unified candidate-model training on HAM10000"
    )

    parser.add_argument(
        "--model",
        choices=sorted(MODEL_NAMES),
        required=True,
        help="Model architecture.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        choices=range(5),
        default=0,
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--freeze-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--drop-rate", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--patience", type=int, default=3)

    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Limit training batches for benchmarks.",
    )
    parser.add_argument(
        "--max-val-batches",
        type=int,
        default=None,
        help="Limit validation batches for smoke tests only.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="One epoch, two training batches and two validation batches.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.freeze_epochs < 0:
        parser.error("--freeze-epochs must be nonnegative")
    if args.batch_size < 2:
        parser.error("--batch-size must be at least 2")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.patience < 1:
        parser.error("--patience must be positive")
    if args.backbone_lr <= 0 or args.head_lr <= 0:
        parser.error("Learning rates must be positive")
    if args.weight_decay < 0:
        parser.error("--weight-decay must be nonnegative")
    if not 0 <= args.drop_rate < 1:
        parser.error("--drop-rate must be in [0, 1)")

    for name in ("max_train_batches", "max_val_batches"):
        value = getattr(args, name)

        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")

    if args.smoke:
        args.epochs = 1
        args.max_train_batches = 2
        args.max_val_batches = 2

    elif args.freeze_epochs >= args.epochs and args.freeze_epochs > 0:
        parser.error(
            "--freeze-epochs must be smaller than --epochs for full-network fine-tuning"
        )

    return args


def main() -> None:
    """Train a selected architecture on a frozen CV fold."""
    args = parse_args()

    set_seed(args.seed)
    device = get_device()

    limited_run = (
        args.smoke
        or args.max_train_batches is not None
        or args.max_val_batches is not None
    )

    if args.output_dir is not None:
        output_dir = args.output_dir
    else:
        experiment_name = f"{args.model}_fold{args.fold}_seed{args.seed}"
        output_dir = config.ROOT / "experiments" / experiment_name

        if limited_run:
            output_dir = output_dir / "smoke_or_benchmark"

    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_dir / "best_model.pt"

    # Avoid accidentally replacing results from an earlier run.
    if checkpoint_path.exists():
        raise FileExistsError(
            f"Checkpoint already exists: {checkpoint_path}. "
            "Choose another --output-dir or archive the old run."
        )

    experiment_config = {
        "model_name": args.model,
        "timm_model_name": MODEL_NAMES[args.model],
        "fold": args.fold,
        "epochs_requested": args.epochs,
        "freeze_epochs": args.freeze_epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "backbone_lr": args.backbone_lr,
        "head_lr": args.head_lr,
        "weight_decay": args.weight_decay,
        "drop_rate": args.drop_rate,
        "seed": args.seed,
        "patience": args.patience,
        "max_train_batches": args.max_train_batches,
        "max_val_batches": args.max_val_batches,
        "smoke": args.smoke,
        "limited_run": limited_run,
        "device": str(device),
        "class_order": list(CLASSES),
        "selection_metric": "validation_macro_f1",
        "uses_held_out_test_set": False,
        "started_at_utc": datetime.now(UTC).isoformat(),
    }

    print("\n========== HAM10000 MODEL TRAINING ==========")
    print(f"Model: {args.model} ({MODEL_NAMES[args.model]})")
    print(f"Fold: {args.fold}")
    print(f"Device: {device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Epochs: {args.epochs}")
    print(f"Freeze epochs: {args.freeze_epochs}")
    print(f"Limited run: {limited_run}")

    print("\nPreparing CV DataLoaders...")

    train_loader, val_loader, class_weights = make_cv_loaders(
        model_name=args.model,
        fold=args.fold,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    print(f"Training images: {len(train_loader.dataset)}")
    print(f"Validation images: {len(val_loader.dataset)}")
    print(f"Class weights: {class_weights.tolist()}")

    print("\nLoading pretrained model...")

    model = create_model(
        args.model,
        pretrained=True,
        drop_rate=args.drop_rate,
    ).to(device)

    optimizer = torch.optim.AdamW(
        parameter_groups(
            model,
            backbone_lr=args.backbone_lr,
            head_lr=args.head_lr,
            weight_decay=args.weight_decay,
        )
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
    )

    history = []
    best_macro_f1 = float("-inf")
    best_epoch = None
    epochs_without_improvement = 0

    for epoch in range(args.epochs):
        print(f"\n========== EPOCH {epoch + 1}/{args.epochs} ==========")

        freeze_backbone = epoch < args.freeze_epochs

        if epoch == args.freeze_epochs:
            epochs_without_improvement = 0

        set_trainable_layers(
            model,
            freeze_backbone=freeze_backbone,
        )

        stage = "head_warmup" if freeze_backbone else "finetuning"
        print(f"Training stage: {stage}", flush=True)

        training = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            max_batches=args.max_train_batches,
        )

        validation, predictions = validate_one_epoch(
            model,
            val_loader,
            device,
            max_batches=args.max_val_batches,
        )

        current_macro_f1 = validation["macro_f1"]

        record = {
            "epoch": epoch + 1,
            "stage": stage,
            **training,
            **validation,
        }
        history.append(record)

        print(f"Training loss: {training['train_loss']:.4f}")
        print(f"Validation loss: {validation['val_loss']:.4f}")
        print(format_summary(validation))

        if current_macro_f1 > best_macro_f1:
            best_macro_f1 = current_macro_f1
            best_epoch = epoch + 1
            epochs_without_improvement = 0

            save_checkpoint(
                checkpoint_path,
                model=model,
                epoch=epoch + 1,
                metrics=validation,
                experiment_config=experiment_config,
            )
            predictions.to_csv(
                output_dir / "val_predictions.csv",
                index=False,
            )

            print("Saved new best validation checkpoint.")
        else:
            epochs_without_improvement += 1

        # Save metrics after each completed epoch.
        with (output_dir / "history.json").open("w", encoding="utf-8") as file:
            json.dump(history, file, indent=2)

        flat_history = [
            {
                key: value
                for key, value in item.items()
                if key not in {"per_class", "confusion_matrix"}
            }
            for item in history
        ]

        pd.DataFrame(flat_history).to_csv(
            output_dir / "history.csv",
            index=False,
        )

        # Never stop before the full-network stage begins.
        if (
            not limited_run
            and epoch >= args.freeze_epochs
            and epochs_without_improvement >= args.patience
        ):
            print("Early stopping: validation macro-F1 did not improve.")
            break

    summary = {
        **experiment_config,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_macro_f1,
        "checkpoint": str(checkpoint_path),
        "completed_at_utc": datetime.now(UTC).isoformat(),
    }

    with (output_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\n========== TRAINING COMPLETE ==========")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation macro-F1: {best_macro_f1:.4f}")
    print(f"Results: {output_dir}")

    if limited_run:
        print(
            "NOTE: Limited-batch experiment. Metrics are "
            "not suitable for scientific performance reporting."
        )


if __name__ == "__main__":
    main()
