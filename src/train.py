"""Training pipeline comparing Baseline CNN and Transfer Learning (ResNet50 / EfficientNet / VGG16)."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.config import (
    BASELINE_MODEL_PATH,
    CLASS_NAMES_PATH,
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NUM_EPOCHS,
    DEFAULT_SAMPLE_DATA_DIR,
    IMAGE_SIZE,
    METRICS_PATH,
    MODEL_PATH,
    PLANTVILLAGE_DATA_DIR,
    RANDOM_SEED,
    ensure_directories,
)
from src.data_prep import DataBundle, create_dataloaders
from src.evaluate import (
    collect_predictions,
    compute_metrics,
    evaluate_and_export,
    save_model_comparison,
)
from src.generate_sample_data import generate_sample_dataset
from src.models import SUPPORTED_ARCHITECTURES, build_model, unfreeze_for_finetuning


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(inputs)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            running_loss += float(loss.item()) * inputs.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += int(targets.size(0))

    avg_loss = running_loss / max(1, total)
    avg_acc = correct / max(1, total)
    return avg_loss, avg_acc


def train_single_model(
    architecture: str,
    data_bundle: DataBundle,
    device: torch.device,
    epochs: int = DEFAULT_NUM_EPOCHS,
    lr: float = DEFAULT_LEARNING_RATE,
    pretrained: bool = True,
    warmup_epochs: int = 1,
) -> tuple[nn.Module, dict[str, list[float]], float]:
    """Train a single model architecture with optional frozen-backbone warmup + fine-tuning."""
    is_transfer = architecture.lower() != "baseline_cnn"
    model = build_model(
        architecture=architecture,
        num_classes=len(data_bundle.class_names),
        pretrained=pretrained,
        freeze_backbone=is_transfer and pretrained and epochs > warmup_epochs,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    head_lr = lr * 2.0 if is_transfer else lr * 3.0
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=head_lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        # Unfreeze upper backbone layers after warmup for fine-tuning
        if is_transfer and pretrained and epoch == warmup_epochs + 1:
            unfreeze_for_finetuning(model, architecture)
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=lr * 0.8,
                weight_decay=1e-4,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs - warmup_epochs)
            )

        tr_loss, tr_acc = _run_epoch(model, data_bundle.train_loader, criterion, device, optimizer)
        val_loss, val_acc = _run_epoch(model, data_bundle.val_loader, criterion, device, None)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(val_acc)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"[{architecture}] Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc * 100:.2f}%",
            flush=True,
        )

    elapsed_sec = time.perf_counter() - start_time
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, elapsed_sec


def save_checkpoint(
    model: nn.Module,
    architecture: str,
    class_names: list[str],
    metrics: dict[str, Any],
    checkpoint_path: Path,
    image_size: int = IMAGE_SIZE,
) -> None:
    """Save trained model weights and metadata separately from training scripts."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "architecture": architecture,
        "image_size": image_size,
        "class_names": class_names,
        "state_dict": model.state_dict(),
        "test_accuracy": metrics.get("accuracy"),
        "test_f1_weighted": metrics.get("f1_weighted"),
    }
    torch.save(payload, checkpoint_path)


def resolve_data_dir(explicit_dir: Path | None) -> tuple[Path, str]:
    """Use full PlantVillage if present, else generate/use the built-in sample dataset."""
    if explicit_dir is not None:
        if not explicit_dir.exists():
            raise FileNotFoundError(f"Specified data directory not found: {explicit_dir}")
        return explicit_dir, "custom"
    if PLANTVILLAGE_DATA_DIR.exists() and any(PLANTVILLAGE_DATA_DIR.iterdir()):
        return PLANTVILLAGE_DATA_DIR, "plantvillage"
    sample_dir = generate_sample_dataset(DEFAULT_SAMPLE_DATA_DIR, images_per_class=60)
    return sample_dir, "sample_demo"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Plant Disease CNN & Transfer Learning models.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Path to ImageFolder dataset directory.")
    parser.add_argument(
        "--backbone",
        type=str,
        default="resnet50",
        choices=[a for a in SUPPORTED_ARCHITECTURES if a != "baseline_cnn"],
        help="Transfer learning backbone architecture.",
    )
    parser.add_argument("--epochs", type=int, default=8, help="Epochs for transfer learning model.")
    parser.add_argument("--baseline-epochs", type=int, default=8, help="Epochs for baseline CNN.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--skip-baseline", action="store_true", help="Train only the transfer learning model.")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretrained weights.")
    args = parser.parse_args()

    ensure_directories()
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    data_dir, dataset_mode = resolve_data_dir(args.data_dir)
    print(f"Loading dataset ({dataset_mode}) from: {data_dir}")

    data_bundle = create_dataloaders(data_dir=data_dir, batch_size=args.batch_size)
    print(
        f"Classes: {len(data_bundle.class_names)} | "
        f"Train: {data_bundle.train_size}, Val: {data_bundle.val_size}, Test: {data_bundle.test_size}"
    )

    CLASS_NAMES_PATH.write_text(json.dumps(data_bundle.class_names, indent=2), encoding="utf-8")

    comparison_rows: list[dict[str, Any]] = []

    if not args.skip_baseline:
        print("\n=== Stage 1: Training Baseline CNN ===")
        baseline_model, baseline_hist, baseline_sec = train_single_model(
            architecture="baseline_cnn",
            data_bundle=data_bundle,
            device=device,
            epochs=args.baseline_epochs,
            lr=args.lr,
            pretrained=False,
        )
        y_true_b, y_pred_b, _ = collect_predictions(baseline_model, data_bundle.test_loader, device)
        baseline_metrics = compute_metrics(y_true_b, y_pred_b, data_bundle.class_names)
        save_checkpoint(
            baseline_model,
            architecture="baseline_cnn",
            class_names=data_bundle.class_names,
            metrics=baseline_metrics,
            checkpoint_path=BASELINE_MODEL_PATH,
        )
        comparison_rows.append(
            {
                "architecture": "baseline_cnn",
                "display_name": "Baseline CNN",
                "accuracy": baseline_metrics["accuracy"],
                "precision_weighted": baseline_metrics["precision_weighted"],
                "recall_weighted": baseline_metrics["recall_weighted"],
                "f1_weighted": baseline_metrics["f1_weighted"],
                "train_seconds": round(baseline_sec, 2),
                "final_val_acc": baseline_hist["val_acc"][-1],
            }
        )
        print(
            f"Baseline CNN Test Acc: {baseline_metrics['accuracy'] * 100:.2f}% | "
            f"F1: {baseline_metrics['f1_weighted'] * 100:.2f}%"
        )

    print(f"\n=== Stage 2: Training Transfer Learning ({args.backbone}) ===")
    tl_model, tl_hist, tl_sec = train_single_model(
        architecture=args.backbone,
        data_bundle=data_bundle,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        pretrained=not args.no_pretrained,
    )
    tl_metrics = evaluate_and_export(
        model=tl_model,
        architecture=args.backbone,
        test_loader=data_bundle.test_loader,
        class_names=data_bundle.class_names,
        device=device,
        history=tl_hist,
    )
    save_checkpoint(
        tl_model,
        architecture=args.backbone,
        class_names=data_bundle.class_names,
        metrics=tl_metrics,
        checkpoint_path=MODEL_PATH,
    )

    comparison_rows.append(
        {
            "architecture": args.backbone,
            "display_name": f"Transfer ({args.backbone})",
            "accuracy": tl_metrics["accuracy"],
            "precision_weighted": tl_metrics["precision_weighted"],
            "recall_weighted": tl_metrics["recall_weighted"],
            "f1_weighted": tl_metrics["f1_weighted"],
            "train_seconds": round(tl_sec, 2),
            "final_val_acc": tl_hist["val_acc"][-1],
        }
    )
    save_model_comparison(comparison_rows)

    summary_payload = {
        "dataset_mode": dataset_mode,
        "data_dir": str(data_dir),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "num_classes": len(data_bundle.class_names),
        "splits": {
            "train": data_bundle.train_size,
            "val": data_bundle.val_size,
            "test": data_bundle.test_size,
        },
        "primary_model": {
            "architecture": args.backbone,
            "checkpoint": str(MODEL_PATH),
            "accuracy": tl_metrics["accuracy"],
            "precision_weighted": tl_metrics["precision_weighted"],
            "recall_weighted": tl_metrics["recall_weighted"],
            "f1_weighted": tl_metrics["f1_weighted"],
            "train_seconds": round(tl_sec, 2),
        },
        "comparison": comparison_rows,
    }
    METRICS_PATH.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print("\n=== Training & Evaluation Complete ===")
    print(f"Primary Model ({args.backbone}) Test Accuracy: {tl_metrics['accuracy'] * 100:.2f}%")
    print(f"Precision: {tl_metrics['precision_weighted'] * 100:.2f}% | Recall: {tl_metrics['recall_weighted'] * 100:.2f}% | F1: {tl_metrics['f1_weighted'] * 100:.2f}%")
    print(f"Saved model checkpoint: {MODEL_PATH}")


if __name__ == "__main__":
    main()
