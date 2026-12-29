"""Image preprocessing, data augmentation, and stratified dataset splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from src.config import (
    DEFAULT_BATCH_SIZE,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    RANDOM_SEED,
)


class TransformSubset(Dataset):
    """Dataset wrapper applying a specific torchvision transform to indexed samples."""

    def __init__(self, samples: list[tuple[str, int]], transform: transforms.Compose):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            rgb_img = img.convert("RGB")
        return self.transform(rgb_img), label


@dataclass
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    class_names: list[str]
    train_size: int
    val_size: int
    test_size: int


def get_train_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Preprocessing + augmentation pipeline matching project spec:
    resize, random rotation, horizontal/vertical flips, zoom/crop, brightness adjustment, and normalization.
    """
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.80, 1.0),
                ratio=(0.9, 1.1),
            ),
            transforms.RandomRotation(degrees=25),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.25),
            transforms.ColorJitter(brightness=0.20, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),  # Scales pixels to [0, 1]
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Deterministic preprocessing pipeline for validation, testing, and inference."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),  # Scales pixels to [0, 1]
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def preprocess_pil_image(image: Image.Image, image_size: int = IMAGE_SIZE) -> torch.Tensor:
    """Preprocess a single PIL image into a batched tensor (1, 3, H, W)."""
    transform = get_eval_transforms(image_size=image_size)
    return transform(image.convert("RGB")).unsqueeze(0)


def denormalize_tensor(tensor: torch.Tensor) -> np.ndarray:
    """Convert an ImageNet-normalized tensor (3, H, W) back to uint8 RGB array (H, W, 3)."""
    img = tensor.detach().cpu().clone()
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (img * std + mean).clamp(0.0, 1.0)
    arr = (img.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return arr


def create_dataloaders(
    data_dir: Path | str,
    batch_size: int = DEFAULT_BATCH_SIZE,
    image_size: int = IMAGE_SIZE,
    val_split: float = 0.15,
    test_split: float = 0.15,
    num_workers: int = 0,
    seed: int = RANDOM_SEED,
) -> DataBundle:
    """Load an ImageFolder dataset and create stratified train/val/test DataLoaders."""
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_path}")

    full_dataset = datasets.ImageFolder(root=str(data_path))
    if len(full_dataset.samples) == 0:
        raise ValueError(f"No images found inside dataset directory: {data_path}")

    samples = full_dataset.samples
    targets = [label for _, label in samples]
    indices = list(range(len(samples)))

    # Stratified split: train / temp, then val / test
    holdout_ratio = val_split + test_split
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=holdout_ratio,
        stratify=targets,
        random_state=seed,
    )
    temp_targets = [targets[i] for i in temp_idx]
    relative_test_ratio = test_split / holdout_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test_ratio,
        stratify=temp_targets,
        random_state=seed,
    )

    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]
    test_samples = [samples[i] for i in test_idx]

    train_ds = TransformSubset(train_samples, get_train_transforms(image_size))
    val_ds = TransformSubset(val_samples, get_eval_transforms(image_size))
    test_ds = TransformSubset(test_samples, get_eval_transforms(image_size))

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        class_names=list(full_dataset.classes),
        train_size=len(train_samples),
        val_size=len(val_samples),
        test_size=len(test_samples),
    )
