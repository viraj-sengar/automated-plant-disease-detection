"""CNN and Transfer Learning model architectures for plant disease classification."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from src.config import BASE_DIR

SUPPORTED_ARCHITECTURES = ("baseline_cnn", "resnet50", "efficientnet_b0", "vgg16")
PRETRAINED_CACHE_DIR = BASE_DIR / ".torch_cache"
PRETRAINED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
torch.hub.set_dir(str(PRETRAINED_CACHE_DIR))


class BaselineCNN(nn.Module):
    """Lightweight 4-block Convolutional Neural Network baseline."""

    def __init__(self, num_classes: int, dropout: float = 0.35):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model(
    architecture: str,
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Instantiate a Baseline CNN or Transfer Learning model (ResNet50, EfficientNet-B0, VGG16)."""
    arch = architecture.lower()
    if arch not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"Unsupported architecture '{architecture}'. Choose from {SUPPORTED_ARCHITECTURES}.")

    if arch == "baseline_cnn":
        return BaselineCNN(num_classes=num_classes)

    if arch == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )
        return model

    # vgg16
    weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.vgg16(weights=weights)
    for module in model.features.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False
    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False
    in_features = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(in_features, num_classes)
    return model


def unfreeze_for_finetuning(model: nn.Module, architecture: str) -> None:
    """Unfreeze upper backbone layers for fine-tuning transfer learning models."""
    arch = architecture.lower()
    if arch == "resnet50":
        for name, param in model.named_parameters():
            if any(name.startswith(prefix) for prefix in ("layer3", "layer4", "fc")):
                param.requires_grad = True
    elif arch in ("efficientnet_b0", "vgg16"):
        for param in model.parameters():
            param.requires_grad = True


def get_gradcam_target_layer(model: nn.Module, architecture: str) -> nn.Module:
    """Return the final convolutional layer used for Grad-CAM spatial attention maps."""
    arch = architecture.lower()
    if arch == "baseline_cnn":
        return model.features[12]  # Final Conv2d(128 -> 256)
    if arch == "resnet50":
        return model.layer4[-1]
    if arch == "efficientnet_b0":
        return model.features[-1]
    if arch == "vgg16":
        return model.features[-3]
    raise ValueError(f"No Grad-CAM target layer configured for '{architecture}'.")
