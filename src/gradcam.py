"""Grad-CAM explainability for highlighting leaf disease regions."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


@dataclass
class GradCAMResult:
    heatmap_uint8: np.ndarray  # Colored heatmap (H, W, 3)
    overlay_uint8: np.ndarray  # Blended original + heatmap (H, W, 3)
    raw_cam: np.ndarray        # Normalized [0, 1] 2D activation map


class GradCAM:
    """Computes Gradient-weighted Class Activation Maps for convolutional networks."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module: nn.Module, _inp: tuple, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _save_gradient(self, _module: nn.Module, _grad_inp: tuple, grad_out: tuple[torch.Tensor, ...]) -> None:
        self._gradients = grad_out[0].detach()

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        original_rgb: np.ndarray,
        class_idx: int | None = None,
        alpha: float = 0.45,
    ) -> GradCAMResult:
        """Compute Grad-CAM heatmap and overlay for a single preprocessed image tensor (1, C, H, W)."""
        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        # Ensure gradient tracking through the target layer even if backbone was frozen
        with torch.enable_grad():
            inp = input_tensor.clone().detach().requires_grad_(True)
            logits = self.model(inp)
            if class_idx is None:
                class_idx = int(logits.argmax(dim=1).item())
            score = logits[0, class_idx]
            score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        # Global-average pool gradients across spatial dimensions -> channel importance weights
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        h, w = original_rgb.shape[:2]
        cam_resized = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=False)
        cam_np = cam_resized.squeeze().cpu().numpy()

        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_norm = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam_np, dtype=np.float32)

        colormap = matplotlib.colormaps["jet"]
        heatmap_rgb = (colormap(cam_norm)[:, :, :3] * 255.0).astype(np.uint8)

        orig_float = original_rgb.astype(np.float32)
        heat_float = heatmap_rgb.astype(np.float32)
        overlay = np.clip((1.0 - alpha) * orig_float + alpha * heat_float, 0, 255).astype(np.uint8)

        if was_training:
            self.model.train()

        return GradCAMResult(
            heatmap_uint8=heatmap_rgb,
            overlay_uint8=overlay,
            raw_cam=cam_norm.astype(np.float32),
        )


def overlay_cam_on_pil(image: Image.Image, raw_cam: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Re-blend a precomputed normalized CAM map onto a PIL image at a user-chosen alpha."""
    orig = np.array(image.convert("RGB").resize((raw_cam.shape[1], raw_cam.shape[0])), dtype=np.float32)
    heatmap = (matplotlib.colormaps["jet"](raw_cam)[:, :, :3] * 255.0).astype(np.float32)
    blended = np.clip((1.0 - alpha) * orig + alpha * heatmap, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)
