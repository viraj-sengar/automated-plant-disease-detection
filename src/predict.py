"""Standalone inference engine for real-time leaf disease prediction and Grad-CAM."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.config import IMAGE_SIZE, MODEL_PATH
from src.data_prep import preprocess_pil_image
from src.gradcam import GradCAM
from src.models import build_model, get_gradcam_target_layer
from src.recommendations import DiseaseRecommendation, format_class_label, get_recommendation


@dataclass
class PredictionOutput:
    raw_label: str
    display_label: str
    confidence: float
    top_predictions: list[tuple[str, str, float]]  # (raw_label, display_label, probability)
    recommendation: DiseaseRecommendation
    latency_ms: float
    heatmap_image: Image.Image
    overlay_image: Image.Image
    raw_cam: np.ndarray


class PlantDiseasePredictor:
    """Loads a saved PyTorch checkpoint and runs inference + Grad-CAM explanations."""

    def __init__(self, checkpoint_path: Path | str = MODEL_PATH, device: str | None = None):
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Trained model checkpoint not found at '{self.checkpoint_path}'. "
                "Run `python -m src.train` first."
            )

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)

        self.architecture: str = checkpoint["architecture"]
        self.image_size: int = int(checkpoint.get("image_size", IMAGE_SIZE))
        self.class_names: list[str] = list(checkpoint["class_names"])

        self.model = build_model(
            architecture=self.architecture,
            num_classes=len(self.class_names),
            pretrained=False,
            freeze_backbone=False,
        )
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device)
        self.model.eval()

    def predict(
        self,
        image: Image.Image,
        top_k: int = 5,
        cam_alpha: float = 0.45,
    ) -> PredictionOutput:
        """Predict disease class, confidence, Grad-CAM map, latency, and treatment advice."""
        rgb_image = image.convert("RGB")
        resized_rgb = np.array(rgb_image.resize((self.image_size, self.image_size)), dtype=np.uint8)
        input_tensor = preprocess_pil_image(rgb_image, image_size=self.image_size).to(self.device)

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        k = min(top_k, len(self.class_names))
        top_probs, top_indices = torch.topk(probs, k=k)
        top_predictions: list[tuple[str, str, float]] = []
        for prob_val, idx_val in zip(top_probs.cpu().tolist(), top_indices.cpu().tolist()):
            raw = self.class_names[idx_val]
            top_predictions.append((raw, format_class_label(raw), float(prob_val)))

        best_idx = int(top_indices[0].item())
        best_raw = self.class_names[best_idx]
        best_conf = float(top_probs[0].item())

        target_layer = get_gradcam_target_layer(self.model, self.architecture)
        gradcam = GradCAM(self.model, target_layer)
        try:
            cam_res = gradcam.generate(
                input_tensor=input_tensor,
                original_rgb=resized_rgb,
                class_idx=best_idx,
                alpha=cam_alpha,
            )
        finally:
            gradcam.close()

        return PredictionOutput(
            raw_label=best_raw,
            display_label=format_class_label(best_raw),
            confidence=best_conf,
            top_predictions=top_predictions,
            recommendation=get_recommendation(best_raw),
            latency_ms=latency_ms,
            heatmap_image=Image.fromarray(cam_res.heatmap_uint8),
            overlay_image=Image.fromarray(cam_res.overlay_uint8),
            raw_cam=cam_res.raw_cam,
        )
