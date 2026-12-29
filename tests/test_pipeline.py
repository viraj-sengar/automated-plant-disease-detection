"""Automated tests for preprocessing, models, Grad-CAM, recommendations, and inference."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from src.config import IMAGE_SIZE, MODEL_PATH
from src.data_prep import get_eval_transforms, get_train_transforms, preprocess_pil_image
from src.gradcam import GradCAM
from src.models import SUPPORTED_ARCHITECTURES, build_model, get_gradcam_target_layer
from src.predict import PlantDiseasePredictor
from src.recommendations import format_class_label, get_recommendation


def _make_dummy_pil(size: int = 300) -> Image.Image:
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[:, :, 1] = 140
    arr[80:160, 80:160, 0] = 180
    return Image.fromarray(arr)


def test_preprocessing_and_augmentation_shapes() -> None:
    img = _make_dummy_pil()
    eval_tensor = preprocess_pil_image(img, image_size=IMAGE_SIZE)
    assert eval_tensor.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)

    train_tf = get_train_transforms(IMAGE_SIZE)
    aug_tensor = train_tf(img)
    assert aug_tensor.shape == (3, IMAGE_SIZE, IMAGE_SIZE)

    eval_tf = get_eval_transforms(IMAGE_SIZE)
    det_tensor = eval_tf(img)
    assert det_tensor.shape == (3, IMAGE_SIZE, IMAGE_SIZE)


@pytest.mark.parametrize("arch", SUPPORTED_ARCHITECTURES)
def test_models_forward_and_gradcam(arch: str) -> None:
    num_classes = 6
    model = build_model(architecture=arch, num_classes=num_classes, pretrained=False)
    x = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    out = model(x)
    assert out.shape == (1, num_classes)

    target_layer = get_gradcam_target_layer(model, arch)
    gradcam = GradCAM(model, target_layer)
    try:
        orig_rgb = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        cam_res = gradcam.generate(x, orig_rgb, class_idx=0)
        assert cam_res.heatmap_uint8.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
        assert cam_res.overlay_uint8.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
        assert cam_res.raw_cam.shape == (IMAGE_SIZE, IMAGE_SIZE)
        assert 0.0 <= float(cam_res.raw_cam.min()) <= float(cam_res.raw_cam.max()) <= 1.0
    finally:
        gradcam.close()


def test_recommendations_coverage() -> None:
    rec_blight = get_recommendation("Tomato___Late_blight")
    assert not rec_blight.is_healthy
    assert "fungicide" in rec_blight.suggested_action.lower()
    assert format_class_label("Tomato___Late_blight") == "Tomato — Late Blight"

    rec_healthy = get_recommendation("Apple___healthy")
    assert rec_healthy.is_healthy
    assert rec_healthy.severity == "None"


def test_saved_checkpoint_inference() -> None:
    if not MODEL_PATH.exists():
        pytest.skip("Trained checkpoint not generated yet.")
    predictor = PlantDiseasePredictor(MODEL_PATH)
    img = _make_dummy_pil()
    res = predictor.predict(img, top_k=3)
    assert res.raw_label in predictor.class_names
    assert 0.0 <= res.confidence <= 1.0
    assert res.latency_ms > 0.0
    assert len(res.top_predictions) == min(3, len(predictor.class_names))
