"""Centralized configuration for data paths, preprocessing, training, and artifacts."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_SAMPLE_DATA_DIR = DATA_DIR / "sample_plantvillage"
PLANTVILLAGE_DATA_DIR = DATA_DIR / "PlantVillage"

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "plant_disease_model.pt"
BASELINE_MODEL_PATH = MODELS_DIR / "baseline_cnn_model.pt"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
METRICS_PATH = MODELS_DIR / "metrics.json"

OUTPUTS_DIR = BASE_DIR / "outputs"
CONFUSION_MATRIX_PATH = OUTPUTS_DIR / "confusion_matrix.png"
CLASSIFICATION_REPORT_TXT_PATH = OUTPUTS_DIR / "classification_report.txt"
CLASSIFICATION_REPORT_JSON_PATH = OUTPUTS_DIR / "classification_report.json"
TRAINING_HISTORY_PATH = OUTPUTS_DIR / "training_history.png"
MODEL_COMPARISON_PATH = OUTPUTS_DIR / "model_comparison.png"
GRADCAM_SAMPLES_PATH = OUTPUTS_DIR / "gradcam_samples.png"

IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DEFAULT_BATCH_SIZE = 32
DEFAULT_NUM_EPOCHS = 12
DEFAULT_LEARNING_RATE = 3e-4
RANDOM_SEED = 42


def ensure_directories() -> None:
    """Create standard project directories if they do not exist."""
    for directory in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
