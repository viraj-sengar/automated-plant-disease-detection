"""Interactive Streamlit Web Application for Automated Plant Disease Detection."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import (
    BASE_DIR,
    CLASSIFICATION_REPORT_TXT_PATH,
    CONFUSION_MATRIX_PATH,
    GRADCAM_SAMPLES_PATH,
    METRICS_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
    TRAINING_HISTORY_PATH,
)
from src.gradcam import overlay_cam_on_pil
from src.predict import PlantDiseasePredictor
from src.recommendations import format_class_label

st.set_page_config(
    page_title="PlantCare AI — Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .hero-card {
        background: linear-gradient(120deg, #1b4332 0%, #2d6a4f 60%, #40916c 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.2rem;
    }
    .hero-card h1 {
        margin: 0;
        font-size: 1.85rem;
        color: #ffffff;
    }
    .hero-card p {
        margin: 0.4rem 0 0 0;
        opacity: 0.92;
        font-size: 1rem;
    }
    .rec-box {
        padding: 1.1rem 1.25rem;
        border-radius: 12px;
        border-left: 6px solid #2d6a4f;
        background-color: #ffffff;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        margin-top: 0.6rem;
    }
    .rec-box-alert {
        border-left-color: #c1121f;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained deep learning model...")
def load_predictor() -> PlantDiseasePredictor:
    return PlantDiseasePredictor(checkpoint_path=MODEL_PATH)


def load_saved_metrics() -> dict | None:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


def list_sample_images() -> list[Path]:
    samples_dir = BASE_DIR / "samples"
    if not samples_dir.exists():
        return []
    return sorted(
        [p for p in samples_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )


def render_diagnosis_tab(predictor: PlantDiseasePredictor) -> None:
    st.subheader("Upload or Select a Leaf Image for Real-Time Diagnosis")

    col_upload, col_samples = st.columns([1.3, 1.0])
    with col_upload:
        uploaded_file = st.file_uploader(
            "Upload leaf photograph (JPG / PNG / WebP)",
            type=["jpg", "jpeg", "png", "webp"],
            help="Upload a clear top-down photo of a plant leaf.",
        )

    sample_paths = list_sample_images()
    chosen_sample: Path | None = None
    with col_samples:
        if sample_paths:
            sample_labels = ["-- Select a sample leaf --"] + [
                format_class_label(p.stem.replace("sample_", "")) for p in sample_paths
            ]
            selected_idx = st.selectbox(
                "Or test instantly with a built-in sample leaf:",
                options=range(len(sample_labels)),
                format_func=lambda idx: sample_labels[idx],
            )
            if selected_idx > 0:
                chosen_sample = sample_paths[selected_idx - 1]
        else:
            st.info("No sample leaves found in `samples/`. Upload any JPG/PNG leaf image on the left.")

    active_image: Image.Image | None = None
    source_name = ""
    if uploaded_file is not None:
        try:
            raw_bytes = uploaded_file.getvalue()
            active_image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
            source_name = uploaded_file.name
        except (UnidentifiedImageError, OSError):
            st.error(
                f"Could not decode '{uploaded_file.name}' as a valid image. "
                "Please upload a standard JPG, PNG, or WebP photograph (for example, iPhone HEIC files renamed to .jpg must be converted first)."
            )
            return
    elif chosen_sample is not None:
        active_image = ImageOps.exif_transpose(Image.open(chosen_sample)).convert("RGB")
        source_name = chosen_sample.name

    if active_image is None:
        st.info(
            "Upload a leaf image or pick a built-in sample above to run real-time classification, "
            "Grad-CAM attention visualization, and agronomic action recommendations."
        )
        return

    alpha = st.slider(
        "Grad-CAM Heatmap Overlay Opacity",
        min_value=0.10,
        max_value=0.85,
        value=0.45,
        step=0.05,
    )

    with st.spinner("Analyzing leaf pathology and computing Grad-CAM..."):
        result = predictor.predict(active_image, top_k=5, cam_alpha=alpha)

    blended_overlay = overlay_cam_on_pil(active_image, result.raw_cam, alpha=alpha)

    # Top KPI strip: Diagnosis, Confidence, Latency, Severity
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Detected Condition", result.display_label)
    k2.metric("Confidence Score", f"{result.confidence * 100:.2f}%")
    k3.metric("Prediction Latency", f"{result.latency_ms:.1f} ms")
    k4.metric("Risk / Severity", result.recommendation.severity)

    # Visual inspection strip: Original | Grad-CAM Heatmap | Overlay
    st.markdown("#### Visual Inspection & Grad-CAM Explainability")
    v1, v2, v3 = st.columns(3)
    with v1:
        st.image(active_image.resize((224, 224)), caption=f"Input Leaf ({source_name})", width="stretch")
    with v2:
        st.image(result.heatmap_image, caption="Grad-CAM Attention Heatmap", width="stretch")
    with v3:
        st.image(blended_overlay, caption="Grad-CAM Overlay on Leaf", width="stretch")

    # Actionable Recommendation + Top-K Confidence Chart
    st.markdown("#### Actionable Recommendation & Class Probabilities")
    rec_col, chart_col = st.columns([1.25, 1.0])

    rec = result.recommendation
    with rec_col:
        alert_cls = "" if rec.is_healthy else "rec-box-alert"
        status_badge = "✅ Healthy Foliage" if rec.is_healthy else "⚠️ Disease Detected"
        st.markdown(
            f"""
            <div class="rec-box {alert_cls}">
                <h4 style="margin-top:0;">{status_badge}: {rec.crop} — {rec.condition}</h4>
                <p><strong>Summary:</strong> {rec.summary}</p>
                <p><strong>Suggested Action:</strong> {rec.suggested_action}</p>
                <p style="margin-bottom:0;"><strong>Prevention:</strong> {rec.prevention}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with chart_col:
        df_top = pd.DataFrame(
            [
                {"Class": lbl, "Confidence (%)": round(prob * 100, 2)}
                for _, lbl, prob in result.top_predictions
            ]
        ).set_index("Class")
        st.bar_chart(df_top, color="#2d6a4f", horizontal=True)


def render_evaluation_tab(saved_metrics: dict | None) -> None:
    st.subheader("Model Evaluation Metrics & Diagnostic Plots")
    if not saved_metrics:
        st.warning("No evaluation metrics found yet. Run `python -m src.train` to generate evaluation artifacts.")
        return

    primary = saved_metrics.get("primary_model", {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Accuracy", f"{primary.get('accuracy', 0) * 100:.2f}%")
    m2.metric("Weighted Precision", f"{primary.get('precision_weighted', 0) * 100:.2f}%")
    m3.metric("Weighted Recall", f"{primary.get('recall_weighted', 0) * 100:.2f}%")
    m4.metric("Weighted F1-Score", f"{primary.get('f1_weighted', 0) * 100:.2f}%")

    comp_rows = saved_metrics.get("comparison", [])
    if comp_rows:
        st.markdown("#### Baseline CNN vs Transfer Learning Comparison")
        comp_df = pd.DataFrame(
            [
                {
                    "Model": r["display_name"],
                    "Accuracy (%)": round(r["accuracy"] * 100, 2),
                    "Precision (%)": round(r["precision_weighted"] * 100, 2),
                    "Recall (%)": round(r["recall_weighted"] * 100, 2),
                    "F1-Score (%)": round(r["f1_weighted"] * 100, 2),
                    "Train Time (s)": r["train_seconds"],
                }
                for r in comp_rows
            ]
        )
        st.dataframe(comp_df, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        if TRAINING_HISTORY_PATH.exists():
            st.image(str(TRAINING_HISTORY_PATH), caption="Training & Validation Curves", width="stretch")
        if MODEL_COMPARISON_PATH.exists():
            st.image(str(MODEL_COMPARISON_PATH), caption="Baseline vs Transfer Learning", width="stretch")
    with c2:
        if CONFUSION_MATRIX_PATH.exists():
            st.image(str(CONFUSION_MATRIX_PATH), caption="Test Set Confusion Matrix", width="stretch")
        if GRADCAM_SAMPLES_PATH.exists():
            st.image(str(GRADCAM_SAMPLES_PATH), caption="Grad-CAM Attention Gallery", width="stretch")

    if CLASSIFICATION_REPORT_TXT_PATH.exists():
        with st.expander("View Full Classification Report"):
            st.code(CLASSIFICATION_REPORT_TXT_PATH.read_text(encoding="utf-8"), language="text")


def render_about_tab(predictor: PlantDiseasePredictor | None, saved_metrics: dict | None) -> None:
    st.subheader("Dataset, Architecture & Cloud Deployment")
    st.markdown(
        """
        **Project:** Automated Plant Disease Detection Using Deep Learning and Cloud Deployment  
        **Domain:** Computer Vision | Deep Learning | Agriculture Tech  

        #### Dataset & Preprocessing
        - **Target Dataset:** PlantVillage (Kaggle — `emmarex/plantdisease`, ~54,000 labeled leaf images across 38 classes, JPG/PNG).
        - **Preprocessing:** Fixed `224×224` resizing, `[0, 1]` scaling, and ImageNet channel normalization.
        - **Augmentation:** Random resized crop/zoom, ±25° rotation, horizontal/vertical flips, and brightness/contrast jitter.

        #### Model Pipeline
        - **Baseline:** 4-block custom `BaselineCNN` trained from scratch for benchmarking.
        - **Transfer Learning:** Pre-trained `ResNet50` / `EfficientNet-B0` / `VGG16` with frozen warmup + fine-tuning.
        - **Explainability:** Real-time **Grad-CAM** overlays highlighting the exact leaf lesions driving each prediction.

        #### Cloud Deployment Ready
        - Model weights (`models/plant_disease_model.pt`) are decoupled from training scripts for lightweight deployment.
        - Includes `Dockerfile`, `requirements.txt`, and `.streamlit/config.toml` for Streamlit Community Cloud, Render, AWS ECS, or Hugging Face Spaces.
        """
    )
    if predictor is not None:
        st.info(
            f"Active Model: `{predictor.architecture}` | Device: `{predictor.device}` | "
            f"Loaded Classes: `{len(predictor.class_names)}`"
        )
    if saved_metrics:
        st.caption(f"Dataset Mode: `{saved_metrics.get('dataset_mode')}` | Source: `{saved_metrics.get('data_dir')}`")


def main() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <h1>🌿 Automated Plant Disease Detection</h1>
            <p>Deep Learning &amp; Grad-CAM Advisory System for Precision Agriculture</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    saved_metrics = load_saved_metrics()

    if not MODEL_PATH.exists():
        st.error(
            f"Trained model checkpoint not found at `{MODEL_PATH}`. "
            "Run `python -m src.train` first to train and save the model."
        )
        render_about_tab(None, saved_metrics)
        return

    predictor = load_predictor()

    with st.sidebar:
        st.header("System Status")
        st.write(f"**Architecture:** `{predictor.architecture}`")
        st.write(f"**Compute Device:** `{predictor.device}`")
        st.write(f"**Classes Supported:** `{len(predictor.class_names)}`")
        if saved_metrics:
            primary = saved_metrics.get("primary_model", {})
            st.write(f"**Test Accuracy:** `{primary.get('accuracy', 0) * 100:.2f}%`")
            st.write(f"**Dataset Mode:** `{saved_metrics.get('dataset_mode', 'unknown')}`")
        st.divider()
        st.markdown("**Use Cases:** Farmers, Agri-Tech Startups, Agricultural Education, Rural Advisory.")

    tab_predict, tab_eval, tab_about = st.tabs(
        ["🔍 Leaf Diagnosis", "📊 Evaluation & Metrics", "☁️ Dataset & Deployment"]
    )
    with tab_predict:
        render_diagnosis_tab(predictor)
    with tab_eval:
        render_evaluation_tab(saved_metrics)
    with tab_about:
        render_about_tab(predictor, saved_metrics)


if __name__ == "__main__":
    main()
