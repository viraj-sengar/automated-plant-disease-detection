# Project Report: Automated Plant Disease Detection Using Deep Learning and Cloud Deployment

## 1. Problem Statement & Business Use Cases
Plant diseases pose a major threat to agricultural productivity and global food security. Traditional manual scouting is slow, subjective, and often inaccessible in rural farming regions. This project delivers a lightweight, explainable, deep-learning-powered web application capable of diagnosing plant leaf diseases in real time and providing actionable treatment guidance.

**Target Use Cases:**
- **Farmers:** Upload leaf photos from mobile or desktop browsers for instant disease identification and recommended treatment.
- **Agri-Tech Startups:** Deployable AI advisory core with modular inference (`src/predict.py`) and containerized runtime (`Dockerfile`).
- **Educational Use:** Demonstrates end-to-end computer vision, transfer learning, and Grad-CAM interpretability for precision farming students.
- **Local Communities:** Low-cost, accessible diagnostic support in rural agricultural extension centers.

---

## 2. Dataset & Preprocessing
- **Reference Dataset:** PlantVillage (Kaggle: `https://www.kaggle.com/datasets/emmarex/plantdisease`) containing ~54,000 labeled JPG/PNG leaf images across 38 crop-disease categories.
- **Demo Mode Support:** Built-in 10-class PlantVillage-compatible generator (`src/generate_sample_data.py`) produces realistic leaf silhouettes, venation, and class-specific lesions (scab, common rust, early blight, late blight, TYLCV, healthy foliage) for immediate reproducible execution when Kaggle data is not yet downloaded.
- **Stratified Split:** 70% Training / 15% Validation / 15% Test (`src/data_prep.py`).
- **Preprocessing Steps:**
  1. Resize images to a uniform `224×224` RGB resolution.
  2. Scale pixel intensities to `[0, 1]` and normalize with ImageNet channel statistics (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`).
  3. Apply training-time augmentation: random resized crop/zoom (`0.80–1.0`), rotation (`±25°`), horizontal/vertical flips, and brightness/contrast/saturation jitter.

---

## 3. Methodology & Model Architecture
1. **Baseline CNN (`BaselineCNN`):** A 4-block convolutional network (`32 → 64 → 128 → 256` channels) with BatchNorm, ReLU, MaxPooling, Global Average Pooling, and Dropout (`src/models.py`).
2. **Transfer Learning (`ResNet50` / `EfficientNet-B0` / `VGG16`):** Pre-trained ImageNet backbones with a custom classification head.
   - **Stage A (Warmup):** Backbone frozen while adapting the classifier head.
   - **Stage B (Fine-Tuning):** Upper convolutional blocks (`layer3`, `layer4`, `fc` for ResNet50) unfrozen and fine-tuned with Cosine Annealing learning rate scheduling.
3. **Explainability (Grad-CAM):** Hooks capture activations and class-specific gradients on the final convolutional layer (`src/gradcam.py`), producing normalized attention heatmaps overlaid on the leaf image.
4. **Decoupled Deployment:** Trained checkpoints are saved separately under `models/` (`models/plant_disease_model.pt`) and loaded independently by `src/predict.py` and `app.py`.

---

## 4. Evaluation Metrics & Results

Evaluated on the stratified held-out test split (`90` images across `10` representative PlantVillage classes; `420` train / `90` val / `90` test):

| Model | Test Accuracy | Weighted Precision | Weighted Recall | Weighted F1-Score | Train Time (CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline CNN** (6 epochs) | 83.33% | 84.67% | 83.33% | 82.20% | 185.01 s |
| **Transfer Learning (`efficientnet_b0`, 8 epochs)** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | 733.60 s |

- **Model Artifacts:** `models/plant_disease_model.pt`, `models/baseline_cnn_model.pt`, `models/class_names.json`, `models/metrics.json`.
- **Evaluation Reports & Plots:** `outputs/classification_report.txt`, `outputs/classification_report.json`, `outputs/confusion_matrix.png`, `outputs/training_history.png`, `outputs/model_comparison.png`, and `outputs/gradcam_samples.png`.
- **System Metrics:** Real-time inference latency (ms/image) measured per request in `src/predict.py` and displayed live in the Streamlit dashboard.

---

## 5. Project Timeline & Milestones

| Phase | Milestone | Key Deliverables | Target Timeline |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Data Acquisition & Preprocessing | Kaggle PlantVillage / demo pipeline, augmentation transforms (`src/data_prep.py`) | Week 1 |
| **Phase 2** | Baseline & Transfer Learning | `BaselineCNN` + `ResNet50` / `EfficientNet-B0` / `VGG16` training & fine-tuning (`src/models.py`, `src/train.py`) | Week 2 |
| **Phase 3** | Evaluation & Explainability | Accuracy/Precision/Recall/F1, Confusion Matrix, Grad-CAM visual heatmaps (`src/evaluate.py`, `src/gradcam.py`) | Week 3 |
| **Phase 4** | Web App & Recommendations | Interactive Streamlit app, real-time diagnosis, confidence scores, treatment advice (`app.py`, `src/recommendations.py`) | Week 4 |
| **Phase 5** | Testing & Cloud Deployment | Automated `pytest` suite, `Dockerfile`, cloud deployment configuration, final documentation | Week 5 |
