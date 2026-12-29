# Automated Plant Disease Detection Using Deep Learning and Cloud Deployment

A lightweight, explainable deep learning system for real-time plant leaf disease detection using **PyTorch** (Baseline CNN + Transfer Learning with **ResNet50 / EfficientNet-B0 / VGG16**), **Grad-CAM** visual explanations, actionable agronomic recommendations, and an interactive **Streamlit** web application.

## Project Structure

```
├── app.py                        # Streamlit web application (upload, prediction, Grad-CAM, metrics)
├── Dockerfile                    # Container image for cloud deployment
├── PROJECT_REPORT.md             # Full project report, evaluation methodology, and timeline
├── requirements.txt              # Python dependencies
├── src/
│   ├── config.py                 # Paths, image size (224x224), normalization & training defaults
│   ├── data_prep.py              # Preprocessing, augmentation, and stratified train/val/test splits
│   ├── generate_sample_data.py   # Built-in PlantVillage-format demo leaf generator
│   ├── models.py                 # BaselineCNN and Transfer Learning (ResNet50, EfficientNet-B0, VGG16)
│   ├── gradcam.py                # Grad-CAM attention heatmap & leaf overlay
│   ├── recommendations.py        # Disease diagnosis & treatment knowledge base (all 38 PlantVillage classes)
│   ├── evaluate.py               # Accuracy, Precision, Recall, F1, Confusion Matrix, Grad-CAM gallery
│   ├── train.py                  # End-to-end training & model comparison script
│   └── predict.py                # Standalone inference engine with latency tracking
└── tests/
    └── test_pipeline.py          # Automated verification suite
```

## Quick Start

### 1. Install Dependencies
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Prepare Dataset
- **Full PlantVillage Dataset (Recommended for Production):**  
  Download from Kaggle: https://www.kaggle.com/datasets/emmarex/plantdisease (~54,000 leaf images across 38 classes) and extract into `data/PlantVillage/`.
- **Instant Demo Mode (Zero Setup):**  
  If `data/PlantVillage/` is not present, `src.train` automatically generates a 10-class PlantVillage-format leaf dataset in `data/sample_plantvillage/` plus showcase images in `samples/`.

### 3. Train & Evaluate Models
Train both the **Baseline CNN** and **ResNet50 Transfer Learning** model, generate evaluation reports, confusion matrix, training curves, and Grad-CAM gallery:
```bash
python -m src.train --backbone resnet50 --epochs 8 --baseline-epochs 8
```
Optional flags:
- `--backbone efficientnet_b0` or `--backbone vgg16`
- `--data-dir data/PlantVillage` (to train on full 38-class Kaggle dataset)
- `--skip-baseline` (train transfer learning model only)

### 4. Launch the Web Application & Open in Chrome
```powershell
# Start Streamlit web server
.\.venv\Scripts\streamlit.exe run app.py --server.port 8501

# Open directly in Google Chrome (new PowerShell window)
Start-Process "C:\Program Files\Google\Chrome\Application\chrome.exe" "http://localhost:8501"
```
Or run the included one-click launcher (`powershell -ExecutionPolicy Bypass -File .\run_chrome.ps1`):
```powershell
powershell -ExecutionPolicy Bypass -File .\run_chrome.ps1
```

### 5. Run Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```

### 6. All Windows PowerShell Commands (Complete Reference)
```powershell
# 1. Create & activate Python 3.12 virtual environment
& "C:\Program Files\Python312\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies (CPU PyTorch + Streamlit + ML stack)
.\.venv\Scripts\pip.exe install "torch>=2.5,<2.7" "torchvision>=0.20,<0.22" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip.exe install streamlit scikit-learn matplotlib seaborn pillow pandas pytest

# 3. Generate demo leaf dataset (10 classes, 60 images/class + samples/)
.\.venv\Scripts\python.exe -m src.generate_sample_data --images-per-class 60 --overwrite

# 4. Train Baseline CNN + Transfer Learning model & export evaluation plots/reports
.\.venv\Scripts\python.exe -m src.train --backbone efficientnet_b0 --epochs 8 --baseline-epochs 6 --lr 5e-4
# (Optional) Train on full Kaggle PlantVillage dataset with ResNet50 or VGG16:
# .\.venv\Scripts\python.exe -m src.train --data-dir data\PlantVillage --backbone resnet50 --epochs 12

# 5. Run automated test suite
.\.venv\Scripts\pytest.exe -v

# 6. Run single-image CLI inference check
.\.venv\Scripts\python.exe -c "from PIL import Image; from src.predict import PlantDiseasePredictor; r = PlantDiseasePredictor().predict(Image.open('samples/sample_Tomato___Early_blight.jpg')); print(r.display_label, round(r.confidence*100, 2), r.recommendation.suggested_action)"

# 7. Start Streamlit app and open in Google Chrome
Start-Process -FilePath ".\.venv\Scripts\streamlit.exe" -ArgumentList "run app.py --server.port 8501 --server.headless true"
Start-Process "C:\Program Files\Google\Chrome\Application\chrome.exe" "http://localhost:8501"
```

## Cloud & Server Deployment (`automated-plant-disease-detection`)

All deployment manifests are configured under the project name **`automated-plant-disease-detection`**:
- `pyproject.toml` — Project name `automated-plant-disease-detection`
- `requirements.txt` — Lightweight CPU PyTorch (`2.6.0+cpu`) + Streamlit dependencies sized for cloud free/standard tiers
- `render.yaml` — One-click Render Web Service blueprint (`automated-plant-disease-detection`)
- `Procfile` — PaaS server entrypoint (`$PORT`-aware)
- `Dockerfile` & `docker-compose.yml` — Production container (`automated-plant-disease-detection`)

### Option A: Streamlit Community Cloud (Recommended — Free Public URL)
1. Push this project to a GitHub repository named **`automated-plant-disease-detection`**:
   ```powershell
   git init -b main
   git add .
   git commit -m "Deploy automated-plant-disease-detection"
   git remote add origin https://github.com/<your-username>/automated-plant-disease-detection.git
   git push -u origin main
   ```
2. Open [https://share.streamlit.io](https://share.streamlit.io) → **New app** → select repository `automated-plant-disease-detection`, branch `main`, main file `app.py`, and set the app URL/subdomain to `automated-plant-disease-detection`.

### Option B: Render (`render.yaml` Blueprint)
1. Push the repository `automated-plant-disease-detection` to GitHub (steps above).
2. In Render Dashboard → **New +** → **Blueprint** → select `automated-plant-disease-detection` (`render.yaml` auto-configures build, start command, and `/_stcore/health`).

### Option C: Docker / Google Cloud Run / Railway
```powershell
docker build -t automated-plant-disease-detection .
docker run -d --name automated-plant-disease-detection -p 8501:8501 automated-plant-disease-detection
# Or via Docker Compose:
docker compose up -d --build
```
