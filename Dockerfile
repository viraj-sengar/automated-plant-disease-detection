FROM python:3.12-slim

LABEL org.opencontainers.image.title="automated-plant-disease-detection"
LABEL org.opencontainers.image.description="Automated Plant Disease Detection Using Deep Learning and Cloud Deployment"

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8501

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY .streamlit/ .streamlit/
COPY src/ src/
COPY models/plant_disease_model.pt models/plant_disease_model.pt
COPY models/class_names.json models/class_names.json
COPY models/metrics.json models/metrics.json
COPY outputs/ outputs/
COPY samples/ samples/

EXPOSE 8501

HEALTHCHECK CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8501'); urllib.request.urlopen(f'http://localhost:{port}/_stcore/health')"

CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]
