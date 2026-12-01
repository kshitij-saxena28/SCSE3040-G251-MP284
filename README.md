# Tiffin Relay Delivery Time (MP284)

End-to-end MLOps pipeline for predicting `delivery_min`.

## Setup

Requires Python **3.12**:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Quickstart

### Data
```bash
dvc pull
```

### Pipeline Commands
```bash
python -m src.mp284.audit      # Run data quality checks
python -m src.mp284.train      # Train v1 models & log to MLflow
python -m src.mp284.monitor    # Run drift/subgroup checks & v2 challenger retrain
python -m src.mp284.predict    # Generate predictions/holdout_predictions.csv
```

### API
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
- `GET /health` — liveness check
- `POST /predict` — returns `{"prediction": <float>}`

### Docker & Kubernetes
```bash
docker build -t mp284-api:1.0 .
docker run --rm -p 8000:8000 mp284-api:1.0

kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
```

### Tests
```bash
python -m pytest -v
```
#hi pratyaksh