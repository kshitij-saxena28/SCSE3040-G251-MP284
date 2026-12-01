# SCSE3040 MLOps Mini Project — G251

**Group ID:** G251  
**Problem ID:** MP284 — Tiffin Relay Delivery Time (Dehradun)  
**Faculty:** Upasna Joshi  
**Batch:** 76

## Members

| Enrolment Number | Member |
| --- | --- |
| S24CSEU1993 | Hridayansh Agrawal |
| S24CSEU0050 | Kshitij Saxena |
| S24CSEU1989 | Divey Grover |
| S24CSEU1976 | Pratyaksh Manav |

## Goal

Predict tiffin relay delivery time (`delivery_min`) using a reproducible end-to-end MLOps pipeline covering data versioning, programmatic data quality auditing and cleaning, experiment tracking and model registry, drift monitoring with challenger retraining, batch prediction, containerized API serving, Kubernetes deployment, and CI testing.

## Project Structure

```text
.
├── .github/workflows/ci.yml        # GitHub Actions CI (Python 3.12 + pytest)
├── app/
│   └── main.py                     # FastAPI service (/health, /predict)
├── data/raw/
│   ├── train.csv                   # DVC-tracked historical data (Jan–Jun 2026)
│   ├── later.csv                   # DVC-tracked post-deployment data (Jul–Aug 2026)
│   ├── holdout_features.csv        # Holdout evaluation features (Sep 2026, 250 rows)
│   ├── train.csv.dvc
│   └── later.csv.dvc
├── k8s/
│   ├── deployment.yaml             # Kubernetes Deployment (3 replicas, /health probes)
│   └── service.yaml                # Kubernetes ClusterIP Service (80 -> 8000)
├── models/model.joblib             # Serialized active champion pipeline
├── predictions/holdout_predictions.csv
├── reports/findings.yaml           # Audited data issues, MLflow tracking & monitoring metrics
├── src/mp284/
│   ├── audit.py                    # 7 programmatic data-quality checks
│   ├── clean.py                    # Deterministic cleaning & transport normalization
│   ├── train.py                    # Candidate training, MLflow logging & v1 registration
│   ├── monitor.py                  # PSI drift, subgroup MAE, v2 retrain & promotion gate
│   ├── predict.py                  # Batch holdout prediction script
│   └── logging_config.py           # PII-free structured JSON stdout logger
├── tests/
│   ├── test_clean.py
│   └── test_api.py
├── Dockerfile
├── mlflow.db                       # Local SQLite MLflow tracking & model registry backend
├── params.yaml                     # Paths, features, MLflow & promotion config
└── requirements.txt
```

## Setup

Python **3.12** is used across the Docker image and CI workflow.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Pipeline & Usage

### 1. Data Versioning (DVC)

`data/raw/train.csv` and `data/raw/later.csv` are git-ignored and tracked via DVC (`.dvc` pointer files in `data/raw/`):

```bash
dvc pull
```

To re-track updated raw datasets:

```bash
dvc add data/raw/train.csv data/raw/later.csv
git add data/raw/*.dvc .gitignore
```

### 2. Data Audit

Run the 7 programmatic data-quality checks across `train.csv`, `later.csv`, and `holdout_features.csv`:

```bash
python -m src.mp284.audit
```

Audited issues (recorded in `reports/findings.yaml` and handled in `src/mp284/clean.py`):
- **Leaking column:** `delivered_min_from_receipt` dropped before training/inference.
- **Unit mixup:** `distance_km` in `Central` recorded in meters (`factor: 1000`, converted back to km).
- **Sentinel value:** `rider_age == -999` (`40` rows) replaced with `NaN` for pipeline median imputation.
- **Stuck sensor:** `wait_at_station_min == 0.8` during `2026-03-29`..`2026-04-20` in `train.csv` replaced with `NaN`.
- **Spelling variants:** `transport` normalized to `3` canonical levels (`bicycle`, `local_train`, `scooter`).

### 3. Model Training & MLflow Tracking (v1)

Train candidate models (`Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor`, `HistGradientBoostingRegressor`), log runs to `sqlite:///mlflow.db`, register the best model as `mp284-delivery-model`, and save `models/model.joblib`:

```bash
python -m src.mp284.train
```

**Logged v1 experiment results (`mp284-tiffin-relay`):**
- `ridge`: `val_mae = 2.2424` (registered as v1)
- `gradient_boosting`: `val_mae = 2.5132`
- `hist_gradient_boosting`: `val_mae = 2.5338`
- `random_forest`: `val_mae = 3.0994`

To inspect runs and registered models in the MLflow UI:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 4. Drift Monitoring & Challenger Retraining (v2)

Compute 10-bin PSI (`train.csv` vs `later.csv`), evaluate v1 MAE by `route_zone`, retrain a v2 challenger on cleaned `train.csv` + the first 70% of `later.csv` (by `date`), and compare v1 vs v2 on the last 30% check split against `promotion_threshold: 0.15` in `params.yaml`:

```bash
python -m src.mp284.monitor
```

**Monitoring results (`reports/findings.yaml`):**
- **Most drifted feature:** `tiffins` (`PSI = 3.3619`)
- **Worst-served group (v1 on `later.csv`):** `Old City` (`MAE = 20.5218` vs `Central` `3.7228` and `Suburb` `3.6701`)
- **Check split evaluation:** v1 `MAE = 12.3887` -> v2 `MAE = 8.7946` (~29% reduction)
- **Decision:** `promote` — `mp284-delivery-model` **v2** promoted to `@champion` and saved to `models/model.joblib`.

### 5. Batch Holdout Predictions

Generate predictions for `data/raw/holdout_features.csv` (`250` rows) into `predictions/holdout_predictions.csv`:

```bash
python -m src.mp284.predict
```

### 6. Prediction API

Start the FastAPI service locally:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Endpoints:
- `GET /health` — returns `{"status": "ok"}`.
- `POST /predict` — validates inputs (`tiffins <= 95`, `temp_c >= 5`), returns `{"prediction": <float>}`, and emits PII-free single-line JSON logs to `stdout`.

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "distance_km": 13.7,
    "tiffins": 56,
    "handovers": 2,
    "wait_at_station_min": 20.9,
    "rider_age": 37.0,
    "temp_c": 17.5,
    "transport": "scooter",
    "route_zone": "Central"
  }'
```

### 7. Docker & Kubernetes

Build and run the container image:

```bash
docker build -t mp284-api:1.0 .
docker run --rm -p 8000:8000 mp284-api:1.0
```

Deploy to Kubernetes (`3` replicas behind `mp284-svc` ClusterIP `80 -> 8000`):

```bash
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
```

### 8. Testing & CI

Run the unit and API test suite locally:

```bash
python -m pytest -v
```

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) automatically runs `pytest -v` on Python `3.12` on every push and pull request.
