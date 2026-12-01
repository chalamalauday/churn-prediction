# Telecom Customer Churn Prediction

An end-to-end Python and Flask application that predicts whether a telecom customer is likely to churn. The repository includes a reusable ML pipeline, stratified evaluation, SMOTENC + ENN resampling, model tuning, persisted artifacts, tests, Docker, and Render configuration.

## Contents

- [Project overview](#business-problem)
- [Dataset and features](#dataset)
- [Training methodology](#training-methodology)
- [Evaluation results](#verified-results)
- [Quickstart](#local-setup)
- [Web application and API](#api)
- [Tests](#tests)
- [Docker and Render](#docker)
- [Repository layout](#project-structure)
- [Limitations](#limitations)

## Business problem

Churn reduces recurring revenue and increases acquisition costs. This project estimates individual churn risk from account, service, and billing features so retention teams can prioritize outreach.

> Predictions are decision-support estimates, not guaranteed outcomes.

## Dataset

The project uses the 7,043-record IBM Telco Customer Churn workbook (`Telco_customer_churn.xlsx` in the project root). It was normalized to `data/raw/telco_churn.csv` with 21 standard columns.

The target is `Churn` (`1` = churn, `0` = retained). `customerID` is excluded from model features. `TotalCharges` is numeric; blank values are imputed by the training pipeline. The data is split 80/20 using stratification and random seed 42. The held-out test split is not resampled.

The IBM workbook variant contains 33 source columns. Normalization keeps the standard 21 customer, service, billing, and target columns used by this project.

## Training methodology

The preprocessing `ColumnTransformer` imputes numeric values with the median, scales numeric fields, imputes categories with the most frequent value, and one-hot encodes categorical fields. It is fitted within training folds to avoid preprocessing leakage.

Five classifiers are compared using five-fold `StratifiedKFold`: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and SVM. Class weights are used where supported. The tuning stage uses a pipeline with SMOTENC and Edited Nearest Neighbours, then tunes Logistic Regression with F1 as its refit score. SMOTENC respects categorical fields while synthesizing minority samples; ENN removes selected ambiguous samples. Resampling occurs only inside training folds.

Accuracy alone can conceal poor minority-class detection on an imbalanced churn dataset. Precision, recall, F1, and ROC-AUC are included to show trade-offs. The final served model is the tuned SMOTENC + ENN pipeline; compare its test results with cross-validation results carefully, as they are different evaluation sets.

## Verified results

The untouched 20% test set produced:

| Metric | Result |
|---|---:|
| Accuracy | 77.64% |
| Precision | 56.88% |
| Recall | 65.24% |
| F1 | 60.77% |
| ROC-AUC | 82.56% |

Confusion matrix: `[[850, 185], [130, 244]]`.

Five-fold cross-validation comparison:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 75.83% | 52.95% | 80.94% | 63.99% | 85.88% |
| Decision Tree | 74.09% | 51.15% | 50.17% | 50.64% | 66.46% |
| Random Forest | 78.03% | 57.44% | 66.22% | 61.51% | 84.00% |
| Gradient Boosting | 80.81% | 66.64% | 55.65% | 60.63% | 86.29% |
| SVM | 76.13% | 53.33% | 80.40% | 64.10% | 84.80% |

The tuned candidate uses Logistic Regression with SMOTENC and Edited Nearest Neighbours. Tuning selected `C=10.0` and `class_weight="balanced"` with a mean cross-validation F1 of 63.23%.

The selected pipeline's final held-out F1 is 60.77%. These results are a baseline for a learning project, not a production guarantee; probability calibration and threshold selection require separate validation.

## Architecture

```mermaid
flowchart LR
    A[Excel dataset] --> B[CSV normalization]
    B --> C[Data validation]
    C --> D[Train/test split]
    D --> E[Preprocessing pipeline]
    E --> F[Cross-validation and tuning]
    F --> G[Held-out evaluation]
    G --> H[model.joblib]
    H --> I[Flask form/API]
```

## Local setup

The project has been tested with Python 3.11. From PowerShell at the repository root:

```powershell
py -3.11 -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python train.py
python app.py
```

Open `http://localhost:8000`.

To start the web app without retraining, first ensure `artifacts/model.joblib` is present (it is included in this repository).

## Training

```powershell
python train.py
```

Artifacts are written to `artifacts/model.joblib`, `artifacts/model_metrics.json`, and `artifacts/model_metadata.json`.
The persisted pipeline is loaded once per Flask process. Only load trusted model artifacts.

## API

`GET /health`

```json
{"status":"healthy","model_loaded":true}
```

`POST /api/predict`

```json
{
  "gender":"Female",
  "SeniorCitizen":"No",
  "Partner":"Yes",
  "Dependents":"No",
  "tenure":12,
  "PhoneService":"Yes",
  "MultipleLines":"No",
  "InternetService":"Fiber optic",
  "OnlineSecurity":"No",
  "OnlineBackup":"Yes",
  "DeviceProtection":"No",
  "TechSupport":"No",
  "StreamingTV":"Yes",
  "StreamingMovies":"No",
  "Contract":"Month-to-month",
  "PaperlessBilling":"Yes",
  "PaymentMethod":"Electronic check",
  "MonthlyCharges":75.5,
  "TotalCharges":900.0
}
```

Example response:

```json
{
  "churn":"Yes",
  "churn_probability":0.61,
  "risk_category":"Medium",
  "decision_threshold":0.5
}
```

Risk bands: Low (<35%), Medium (35% to <65%), High (>=65%). The churn class threshold is 0.5. This project's probabilities have not been calibrated.

Form-based prediction is available at `GET /` and `POST /predict`. The JSON endpoint requires all 19 feature fields shown above. Missing or invalid fields return an HTTP 400 response with an error message.

## Tests

```powershell
python -m pytest -v
```

## Docker

```powershell
docker build -t telecom-churn .
docker run --rm -p 8000:8000 -e PORT=8000 telecom-churn
```

The Docker image includes `artifacts/model.joblib`, generated by `python train.py`. It runs Gunicorn as a non-root user.
To test the running service, open `http://localhost:8000/health` or post the JSON example above to `/api/predict`.

## Render

1. Push the repository to GitHub.
2. Create a new Render Web Service.
3. Select Docker deployment.
4. Use `render.yaml` or set the Dockerfile path to `./Dockerfile`.
5. Set `FLASK_DEBUG=0`.
6. Configure the health check at `/health`.

Actual deployment requires Render account authorization.

## Project structure

```text
.
├── app.py
├── train.py
├── main.py
├── artifacts/                # Fitted model, metrics, and metadata
├── data/raw/                 # Normalized CSV used for training
├── notebooks/                # EDA, preprocessing, experiment notebooks
├── reports/figures/          # Model comparison plot
├── src/
│   ├── components/           # Ingestion, validation, transforms, training
│   └── pipeline/             # Train and predict entry points
├── static/                   # CSS and minimal JavaScript
├── templates/                # Flask pages
├── tests/
├── Dockerfile
├── render.yaml
└── requirements.txt
```

## Notebooks and artifacts

- `notebooks/01_EDA.ipynb` explores the dataset and target distribution.
- `notebooks/02_Preprocessing.ipynb` demonstrates the reusable transformer.
- `notebooks/03_Model_Experimentation.ipynb` reads the saved metrics and plot.
- `reports/figures/model_comparison.png` visualizes cross-validation metrics.
- `artifacts/model_metadata.json` records training details and dependency versions.

## Limitations

- Probabilities are not calibrated and should not be interpreted as guaranteed outcomes.
- Risk bands are documented UI thresholds: Low below 35%, Medium from 35% to below 65%, and High at 65% or above.
- The available workbook variant includes more source fields than the normalized training schema.

## Future improvements

- Calibrate probabilities with held-out validation data.
- Optimize a recall-oriented threshold using out-of-fold predictions.
- Add drift and prediction monitoring.
- Expand integration tests and CI/CD.
