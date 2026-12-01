from pathlib import Path
import os


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_PATH = RAW_DATA_DIR / "telco_churn.csv"
ORIGINAL_DATA_PATH = RAW_DATA_DIR / "Telco_customer_churn.xlsx"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "model.joblib"
METRICS_PATH = ARTIFACT_DIR / "model_metrics.json"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RANDOM_SEED = 42
TEST_SIZE = 0.20

TARGET_COLUMN = "Churn"
DROP_COLUMNS = ["customerID"]
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLUMNS = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
REQUIRED_COLUMNS = (
    [TARGET_COLUMN]
    + ["customerID"]
    + NUMERIC_COLUMNS
    + CATEGORICAL_COLUMNS
)
