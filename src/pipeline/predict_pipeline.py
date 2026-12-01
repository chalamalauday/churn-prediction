from pathlib import Path

import pandas as pd

from src.config import CATEGORICAL_COLUMNS, MODEL_PATH, NUMERIC_COLUMNS
from src.utils import load_joblib
from src.components.data_validation import DataValidation


class PredictionPipeline:
    def __init__(self, model_path: Path = MODEL_PATH):
        self.model_path = model_path
        self.model = None

    def load_model(self):
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {self.model_path}. Run python train.py."
            )
        self.model = load_joblib(self.model_path)

    def predict(self, customer: dict) -> dict:
        if self.model is None:
            self.load_model()
        frame = pd.DataFrame([customer])
        DataValidation.validate_inference_data(frame)
        for column in NUMERIC_COLUMNS:
            try:
                frame[column] = pd.to_numeric(frame[column], errors="raise")
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid numeric value for {column}") from error
            if pd.isna(frame.at[0, column]):
                raise ValueError(f"{column} cannot be blank")

        probability = float(self.model.predict_proba(frame)[0, 1])
        threshold = 0.5
        prediction = int(probability >= threshold)
        if probability < 0.35:
            risk = "Low"
        elif probability < 0.65:
            risk = "Medium"
        else:
            risk = "High"
        return {
            "churn": "Yes" if prediction == 1 else "No",
            "churn_probability": probability,
            "risk_category": risk,
            "decision_threshold": threshold,
        }
