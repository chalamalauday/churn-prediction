from typing import Iterable

import pandas as pd

from src.config import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, REQUIRED_COLUMNS


class DataValidation:
    @staticmethod
    def validate_training_data(data: pd.DataFrame) -> None:
        missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        if data["Churn"].isna().any():
            raise ValueError("Target column contains missing values")
        invalid = set(data["Churn"].dropna().unique()) - {0, 1}
        if invalid:
            raise ValueError(f"Target column must contain only 0/1, found {invalid}")
        for column in NUMERIC_COLUMNS:
            pd.to_numeric(data[column], errors="raise")

    @staticmethod
    def validate_inference_data(data: pd.DataFrame) -> None:
        required = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
        missing = [column for column in required if column not in data.columns]
        if missing:
            raise ValueError(f"Missing required features: {missing}")
        unexpected = set(data.columns) - set(required)
        extra = sorted(unexpected)
        if extra:
            raise ValueError(f"Unexpected features: {extra}")
