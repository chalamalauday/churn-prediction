from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    NUMERIC_COLUMNS,
    RANDOM_SEED,
    RAW_DATA_PATH,
    TEST_SIZE,
)


class DataIngestion:
    def __init__(self, data_path: Path = RAW_DATA_PATH):
        self.data_path = data_path

    def load_data(self) -> pd.DataFrame:
        if not self.data_path.exists():
            raise FileNotFoundError(
                f"Dataset not found at {self.data_path}. "
                "Run the setup step or place the IBM dataset CSV at this path."
            )
        return pd.read_csv(self.data_path)

    def split_data(self, data: pd.DataFrame):
        X = data.drop(columns=["Churn", "customerID"], errors="ignore")
        y = data["Churn"]
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            random_state=RANDOM_SEED,
            stratify=y,
        )
        return X_train, X_test, y_train, y_test
