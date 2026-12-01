import pandas as pd

from src.components.data_ingestion import DataIngestion
from src.components.data_validation import DataValidation
from src.components.data_transformation import build_preprocessor


def test_dataset_loads_and_has_required_shape():
    data = DataIngestion().load_data()
    assert data.shape[0] == 7043
    DataValidation.validate_training_data(data)


def test_preprocessor_has_numeric_and_categorical_outputs():
    data = DataIngestion().load_data()
    X = data.drop(columns=["Churn", "customerID"])
    transformed = build_preprocessor().fit_transform(X)
    assert transformed.shape[0] == len(data)
    assert transformed.shape[1] > 20
