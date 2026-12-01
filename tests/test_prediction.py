import pytest

from src.pipeline.predict_pipeline import PredictionPipeline


VALID_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": "No",
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 75.5,
    "TotalCharges": 900.0,
}


def test_prediction_output_format_if_model_exists():
    predictor = PredictionPipeline()
    try:
        predictor.load_model()
    except FileNotFoundError:
        pytest.skip("Model artifact is created by python train.py")

    result = predictor.predict(VALID_CUSTOMER)
    assert result["churn"] in {"Yes", "No"}
    assert result["risk_category"] in {"Low", "Medium", "High"}
    assert 0.0 <= result["churn_probability"] <= 1.0


def test_invalid_numeric_input_is_rejected():
    predictor = PredictionPipeline()
    customer = dict(VALID_CUSTOMER)
    customer["MonthlyCharges"] = "not-a-number"
    with pytest.raises(ValueError, match="Invalid numeric"):
        predictor.predict(customer)
