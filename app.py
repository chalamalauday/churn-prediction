import os
from flask import Flask, jsonify, render_template, request

from src.pipeline.predict_pipeline import PredictionPipeline


app = Flask(__name__)
predictor = PredictionPipeline()

CATEGORICAL_OPTIONS = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": ["Yes", "No"],
    "Partner": ["Yes", "No"],
    "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"],
    "MultipleLines": ["No phone service", "No", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}


@app.get("/")
def index():
    return render_template("index.html", categorical_options=CATEGORICAL_OPTIONS)


@app.post("/predict")
def form_predict():
    try:
        customer = request.form.to_dict()
        for field in ("tenure", "MonthlyCharges", "TotalCharges"):
            customer[field] = float(customer[field])
        result = predictor.predict(customer)
        suggestions = retention_suggestions(result["risk_category"])
        return render_template(
            "result.html", result=result, suggestions=suggestions
        )
    except (ValueError, KeyError, FileNotFoundError) as error:
        return render_template(
            "index.html",
            categorical_options=CATEGORICAL_OPTIONS,
            error=str(error),
        ), 400


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a JSON object"}), 400
    try:
        result = predictor.predict(payload)
        return jsonify(result)
    except (ValueError, KeyError, FileNotFoundError) as error:
        return jsonify({"error": str(error)}), 400


@app.get("/health")
def health():
    try:
        if predictor.model is None:
            predictor.load_model()
        return jsonify({"status": "healthy", "model_loaded": True})
    except Exception as error:
        return jsonify({
            "status": "unhealthy",
            "model_loaded": False,
            "error": str(error),
        }), 503


def retention_suggestions(risk_category: str) -> list[str]:
    if risk_category == "High":
        return [
            "Offer a retention call and review contract options.",
            "Check technical support and service issues.",
            "Consider a personalized discount or service upgrade.",
        ]
    if risk_category == "Medium":
        return [
            "Send a proactive satisfaction check.",
            "Highlight support and loyalty benefits.",
            "Review pricing and billing preferences.",
        ]
    return [
        "Continue normal service monitoring.",
        "Use loyalty and referral programs.",
        "Keep customers informed about useful plan features.",
    ]


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
        debug=os.environ.get("FLASK_DEBUG", "0") == "1",
    )
