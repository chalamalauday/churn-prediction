import platform
import sys
from datetime import datetime, timezone

import pandas as pd
import sklearn
import imblearn
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.components.data_ingestion import DataIngestion
from src.components.data_validation import DataValidation
from src.components.data_transformation import build_preprocessor
from src.components.model_evaluation import evaluate_classifier, plot_model_comparison
from src.components.model_trainer import ModelTrainer
from src.config import (
    METADATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_SEED,
    FIGURES_DIR,
)
from src.logger import get_logger
from src.utils import save_joblib, save_json


def run_training() -> dict:
    logger = get_logger()
    ingestion = DataIngestion()
    data = ingestion.load_data()
    DataValidation.validate_training_data(data)

    X_train, X_test, y_train, y_test = ingestion.split_data(data)
    trainer = ModelTrainer()
    comparison = []
    fitted_candidates = {}

    for name, classifier in trainer.get_candidates().items():
        pipeline = ImbPipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ])
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=StratifiedKFold(
                n_splits=5, shuffle=True, random_state=RANDOM_SEED
            ),
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
            n_jobs=-1,
        )
        pipeline.fit(X_train, y_train)
        fitted_candidates[name] = pipeline
        comparison.append({
            "model": name,
            "accuracy": float(scores["test_accuracy"].mean()),
            "precision": float(scores["test_precision"].mean()),
            "recall": float(scores["test_recall"].mean()),
            "f1": float(scores["test_f1"].mean()),
            "roc_auc": float(scores["test_roc_auc"].mean()),
        })

    tuned = trainer.tune_promising_model(X_train, y_train)
    test_metrics = evaluate_classifier(
        tuned.model_name, tuned.pipeline, X_test, y_test
    )
    test_metrics["cv_f1"] = tuned.cv_score

    plot_model_comparison(comparison, FIGURES_DIR / "model_comparison.png")
    save_joblib(tuned.pipeline, MODEL_PATH)
    save_json(comparison, METRICS_PATH)

    metadata = {
        "selected_model_name": tuned.model_name,
        "hyperparameters": tuned.best_params,
        "evaluation_metrics": test_metrics,
        "cross_validation_comparison": comparison,
        "required_input_features": [
            column for column in X_train.columns
        ],
        "training_timestamp": datetime.now(timezone.utc).isoformat(),
        "dependency_versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "imbalanced_learn": imblearn.__version__,
        },
        "random_seed": RANDOM_SEED,
        "decision_threshold": 0.5,
    }
    save_json(metadata, METADATA_PATH)
    logger.info("Training completed. Selected model: %s", tuned.model_name)
    logger.info("Held-out test metrics: %s", test_metrics)
    return test_metrics
