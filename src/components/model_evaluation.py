from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import FIGURES_DIR


def evaluate_classifier(name: str, model, X_test: pd.DataFrame, y_test):
    predictions = model.predict(X_test)
    probabilities = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else None
    )
    metrics = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
            if probabilities is not None
            else 0.0
        ),
    }
    metrics["confusion_matrix"] = confusion_matrix(
        y_test, predictions
    ).tolist()
    return metrics


def plot_model_comparison(results: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(results)
    ax = table.plot(
        x="model",
        y=["accuracy", "precision", "recall", "f1", "roc_auc"],
        kind="bar",
        figsize=(12, 6),
    )
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_xticklabels(table["model"], rotation=35, ha="right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
