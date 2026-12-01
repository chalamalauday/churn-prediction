from dataclasses import dataclass
from typing import Any

import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from imblearn.under_sampling import EditedNearestNeighbours

from src.components.data_transformation import build_preprocessor
from src.config import CATEGORICAL_COLUMNS, RANDOM_SEED


@dataclass
class TrainingResult:
    model_name: str
    pipeline: Any
    best_params: dict
    cv_score: float


class ModelTrainer:
    def get_candidates(self) -> dict[str, Any]:
        return {
            "Logistic Regression": LogisticRegression(
                class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED
            ),
            "Decision Tree": DecisionTreeClassifier(
                class_weight="balanced", random_state=RANDOM_SEED
            ),
            "Random Forest": RandomForestClassifier(
                class_weight="balanced", n_estimators=150,
                random_state=RANDOM_SEED, n_jobs=-1
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                random_state=RANDOM_SEED
            ),
            "SVM": SVC(
                class_weight="balanced", probability=True,
                random_state=RANDOM_SEED
            ),
        }

    def tune_promising_model(
        self, X_train: pd.DataFrame, y_train: pd.Series
    ) -> TrainingResult:
        X_train = X_train.copy()
        for column in ["tenure", "MonthlyCharges", "TotalCharges"]:
            X_train[column] = pd.to_numeric(X_train[column], errors="coerce")
            X_train[column] = X_train[column].fillna(X_train[column].median())
        for column in CATEGORICAL_COLUMNS:
            X_train[column] = X_train[column].fillna(
                X_train[column].mode().iloc[0]
            )
        smote = SMOTENC(
            categorical_features=CATEGORICAL_COLUMNS,
            random_state=RANDOM_SEED,
        )
        pipeline = ImbPipeline([
            ("smote", smote),
            ("preprocessor", build_preprocessor()),
            ("enn", EditedNearestNeighbours(n_neighbors=3)),
            ("classifier", LogisticRegression(
                max_iter=1000, random_state=RANDOM_SEED
            )),
        ])
        grid = {
            "classifier__C": [0.1, 1.0, 10.0],
            "classifier__class_weight": [None, "balanced"],
        }
        search = GridSearchCV(
            pipeline,
            grid,
            scoring={"f1": "f1", "recall": "recall"},
            refit="f1",
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED),
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        return TrainingResult(
            "Logistic Regression + SMOTENC + ENN",
            search.best_estimator_,
            search.best_params_,
            float(search.cv_results_["mean_test_f1"][search.best_index_]),
        )
