# Project Explanation and Interview Preparation

## Binary classification

The target is `1` for churn and `0` for no churn. Logistic Regression and tree or support-vector classifiers learn patterns that map customer features to a churn probability or class.

## Preprocessing

Numeric features use median imputation and standard scaling. Categorical features use most-frequent imputation and one-hot encoding inside a `ColumnTransformer`. Learned operations fit only on training folds.

## SMOTE and SMOTEENN

SMOTE creates synthetic minority examples. SMOTENC is used because the data contains categorical fields and ordinary SMOTE could create unrealistic fractional categories. Edited Nearest Neighbours removes ambiguous or noisy resampled examples. Resampling is applied only to training folds, never the held-out test set or inference.

## Class weights

Logistic Regression, Decision Tree, Random Forest, and SVM models use class weights where supported. Class weights cost misclassification differently and can improve minority recall.

## Metrics

- Precision: proportion of predicted churners that are actual churners.
- Recall: proportion of actual churners detected.
- F1: balance between precision and recall.
- ROC-AUC: ranking quality across thresholds.
- Accuracy alone is insufficient because the dataset is imbalanced.

## Leakage prevention

The dataset is split with stratified sampling and `random_state=42`. Preprocessing is inside pipelines and cross-validation, so test or validation values do not affect fitted transformations.

## Model persistence

The complete fitted imblearn pipeline is stored with `joblib`. It contains preprocessing, resampling configuration, and the trained classifier.

## Flask and Docker

Flask exposes form and JSON prediction endpoints and a health check. Gunicorn serves the app in a Python 3.11 slim Docker container under a non-root user.
