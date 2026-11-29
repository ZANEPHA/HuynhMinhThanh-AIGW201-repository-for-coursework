"""Train, evaluate, persist and use the attrition classifier and the income regressor."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.pipeline import (
    CLASSIFICATION_TARGET,
    REGRESSION_TARGET,
    SEED,
    build_preprocessor,
    split_data,
)

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
TARGETS = {"classifier": CLASSIFICATION_TARGET, "regressor": REGRESSION_TARGET}


def _candidates(kind: str) -> dict:
    if kind == "classifier":
        return {
            "logreg": LogisticRegression(class_weight="balanced", max_iter=1000),
            "random_forest": RandomForestClassifier(
                n_estimators=300, class_weight="balanced", random_state=SEED
            ),
        }
    return {
        "linear": LinearRegression(),
        "random_forest": RandomForestRegressor(n_estimators=300, random_state=SEED),
    }


def _evaluate(kind: str, pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    if kind == "classifier":
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        metrics = {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, proba),
        }
    else:
        pred = pipe.predict(X_test)
        metrics = {
            "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
            "mae": mean_absolute_error(y_test, pred),
            "r2": r2_score(y_test, pred),
        }
    return {name: round(float(value), 4) for name, value in metrics.items()}


def build_schema(X: pd.DataFrame) -> dict:
    """Describe each feature (type, allowed values/range, default) for input validation."""
    schema = {}
    for column in X.columns:
        series = X[column]
        if pd.api.types.is_numeric_dtype(series):
            schema[column] = {
                "type": "num",
                "min": float(series.min()),
                "max": float(series.max()),
                "default": float(series.median()),
            }
        else:
            schema[column] = {
                "type": "cat",
                "choices": sorted(series.unique().tolist()),
                "default": series.mode().iloc[0],
            }
    return schema


def _train(df: pd.DataFrame, kind: str, models_dir) -> dict:
    target = TARGETS[kind]
    X_train, X_test, y_train, y_test = split_data(df, target)

    metrics, fitted = {}, {}
    for name, estimator in _candidates(kind).items():
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", estimator)])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        metrics[name] = _evaluate(kind, pipe, X_test, y_test)

    if kind == "classifier":
        best = max(metrics, key=lambda n: metrics[n]["roc_auc"])
    else:
        best = min(metrics, key=lambda n: metrics[n]["rmse"])

    features = list(X_train.columns)
    bundle = {
        "kind": kind,
        "target": target,
        "best": best,
        "pipeline": fitted[best],
        "features": features,
        "schema": build_schema(df[features]),
        "metrics": metrics,
    }
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, models_dir / f"{kind}.joblib")
    return {**bundle, "X_test": X_test, "y_test": y_test}


def train_classifier(df: pd.DataFrame, models_dir=MODELS_DIR) -> dict:
    return _train(df, "classifier", models_dir)


def train_regressor(df: pd.DataFrame, models_dir=MODELS_DIR) -> dict:
    return _train(df, "regressor", models_dir)


def train_all(df: pd.DataFrame, models_dir=MODELS_DIR) -> dict:
    return {
        "classifier": train_classifier(df, models_dir),
        "regressor": train_regressor(df, models_dir),
    }


def load_model(kind: str, models_dir=MODELS_DIR) -> dict:
    path = Path(models_dir) / f"{kind}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No saved {kind} at {path}. Run models.train_all(df) first.")
    return joblib.load(path)


def _frame(record: dict, bundle: dict) -> pd.DataFrame:
    return pd.DataFrame([record])[bundle["features"]]


def predict_attrition(record: dict, bundle: dict) -> dict:
    """Probability that the described employee leaves. `record` must hold every feature."""
    probability = float(bundle["pipeline"].predict_proba(_frame(record, bundle))[0, 1])
    return {"will_leave": bool(probability >= 0.5), "probability": round(probability, 4)}


def predict_income(record: dict, bundle: dict) -> dict:
    """Predicted MonthlyIncome for the described employee. `record` must hold every feature."""
    value = float(bundle["pipeline"].predict(_frame(record, bundle))[0])
    return {"monthly_income": round(value, 2)}
