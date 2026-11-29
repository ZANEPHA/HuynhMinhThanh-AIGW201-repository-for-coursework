"""Data pipeline: load, validate, clean, split and preprocess the IBM HR attrition data."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
CLASSIFICATION_TARGET = "Attrition"
REGRESSION_TARGET = "MonthlyIncome"
DROP_COLUMNS = ["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"]
REQUIRED_COLUMNS = [
    "Age", "Attrition", "BusinessTravel", "DailyRate", "Department",
    "DistanceFromHome", "Education", "EducationField", "EmployeeCount",
    "EmployeeNumber", "EnvironmentSatisfaction", "Gender", "HourlyRate",
    "JobInvolvement", "JobLevel", "JobRole", "JobSatisfaction", "MaritalStatus",
    "MonthlyIncome", "MonthlyRate", "NumCompaniesWorked", "Over18", "OverTime",
    "PercentSalaryHike", "PerformanceRating", "RelationshipSatisfaction",
    "StandardHours", "StockOptionLevel", "TotalWorkingYears",
    "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany",
    "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
]


def load_data(path) -> pd.DataFrame:
    """Read the CSV and check that every expected column is present."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop constant/identifier columns and encode Attrition as 1 (Yes) / 0 (No)."""
    if df.isna().any().any():
        raise ValueError("Dataset contains missing values")
    if not set(df["Attrition"].unique()) <= {"Yes", "No"}:
        raise ValueError("Attrition must contain only 'Yes' or 'No'")
    out = df.drop(columns=DROP_COLUMNS).copy()
    out["Attrition"] = (out["Attrition"] == "Yes").astype(int)
    return out


def feature_columns(df: pd.DataFrame, target: str) -> list[str]:
    """Features for a target: never the target itself and never Attrition."""
    return [c for c in df.columns if c not in {target, CLASSIFICATION_TARGET}]


def split_data(df: pd.DataFrame, target: str, test_size: float = 0.2, seed: int = SEED):
    """Return X_train, X_test, y_train, y_test; stratified for the classification target."""
    X = df[feature_columns(df, target)]
    y = df[target]
    stratify = y if target == CLASSIFICATION_TARGET else None
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=stratify)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Scale numeric columns and one-hot encode categorical ones (dense output, unfitted)."""
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ],
        sparse_threshold=0,
    )
