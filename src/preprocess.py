"""Leakage-safe preprocessing utilities for attrition classification."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import (  # noqa: E402
    DROP_COLS,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
    ensure_dirs,
    raw_csv_path,
)


def load_raw_dataframe() -> pd.DataFrame:
    path = raw_csv_path()
    if not path.exists():
        raise FileNotFoundError(f"Raw data not found at {path}. Run download_data.py first.")
    return pd.read_csv(path)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lightweight, justified feature engineering (no target leakage)."""
    out = df.copy()
    if {"TotalWorkingYears", "YearsAtCompany"}.issubset(out.columns):
        out["TenureRatio"] = np.where(
            out["TotalWorkingYears"] > 0,
            out["YearsAtCompany"] / out["TotalWorkingYears"],
            0.0,
        )
    if {"YearsInCurrentRole", "YearsAtCompany"}.issubset(out.columns):
        out["RoleStability"] = np.where(
            out["YearsAtCompany"] > 0,
            out["YearsInCurrentRole"] / out["YearsAtCompany"],
            0.0,
        )
    if {"MonthlyIncome", "TotalWorkingYears"}.issubset(out.columns):
        out["IncomePerYearExp"] = out["MonthlyIncome"] / (out["TotalWorkingYears"] + 1)
    return out


def prepare_xy(df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.Series]:
    if df is None:
        df = load_raw_dataframe()
    df = engineer_features(df)
    drop = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=drop)
    y = df[TARGET_COL].map({"Yes": 1, "No": 0})
    if y.isna().any():
        # Already numeric 0/1 in some mirrors
        y = pd.to_numeric(df[TARGET_COL], errors="coerce")
        if set(y.dropna().unique()) - {0, 1}:
            y = df[TARGET_COL].astype(str).str.lower().map({"yes": 1, "no": 0, "1": 1, "0": 0})
    X = df.drop(columns=[TARGET_COL])
    return X, y.astype(int)


def split_data(X: pd.DataFrame, y: pd.Series):
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def get_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    return numeric, categorical


def build_preprocessor(X: pd.DataFrame, scale_numeric: bool = True) -> ColumnTransformer:
    numeric, categorical = get_feature_types(X)
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(num_steps)
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric),
            ("cat", categorical_pipe, categorical),
        ]
    )


def build_model_pipeline(estimator, X: pd.DataFrame, scale_numeric: bool = True) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(X, scale_numeric=scale_numeric)),
            ("model", estimator),
        ]
    )


def save_split_metadata(X_train, X_test, y_train, y_test) -> None:
    ensure_dirs()
    meta = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_attrition_rate": float(y_train.mean()),
        "test_attrition_rate": float(y_test.mean()),
        "n_features_raw": int(X_train.shape[1]),
        "numeric_features": get_feature_types(X_train)[0],
        "categorical_features": get_feature_types(X_train)[1],
        "dropped_columns": DROP_COLS,
        "engineered_features": ["TenureRatio", "RoleStability", "IncomePerYearExp"],
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
    }
    from src.utils import save_json, DATA_PROCESSED

    save_json(meta, DATA_PROCESSED / "split_meta.json")


if __name__ == "__main__":
    ensure_dirs()
    X, y = prepare_xy()
    X_train, X_test, y_train, y_test = split_data(X, y)
    save_split_metadata(X_train, X_test, y_train, y_test)
    print(f"Prepared X={X.shape}, attrition rate={y.mean():.3f}")
    print(f"Train={len(X_train)}, Test={len(X_test)}")
