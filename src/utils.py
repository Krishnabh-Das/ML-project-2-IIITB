"""Shared paths and helpers for the Employee Attrition project."""
from __future__ import annotations

import json
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "outputs" / "figures"
METRICS_DIR = ROOT / "outputs" / "metrics"
NOTES_DIR = ROOT / "outputs" / "notes"
REPORT_DIR = ROOT / "report"
APP_DIR = ROOT / "app"

RAW_CSV_NAME = "WA_Fn-UseC_-HR-Employee-Attrition.csv"
DATASET_SOURCE = (
    "https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset"
)
DATASET_MIRROR = (
    "https://raw.githubusercontent.com/IBM/employee-attrition-aif360/master/"
    "data/emp_attrition.csv"
)
# Fallback mirrors if primary mirror fails
DATASET_MIRRORS = [
    DATASET_MIRROR,
    "https://raw.githubusercontent.com/klaudia-nazarko/hr-analytics/master/"
    "WA_Fn-UseC_-HR-Employee-Attrition.csv",
    "https://raw.githubusercontent.com/sharmaroshan/Employee-Attrition/master/"
    "WA_Fn-UseC_-HR-Employee-Attrition.csv",
]

DROP_COLS = ["EmployeeCount", "Over18", "StandardHours", "EmployeeNumber"]
TARGET_COL = "Attrition"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def ensure_dirs() -> None:
    for path in [
        DATA_RAW,
        DATA_PROCESSED,
        MODELS_DIR,
        FIGURES_DIR,
        METRICS_DIR,
        NOTES_DIR,
        REPORT_DIR,
        APP_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def raw_csv_path() -> Path:
    return DATA_RAW / RAW_CSV_NAME


def save_json(obj: dict | list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_model(obj, name: str) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / name
    joblib.dump(obj, path)
    return path


def load_model(name: str):
    return joblib.load(MODELS_DIR / name)
