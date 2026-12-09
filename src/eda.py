"""Exploratory data analysis for IBM HR Employee Attrition."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocess import engineer_features, load_raw_dataframe  # noqa: E402
from src.utils import DROP_COLS, FIGURES_DIR, NOTES_DIR, TARGET_COL, ensure_dirs  # noqa: E402

sns.set_theme(style="whitegrid", context="notebook")


def _save(fig: plt.Figure, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def run_eda() -> dict:
    ensure_dirs()
    df = load_raw_dataframe()
    df = engineer_features(df)
    drop = [c for c in DROP_COLS if c in df.columns]
    df_model = df.drop(columns=drop)

    # Normalize target display
    attrition = df_model[TARGET_COL]
    if attrition.dtype != object:
        attrition = attrition.map({1: "Yes", 0: "No", "1": "Yes", "0": "No"})
    rate = (attrition.astype(str).str.lower() == "yes").mean()

    observations = []
    observations.append(
        f"Dataset shape after dropping ID/constant columns: {df_model.shape[0]} rows, "
        f"{df_model.shape[1]} columns (including target)."
    )
    observations.append(
        f"Missing values total: {int(df_model.isna().sum().sum())} "
        f"(IBM HR is typically complete)."
    )
    observations.append(
        f"Class imbalance: attrition rate = {rate:.1%} Yes vs {1 - rate:.1%} No. "
        "Primary metrics should emphasise F1/recall/PR-AUC for the minority class."
    )

    # 1. Target distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    order = ["No", "Yes"]
    counts = attrition.astype(str).value_counts().reindex(order).fillna(0)
    sns.barplot(x=counts.index, y=counts.values, ax=ax, palette=["#4C78A8", "#E45756"])
    ax.set_title("Attrition Class Distribution")
    ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, str(int(v)), ha="center")
    _save(fig, "01_target_distribution.png")

    # 2. Numeric distributions (selected)
    num_cols = [
        c
        for c in [
            "Age",
            "MonthlyIncome",
            "YearsAtCompany",
            "TotalWorkingYears",
            "DistanceFromHome",
            "JobSatisfaction",
        ]
        if c in df_model.columns
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.ravel()
    for i, col in enumerate(num_cols):
        sns.histplot(df_model[col], kde=True, ax=axes[i], color="#4C78A8")
        axes[i].set_title(col)
    for j in range(len(num_cols), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Selected Numeric Feature Distributions", y=1.02)
    _save(fig, "02_numeric_distributions.png")
    observations.append(
        "Numeric features such as MonthlyIncome and YearsAtCompany are right-skewed; "
        "tree models handle this well while linear/SVM models benefit from scaling."
    )

    # 3. Attrition by key categoricals
    cat_cols = [
        c
        for c in ["OverTime", "Department", "JobRole", "MaritalStatus", "BusinessTravel"]
        if c in df_model.columns
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()
    tmp = df_model.copy()
    tmp["_attr"] = (tmp[TARGET_COL].astype(str).str.lower().isin(["yes", "1"])).astype(int)
    for i, col in enumerate(cat_cols):
        rates = tmp.groupby(col)["_attr"].mean().sort_values(ascending=False)
        sns.barplot(x=rates.values, y=rates.index.astype(str), ax=axes[i], color="#F58518")
        axes[i].set_title(f"Attrition rate by {col}")
        axes[i].set_xlabel("Attrition rate")
    for j in range(len(cat_cols), len(axes)):
        axes[j].axis("off")
    _save(fig, "03_attrition_by_category.png")
    if "OverTime" in tmp.columns:
        ot = tmp.groupby("OverTime")["_attr"].mean()
        observations.append(
            "OverTime shows a strong association with attrition "
            f"(rates: { {k: round(float(v), 3) for k, v in ot.items()} }). "
            "Association is correlational, not causal."
        )

    # 4. Correlation heatmap (numeric)
    num_df = tmp.select_dtypes(include=[np.number]).copy()
    if "_attr" not in num_df.columns:
        num_df["_attr"] = tmp["_attr"]
    # Limit to manageable set
    corr_cols = [
        c
        for c in [
            "Age",
            "MonthlyIncome",
            "YearsAtCompany",
            "TotalWorkingYears",
            "YearsInCurrentRole",
            "JobSatisfaction",
            "EnvironmentSatisfaction",
            "WorkLifeBalance",
            "DistanceFromHome",
            "TenureRatio",
            "IncomePerYearExp",
            "_attr",
        ]
        if c in num_df.columns
    ]
    corr = num_df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Correlation Heatmap (selected numeric features)")
    _save(fig, "04_correlation_heatmap.png")
    observations.append(
        "Tenure and income-related features are correlated with each other; "
        "attrition correlations are modest individually, suggesting a multi-factor pattern."
    )

    # 5. Boxplots income / years by attrition
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.boxplot(data=tmp, x=TARGET_COL, y="MonthlyIncome", ax=axes[0], palette="Set2")
    axes[0].set_title("MonthlyIncome by Attrition")
    if "YearsAtCompany" in tmp.columns:
        sns.boxplot(data=tmp, x=TARGET_COL, y="YearsAtCompany", ax=axes[1], palette="Set2")
        axes[1].set_title("YearsAtCompany by Attrition")
    _save(fig, "05_boxplots_by_attrition.png")
    observations.append(
        "Employees who left tend to have lower tenure and often lower monthly income "
        "in the sample; outliers exist in income for both classes."
    )

    notes_path = NOTES_DIR / "eda_observations.md"
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    notes_path.write_text(
        "# EDA Observations\n\n" + "\n".join(f"- {o}" for o in observations) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {notes_path}")
    for o in observations:
        print("-", o)
    return {"observations": observations, "attrition_rate": float(rate)}


if __name__ == "__main__":
    run_eda()
