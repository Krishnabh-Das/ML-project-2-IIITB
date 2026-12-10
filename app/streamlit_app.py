"""Streamlit demo for Employee Attrition Prediction (AIT511 Problem 3.8)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent if (_HERE.parent / "models").exists() else Path.cwd()
if not (ROOT / "models").exists() and (Path.cwd() / "models").exists():
    ROOT = Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS = ROOT / "models"
FIGURES = ROOT / "outputs" / "figures"
METRICS = ROOT / "outputs" / "metrics"

GITHUB_URL = "https://github.com/Krishnabh-Das/ML-project-2-IIITB"

PRIMARY_FEATURES = [
    "Age",
    "Gender",
    "MaritalStatus",
    "Department",
    "JobRole",
    "JobLevel",
    "OverTime",
    "BusinessTravel",
    "MonthlyIncome",
    "DistanceFromHome",
    "YearsAtCompany",
    "TotalWorkingYears",
    "YearsInCurrentRole",
    "JobSatisfaction",
    "EnvironmentSatisfaction",
    "WorkLifeBalance",
    "JobInvolvement",
]

ENGINEERED = {"TenureRatio", "RoleStability", "IncomePerYearExp"}

FRIENDLY_NAMES = {
    "logistic_regression_l1": "Logistic Regression (L1)",
    "logistic_regression_l2": "Logistic Regression (L2)",
    "naive_bayes": "Naive Bayes",
    "lda": "LDA",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "svc": "Support Vector Classifier (SVC)",
    "pca_logistic_regression": "PCA + Logistic Regression",
    "knn": "K-Nearest Neighbors",
    "neural_network_mlp": "Neural Network (MLP)",
    "cluster_features_logistic": "Cluster Features + Logistic",
}


def list_model_names() -> list[str]:
    return sorted(p.stem for p in MODELS.glob("*.joblib") if p.stem != "best_model")


def label(name: str) -> str:
    return FRIENDLY_NAMES.get(name, name)


def patch_imputers(obj) -> None:
    """Fix sklearn version mismatch: SimpleImputer missing _fill_dtype after unpickle."""
    if obj is None or obj in ("drop", "passthrough"):
        return
    if isinstance(obj, SimpleImputer):
        if not hasattr(obj, "_fill_dtype"):
            obj._fill_dtype = np.float64
        # Also ensure statistics_ dtype is usable
        if hasattr(obj, "statistics_") and obj.statistics_ is not None:
            try:
                obj.statistics_ = np.asarray(obj.statistics_)
            except Exception:  # noqa: BLE001
                pass
    if hasattr(obj, "named_steps"):
        for step in obj.named_steps.values():
            patch_imputers(step)
    if hasattr(obj, "transformers_"):
        for _, trans, _ in obj.transformers_:
            patch_imputers(trans)
    if hasattr(obj, "steps"):
        for _, step in obj.steps:
            patch_imputers(step)


@st.cache_resource
def load_model(name: str):
    path = MODELS / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(path)
    model = joblib.load(path)
    patch_imputers(model)
    return model


@st.cache_data
def load_meta():
    schema = json.loads((MODELS / "feature_schema.json").read_text(encoding="utf-8"))
    comparison = (
        pd.read_csv(METRICS / "comparison.csv")
        if (METRICS / "comparison.csv").exists()
        else None
    )
    final = {}
    if (METRICS / "final_model.json").exists():
        final = json.loads((METRICS / "final_model.json").read_text(encoding="utf-8"))
    return schema, comparison, final


def predict_one(model, row: pd.DataFrame) -> tuple[int, float | None]:
    pred = int(model.predict(row)[0])
    proba = None
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(row)[0, 1])
    return pred, proba


def add_engineered(values: dict) -> dict:
    out = dict(values)
    total = float(out.get("TotalWorkingYears", 0) or 0)
    years_co = float(out.get("YearsAtCompany", 0) or 0)
    years_role = float(out.get("YearsInCurrentRole", 0) or 0)
    income = float(out.get("MonthlyIncome", 0) or 0)
    out["TenureRatio"] = (years_co / total) if total > 0 else 0.0
    out["RoleStability"] = (years_role / years_co) if years_co > 0 else 0.0
    out["IncomePerYearExp"] = income / (total + 1.0)
    return out


def build_row(inputs: dict, feature_cols: list[str], cat_uniques: dict, num_defaults: dict) -> pd.DataFrame:
    values = dict(inputs)
    for c in feature_cols:
        if c in ENGINEERED:
            continue
        if c not in values or values[c] is None:
            if c in cat_uniques:
                values[c] = cat_uniques[c][0]
            else:
                values[c] = num_defaults.get(c, 0.0)
    values = add_engineered(values)
    row = {}
    for c in feature_cols:
        if c in cat_uniques:
            row[c] = str(values[c])
        else:
            row[c] = float(values[c])
    return pd.DataFrame([row], columns=feature_cols)


def render_feature_inputs(feature_cols, cat_uniques, num_defaults) -> dict:
    inputs = {}
    editable = [c for c in feature_cols if c not in ENGINEERED]
    primary = [c for c in PRIMARY_FEATURES if c in editable]
    advanced = [c for c in editable if c not in primary]

    st.subheader("Employee profile")
    cols = st.columns(3)
    for i, col in enumerate(primary):
        with cols[i % 3]:
            if col in cat_uniques:
                options = cat_uniques[col]
                inputs[col] = st.selectbox(col, options=options, index=0, key=f"feat_{col}")
            else:
                default = float(num_defaults.get(col, 0.0))
                if col in {
                    "Age",
                    "JobLevel",
                    "DistanceFromHome",
                    "YearsAtCompany",
                    "TotalWorkingYears",
                    "YearsInCurrentRole",
                    "JobSatisfaction",
                    "EnvironmentSatisfaction",
                    "WorkLifeBalance",
                    "JobInvolvement",
                }:
                    inputs[col] = st.number_input(
                        col, value=int(default), step=1, key=f"feat_{col}"
                    )
                else:
                    inputs[col] = st.number_input(col, value=default, key=f"feat_{col}")

    if advanced:
        with st.expander("Additional attributes", expanded=False):
            cols2 = st.columns(3)
            for i, col in enumerate(advanced):
                with cols2[i % 3]:
                    if col in cat_uniques:
                        options = cat_uniques[col]
                        inputs[col] = st.selectbox(
                            col, options=options, index=0, key=f"feat_{col}"
                        )
                    else:
                        default = float(num_defaults.get(col, 0.0))
                        inputs[col] = st.number_input(col, value=default, key=f"feat_{col}")
    return inputs


def main() -> None:
    st.set_page_config(
        page_title="Employee Attrition Prediction",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    try:
        schema, comparison, final = load_meta()
        model_names = list_model_names()
        if not model_names:
            raise FileNotFoundError("No trained *.joblib models found in models/")
    except Exception as exc:  # noqa: BLE001
        st.error("Model artifacts not found. Run `python -m src.run_all` from the project root.")
        st.caption(str(exc))
        return

    best_name = final.get("final_model", model_names[0])
    if best_name not in model_names and "svc" in model_names:
        best_name = "svc"

    import sklearn

    with st.sidebar:
        st.header("Settings")
        default_idx = model_names.index(best_name) if best_name in model_names else 0
        selected = st.selectbox(
            "Model",
            options=model_names,
            index=default_idx,
            format_func=label,
        )
        st.caption(f"Recommended: {label(best_name)}")
        st.caption(f"Runtime: Python + scikit-learn {sklearn.__version__}")
        if st.button("Reload models"):
            load_model.clear()
            st.rerun()
        st.divider()
        st.markdown("**AIT511 · Problem 3.8**")
        st.link_button("GitHub repository", GITHUB_URL)

    st.title("Employee Attrition Prediction")
    st.caption("Predict attrition risk, switch models, and review benchmarks.")

    tabs = st.tabs(["Predict", "Benchmarks", "Diagnostics", "About"])

    with tabs[0]:
        inputs = render_feature_inputs(
            schema["feature_columns"],
            schema.get("categorical_uniques", {}),
            schema.get("numeric_defaults", {}),
        )

        if st.button("Run prediction", type="primary"):
            try:
                row = build_row(
                    inputs,
                    schema["feature_columns"],
                    schema.get("categorical_uniques", {}),
                    schema.get("numeric_defaults", {}),
                )
                model = load_model(selected)
                pred, proba = predict_one(model, row)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Prediction failed for {label(selected)}: {exc}")
                return

            if pred == 1:
                st.warning(f"**Result:** Likely to leave (Attrition = Yes) — {label(selected)}")
            else:
                st.success(f"**Result:** Likely to stay (Attrition = No) — {label(selected)}")

            prob_txt = "N/A" if proba is None else f"{proba:.1%}"
            st.write(
                f"**Model:** {label(selected)}  \n"
                f"**Prediction:** {'Yes' if pred == 1 else 'No'}  \n"
                f"**Attrition probability:** {prob_txt}"
            )
            if proba is not None:
                st.progress(min(max(proba, 0.0), 1.0))

            st.subheader("Model comparison on this profile")
            rows_out = []
            errors = []
            for name in model_names:
                try:
                    m = load_model(name)
                    p, pr = predict_one(m, row)
                    rows_out.append(
                        {
                            "Model": label(name),
                            "Prediction": "Leave" if p == 1 else "Stay",
                            "Probability": None if pr is None else round(pr, 4),
                            "Best model": "Yes" if name == best_name else "",
                            "Selected": "Yes" if name == selected else "",
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{label(name)}: {exc}")
                    rows_out.append(
                        {
                            "Model": label(name),
                            "Prediction": "Error",
                            "Probability": None,
                            "Best model": "Yes" if name == best_name else "",
                            "Selected": "Yes" if name == selected else "",
                        }
                    )

            st.dataframe(pd.DataFrame(rows_out), width="stretch", hide_index=True)
            if errors:
                with st.expander("Model errors"):
                    for e in errors:
                        st.write(e)

    with tabs[1]:
        st.subheader("Held-out test benchmarks")
        if comparison is not None:
            best_row = comparison.iloc[0]
            st.write(
                f"**Best model:** {label(str(best_row['model']))}  \n"
                f"**Test F1:** {float(best_row['test_f1']):.3f}  \n"
                f"**ROC-AUC:** {float(best_row['test_roc_auc']):.3f}"
            )

            show = comparison.copy()
            show.insert(0, "Rank", range(1, len(show) + 1))
            show["model"] = show["model"].map(lambda x: label(str(x)))
            show = show.rename(
                columns={
                    "model": "Model",
                    "best_cv_f1": "CV F1",
                    "test_accuracy": "Accuracy",
                    "test_precision": "Precision",
                    "test_recall": "Recall",
                    "test_f1": "F1",
                    "test_roc_auc": "ROC-AUC",
                    "test_pr_auc": "PR-AUC",
                }
            )
            st.dataframe(show, width="stretch", hide_index=True)

            col_a, col_b = st.columns(2)
            chart_path = FIGURES / "10_model_comparison_f1.png"
            heat = FIGURES / "11_metrics_heatmap.png"
            with col_a:
                if chart_path.exists():
                    st.image(str(chart_path), caption="Test F1 by model")
            with col_b:
                if heat.exists():
                    st.image(str(heat), caption="Metrics heatmap")
        else:
            st.warning("Benchmark file not found.")

    with tabs[2]:
        st.subheader("Diagnostics")
        final_name = final.get("final_model", best_name)
        c1, c2 = st.columns(2)
        with c1:
            cm = FIGURES / f"cm_{final_name}.png"
            if cm.exists():
                st.image(str(cm), caption=f"Confusion matrix — {label(final_name)}")
            roc = FIGURES / "13_roc_top_models.png"
            if roc.exists():
                st.image(str(roc), caption="ROC curves")
        with c2:
            fi = FIGURES / "12_feature_importance.png"
            if fi.exists():
                st.image(str(fi), caption="Feature importance")
            pca = FIGURES / "06_pca_projection.png"
            if pca.exists():
                st.image(str(pca), caption="PCA projection")

    with tabs[3]:
        st.subheader("About")
        st.markdown(
            f"""
Binary classification for employee attrition using the IBM HR Analytics dataset.

**Models:** Logistic Regression (L1/L2), Naive Bayes, LDA, Decision Tree, Random Forest,
Gradient Boosting, SVC, PCA + Logistic, KNN, Neural Network (MLP), and Cluster-features Logistic.
Unsupervised support: PCA, K-Means, GMM, Hierarchical clustering, DBSCAN.

**Best model:** {label(best_name)} (highest held-out test F1).

**Links**
- GitHub: {GITHUB_URL}
- Dataset: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

**Note:** Dataset is synthetic (coursework). Associations are correlational, not causal.
"""
        )


if __name__ == "__main__":
    main()
