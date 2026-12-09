"""Streamlit demo for Employee Attrition Prediction (AIT511 Problem 3.8)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS = ROOT / "models"
FIGURES = ROOT / "outputs" / "figures"
METRICS = ROOT / "outputs" / "metrics"

GITHUB_URL = "https://github.com/Krishnabh-Das/ML-project-2-IIITB"
APP_URL = "https://krishnabh-das-ml-project-2-iiitb-appstreamlit-app-y9qvti.streamlit.app/"

# Prefer showing common HR fields first; rest under Advanced.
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
}


def list_model_names() -> list[str]:
    return sorted(p.stem for p in MODELS.glob("*.joblib") if p.stem != "best_model")


def label(name: str) -> str:
    return FRIENDLY_NAMES.get(name, name)


@st.cache_resource
def load_model(name: str):
    path = MODELS / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(path)
    return joblib.load(path)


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


def inject_classic_css() -> None:
    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1100px; }
        h1 { font-size: 1.85rem !important; font-weight: 650 !important; letter-spacing: -0.02em; }
        .subtle { color: #5c6570; font-size: 0.95rem; margin-bottom: 1.1rem; }
        .result-box {
            border: 1px solid #d8dee6;
            border-radius: 8px;
            padding: 1rem 1.1rem;
            background: #fafbfc;
            margin-top: 0.75rem;
        }
        .result-yes { border-left: 4px solid #c0392b; }
        .result-no { border-left: 4px solid #1e7e34; }
        div[data-testid="stMetric"] {
            background: #fff;
            border: 1px solid #e6ebf1;
            border-radius: 8px;
            padding: 0.6rem 0.8rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_feature_inputs(feature_cols, cat_uniques, num_defaults) -> dict:
    inputs = {}
    primary = [c for c in PRIMARY_FEATURES if c in feature_cols]
    advanced = [c for c in feature_cols if c not in primary]

    st.markdown("##### Employee profile")
    cols = st.columns(3)
    for i, col in enumerate(primary):
        slot = cols[i % 3]
        with slot:
            if col in cat_uniques:
                options = cat_uniques[col]
                inputs[col] = st.selectbox(col, options=options, index=0, key=f"feat_{col}")
            else:
                default = float(num_defaults.get(col, 0.0))
                inputs[col] = st.number_input(col, value=default, key=f"feat_{col}")

    if advanced:
        with st.expander("Additional attributes", expanded=False):
            cols2 = st.columns(3)
            for i, col in enumerate(advanced):
                slot = cols2[i % 3]
                with slot:
                    if col in cat_uniques:
                        options = cat_uniques[col]
                        inputs[col] = st.selectbox(col, options=options, index=0, key=f"feat_{col}")
                    else:
                        default = float(num_defaults.get(col, 0.0))
                        inputs[col] = st.number_input(col, value=default, key=f"feat_{col}")
    return inputs


def main() -> None:
    st.set_page_config(
        page_title="Employee Attrition Prediction",
        page_icon="📋",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_classic_css()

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

    # Sidebar
    with st.sidebar:
        st.markdown("### Settings")
        default_idx = model_names.index(best_name) if best_name in model_names else 0
        selected = st.selectbox(
            "Model",
            options=model_names,
            index=default_idx,
            format_func=label,
        )
        st.caption(f"Recommended: {label(best_name)}")
        st.divider()
        st.markdown("**Project**")
        st.markdown("AIT511 · Problem 3.8")
        st.markdown(f"[GitHub]({GITHUB_URL})")
        st.markdown(f"[Live app]({APP_URL})")

    st.title("Employee Attrition Prediction")
    st.markdown(
        '<p class="subtle">Predict whether an employee is likely to leave, compare models, '
        "and review held-out benchmarks.</p>",
        unsafe_allow_html=True,
    )

    tabs = st.tabs(["Predict", "Benchmarks", "Diagnostics", "About"])

    with tabs[0]:
        inputs = render_feature_inputs(
            schema["feature_columns"],
            schema.get("categorical_uniques", {}),
            schema.get("numeric_defaults", {}),
        )

        predict = st.button("Run prediction", type="primary", use_container_width=False)

        if predict:
            feature_cols = schema["feature_columns"]
            row = pd.DataFrame([inputs])[feature_cols]

            try:
                model = load_model(selected)
                pred, proba = predict_one(model, row)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Prediction failed for {label(selected)}: {exc}")
                return

            css_class = "result-yes" if pred == 1 else "result-no"
            outcome = "Likely to leave" if pred == 1 else "Likely to stay"
            attr_label = "Yes" if pred == 1 else "No"
            st.markdown(
                f'<div class="result-box {css_class}">'
                f"<b>Result</b> · {label(selected)}<br/>"
                f"<span style='font-size:1.25rem'>{outcome}</span> "
                f"(Attrition = {attr_label})"
                f"</div>",
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Model", label(selected))
            m2.metric("Prediction", attr_label)
            m3.metric(
                "Attrition probability",
                "—" if proba is None else f"{proba:.1%}",
            )
            if proba is not None:
                st.progress(min(max(proba, 0.0), 1.0))

            st.markdown("#### Model comparison on this profile")
            rows_out = []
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
                    rows_out.append(
                        {
                            "Model": label(name),
                            "Prediction": "Error",
                            "Probability": None,
                            "Best model": "Yes" if name == best_name else "",
                            "Selected": "Yes" if name == selected else "",
                            "Note": str(exc),
                        }
                    )
            st.dataframe(pd.DataFrame(rows_out), use_container_width=True, hide_index=True)

    with tabs[1]:
        st.markdown("#### Held-out test benchmarks")
        if comparison is not None:
            best_row = comparison.iloc[0]
            c1, c2, c3 = st.columns(3)
            c1.metric("Best model", label(str(best_row["model"])))
            c2.metric("Test F1", f"{best_row['test_f1']:.3f}")
            c3.metric("ROC-AUC", f"{best_row['test_roc_auc']:.3f}")

            show = comparison.copy()
            show.insert(0, "Rank", range(1, len(show) + 1))
            show["model"] = show["model"].map(label)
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
            st.dataframe(show, use_container_width=True, hide_index=True)

            chart_path = FIGURES / "10_model_comparison_f1.png"
            heat = FIGURES / "11_metrics_heatmap.png"
            col_a, col_b = st.columns(2)
            with col_a:
                if chart_path.exists():
                    st.image(str(chart_path), caption="Test F1 by model")
            with col_b:
                if heat.exists():
                    st.image(str(heat), caption="Metrics heatmap")
        else:
            st.warning("Benchmark file not found.")

    with tabs[2]:
        st.markdown("#### Diagnostics")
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
        st.markdown(
            f"""
### Overview
Binary classification for employee attrition using the IBM HR Analytics dataset.

### Models
Logistic Regression (L1/L2), Naive Bayes, LDA, Decision Tree, Random Forest,
Gradient Boosting, SVC, and PCA + Logistic Regression.

**Selected best model:** {label(best_name)} (highest held-out test F1).

### Notes
- Dataset is synthetic / for coursework.
- Feature associations are correlational, not causal.
- App URL: {APP_URL}
- Repository: {GITHUB_URL}
- Dataset: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
"""
        )


if __name__ == "__main__":
    main()
