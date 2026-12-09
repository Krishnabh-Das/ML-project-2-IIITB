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


def list_model_names() -> list[str]:
    names = sorted(
        p.stem
        for p in MODELS.glob("*.joblib")
        if p.stem != "best_model"
    )
    return names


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


def main() -> None:
    st.set_page_config(page_title="Employee Attrition Predictor", layout="wide")
    st.title("Employee Attrition Prediction")
    st.caption("AIT511 Machine Learning Project-II · Problem 3.8")

    st.info(
        "Educational demo using the synthetic IBM HR Analytics Attrition dataset. "
        "Predictions support workforce planning discussion only and are **not** causal "
        "HR decisions or guarantees that an employee will leave."
    )

    try:
        schema, comparison, final = load_meta()
        model_names = list_model_names()
        if not model_names:
            raise FileNotFoundError("No trained *.joblib models found in models/")
    except Exception as exc:  # noqa: BLE001
        st.error(
            "Model artifacts not found. From the project root run:\n\n"
            "`python -m src.run_all`\n\n"
            f"Details: {exc}"
        )
        return

    best_name = final.get("final_model", model_names[0])
    if best_name not in model_names and "svc" in model_names:
        best_name = "svc"

    tabs = st.tabs(["Predict", "Model Comparison", "Diagnostics", "About"])

    with tabs[0]:
        st.subheader("Enter employee attributes")

        default_idx = model_names.index(best_name) if best_name in model_names else 0
        selected = st.selectbox(
            "Choose model for prediction",
            options=model_names,
            index=default_idx,
            help="All models include their own preprocessing pipeline.",
        )
        st.caption(
            f"Default / best held-out model: **`{best_name}`** "
            "(highest test F1 for Attrition=Yes)."
        )

        cols = st.columns(3)
        inputs = {}
        feature_cols = schema["feature_columns"]
        cat_uniques = schema.get("categorical_uniques", {})
        num_defaults = schema.get("numeric_defaults", {})

        for i, col in enumerate(feature_cols):
            slot = cols[i % 3]
            with slot:
                if col in cat_uniques:
                    options = cat_uniques[col]
                    inputs[col] = st.selectbox(col, options=options, index=0, key=f"feat_{col}")
                else:
                    default = float(num_defaults.get(col, 0.0))
                    inputs[col] = st.number_input(col, value=default, key=f"feat_{col}")

        if st.button("Predict attrition risk", type="primary"):
            row = pd.DataFrame([inputs])[feature_cols]

            try:
                model = load_model(selected)
                pred, proba = predict_one(model, row)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Prediction failed for `{selected}`: {exc}")
                return

            st.markdown(f"### Selected model: `{selected}`")
            if pred == 1:
                st.error("Prediction: **Likely to leave (Attrition = Yes)**")
            else:
                st.success("Prediction: **Likely to stay (Attrition = No)**")
            if proba is not None:
                st.metric("Estimated probability of attrition", f"{proba:.1%}")
                st.progress(min(max(proba, 0.0), 1.0))

            # All-models comparison on the same input
            st.markdown("### All-models comparison (same input)")
            rows_out = []
            for name in model_names:
                try:
                    m = load_model(name)
                    p, pr = predict_one(m, row)
                    rows_out.append(
                        {
                            "model": name,
                            "prediction": "Yes (leave)" if p == 1 else "No (stay)",
                            "attrition_probability": None if pr is None else round(pr, 4),
                            "is_best_model": name == best_name,
                            "is_selected": name == selected,
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    rows_out.append(
                        {
                            "model": name,
                            "prediction": f"ERROR: {exc}",
                            "attrition_probability": None,
                            "is_best_model": name == best_name,
                            "is_selected": name == selected,
                        }
                    )
            cmp_df = pd.DataFrame(rows_out)
            st.dataframe(cmp_df, use_container_width=True)
            st.caption(
                "Highlight: `is_best_model` marks the project’s final model (best test F1). "
                "`is_selected` marks the model used for the main prediction above."
            )

    with tabs[1]:
        st.subheader("Held-out test comparison (benchmarks)")
        if comparison is not None:
            best_f1_model = comparison.iloc[0]["model"]
            st.success(
                f"**Best performer by test F1:** `{best_f1_model}` "
                f"(F1={comparison.iloc[0]['test_f1']:.3f}, "
                f"ROC-AUC={comparison.iloc[0]['test_roc_auc']:.3f})"
            )
            show = comparison.copy()
            show.insert(0, "rank", range(1, len(show) + 1))
            st.dataframe(show, use_container_width=True)
            chart_path = FIGURES / "10_model_comparison_f1.png"
            if chart_path.exists():
                st.image(str(chart_path), caption="Test F1 comparison — higher is better")
            heat = FIGURES / "11_metrics_heatmap.png"
            if heat.exists():
                st.image(str(heat), caption="Metrics heatmap across models")
        else:
            st.warning("comparison.csv not found.")

    with tabs[2]:
        st.subheader("Diagnostics")
        final_name = final.get("final_model", best_name)
        c1, c2 = st.columns(2)
        with c1:
            cm = FIGURES / f"cm_{final_name}.png"
            if cm.exists():
                st.image(str(cm), caption=f"Confusion matrix — {final_name}")
            roc = FIGURES / "13_roc_top_models.png"
            if roc.exists():
                st.image(str(roc), caption="ROC curves")
        with c2:
            fi = FIGURES / "12_feature_importance.png"
            if fi.exists():
                st.image(str(fi), caption="Permutation feature importance")
            pca = FIGURES / "06_pca_projection.png"
            if pca.exists():
                st.image(str(pca), caption="PCA projection")

    with tabs[3]:
        st.markdown(
            f"""
### Problem
Organisations want to anticipate employee turnover. This app demonstrates classifiers
trained on work-related, demographic, compensation, satisfaction, and tenure attributes.

### Models available
Logistic Regression (L1/L2), Naive Bayes, LDA, Decision Tree, Random Forest, Gradient Boosting,
SVC, and PCA + Logistic Regression. Switch models on the **Predict** tab.

**Final / best model:** `{best_name}` (highest held-out test F1).

### Intended use
- Course demonstration and educational exploration
- Comparing model behaviour on the same employee profile

### Limitations
- Dataset is **synthetic/fictional** IBM HR data
- Associations are correlational; do not treat them as causal proof
- Class imbalance and limited sample size constrain generalisation
- Not a production HR system; do not use for individual employment decisions

### Links
- Dataset: [Kaggle — IBM HR Analytics Attrition](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
- Code repository: [{GITHUB_URL}]({GITHUB_URL})
"""
        )


if __name__ == "__main__":
    main()
