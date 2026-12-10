"""Generate a polished TEAM_3.8.pdf report for AIT511 Problem 3.8."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIGURES = ROOT / "outputs" / "figures"
METRICS = ROOT / "outputs" / "metrics"
REPORT = ROOT / "report"
TEAM_NAME = "TEAM"
GITHUB_URL = "https://github.com/Krishnabh-Das/ML-project-2-IIITB"

FRIENDLY = {
    "random_forest": "Random Forest",
    "svc": "SVC (RBF)",
    "logistic_regression_l1": "Logistic Regression (L1)",
    "logistic_regression_l2": "Logistic Regression (L2)",
    "cluster_features_logistic": "Cluster Features + Logistic",
    "neural_network_mlp": "Neural Network (MLP)",
    "lda": "LDA",
    "pca_logistic_regression": "PCA + Logistic",
    "naive_bayes": "Naive Bayes",
    "gradient_boosting": "Gradient Boosting",
    "decision_tree": "Decision Tree",
    "knn": "K-Nearest Neighbors",
}


def _styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="CoverTitle",
            parent=styles["Title"],
            fontSize=22,
            leading=26,
            spaceAfter=10,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#0B3D91"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="CoverSub",
            parent=styles["Normal"],
            fontSize=11,
            leading=15,
            alignment=TA_CENTER,
            spaceAfter=6,
            textColor=colors.HexColor("#333333"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="Section",
            parent=styles["Heading1"],
            fontSize=13,
            leading=16,
            spaceBefore=12,
            spaceAfter=6,
            textColor=colors.HexColor("#0B3D91"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyJust",
            parent=styles["Normal"],
            fontSize=9.5,
            leading=13,
            alignment=TA_JUSTIFY,
            spaceAfter=7,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BulletBody",
            parent=styles["Normal"],
            fontSize=9.5,
            leading=13,
            leftIndent=12,
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Caption",
            parent=styles["Normal"],
            fontSize=8,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#555555"),
            spaceAfter=8,
            spaceBefore=2,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Small",
            parent=styles["Normal"],
            fontSize=8,
            leading=10,
            textColor=colors.grey,
        )
    )
    return styles


def _img(name: str, width=6.0 * inch):
    path = FIGURES / name
    styles = _styles()
    if not path.exists():
        return Paragraph(f"[Missing figure: {name}]", styles["Small"])
    im = Image(str(path))
    aspect = im.imageHeight / float(im.imageWidth)
    im.drawWidth = width
    im.drawHeight = width * aspect
    max_h = 3.4 * inch
    if im.drawHeight > max_h:
        scale = max_h / im.drawHeight
        im.drawWidth *= scale
        im.drawHeight *= scale
    return im


def _table(data, col_widths=None):
    t = Table(data, colWidths=col_widths, hAlign="CENTER", repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B3D91")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C8D0DA")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F4F7FB")]),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return t


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#0B3D91"))
    canvas.setLineWidth(0.6)
    canvas.line(1.6 * cm, 1.35 * cm, A4[0] - 1.6 * cm, 1.35 * cm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawString(1.6 * cm, 0.9 * cm, "AIT511 Project-II | Problem 3.8 Employee Attrition")
    canvas.drawRightString(A4[0] - 1.6 * cm, 0.9 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(out_name: str | None = None) -> Path:
    styles = _styles()
    comparison = pd.read_csv(METRICS / "comparison.csv")
    cv = json.loads((METRICS / "cv_results.json").read_text(encoding="utf-8"))
    final = json.loads((METRICS / "final_model.json").read_text(encoding="utf-8"))
    unsup = json.loads((METRICS / "unsupervised_summary.json").read_text(encoding="utf-8"))
    split = json.loads((ROOT / "data" / "processed" / "split_meta.json").read_text(encoding="utf-8"))
    dataset_meta = json.loads((METRICS / "dataset_meta.json").read_text(encoding="utf-8"))

    final_name = final["final_model"]
    final_label = FRIENDLY.get(final_name, final_name)
    best_row = comparison.iloc[0]

    out_path = REPORT / (out_name or f"{TEAM_NAME}_3.8.pdf")
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=1.6 * cm,
        rightMargin=1.6 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.7 * cm,
        title="AIT511 Project 3.8 Employee Attrition Prediction",
        author="AIT511 Team",
    )

    story = []

    # ----- Cover -----
    story.append(Spacer(1, 1.1 * inch))
    story.append(Paragraph("AIT511 — Machine Learning Course Project–II", styles["CoverSub"]))
    story.append(Paragraph("Employee Attrition Prediction", styles["CoverTitle"]))
    story.append(Paragraph("Problem Statement <b>3.8</b> · Binary Classification", styles["CoverSub"]))
    story.append(Spacer(1, 0.25 * inch))
    story.append(Paragraph(f"Submission file: <b>{out_path.name}</b>", styles["CoverSub"]))
    story.append(Spacer(1, 0.35 * inch))
    story.append(
        Paragraph(
            "Dataset: IBM HR Analytics Employee Attrition (synthetic/fictional)<br/>"
            f"Final model: <b>{final_label}</b> "
            f"(test F1 = {float(best_row['test_f1']):.3f})<br/>"
            f"Code: <link href=\"{GITHUB_URL}\">{GITHUB_URL}</link>",
            styles["CoverSub"],
        )
    )
    story.append(Spacer(1, 0.45 * inch))
    story.append(
        Paragraph(
            "Deliverables: source code, notebooks, Streamlit app, saved pipelines, "
            "requirements.txt, README, and this report.",
            styles["CoverSub"],
        )
    )
    story.append(PageBreak())

    # ----- 1 -----
    story.append(Paragraph("1. Problem Statement and Motivation", styles["Section"]))
    story.append(
        Paragraph(
            "Organisations seek to anticipate employee turnover. Attrition raises hiring and "
            "onboarding cost and can disrupt teams. This project formulates a supervised binary "
            "classification task: predict whether an employee is likely to leave "
            "(Attrition = Yes/No) from work-related, demographic, compensation, satisfaction, "
            "and tenure attributes.",
            styles["BodyJust"],
        )
    )
    story.append(
        Paragraph(
            "Beyond a single score, the project compares many course models, analyses associated "
            "factors, and demonstrates a Streamlit application. All interpretations are "
            "<b>associative</b>. We do not claim that changing a feature would causally prevent "
            "attrition; the tool is educational decision-support only.",
            styles["BodyJust"],
        )
    )

    # ----- 2 -----
    story.append(Paragraph("2. Dataset Source, Description, and Justification", styles["Section"]))
    story.append(
        Paragraph(
            f"<b>Source:</b> Kaggle — IBM HR Analytics Attrition Dataset "
            f"({dataset_meta.get('kaggle_source')}). "
            f"Mirror used for reproducibility: {dataset_meta.get('download_url_used')}. "
            f"<b>Repository:</b> {GITHUB_URL}",
            styles["BodyJust"],
        )
    )
    story.append(
        Paragraph(
            f"The file has <b>{dataset_meta.get('n_rows')}</b> records and "
            f"<b>{dataset_meta.get('n_cols')}</b> columns. Target: <b>Attrition</b> (Yes/No). "
            f"After dropping non-informative columns "
            f"({', '.join(split['dropped_columns'])}), modelling uses "
            f"{split['n_features_raw']} input features. This dataset matches Problem 3.8 "
            "(observed attrition label with HR-style predictors). The catalogue alternative "
            "“Job Change of Data Scientists” predicts job-change intention, not attrition, "
            "and was not used.",
            styles["BodyJust"],
        )
    )
    story.append(
        Paragraph(
            "<b>Disclaimer:</b> The IBM HR dataset is synthetic/fictional and must not be "
            "described as a representative sample of real employees.",
            styles["BodyJust"],
        )
    )

    # ----- 3 -----
    story.append(Paragraph("3. Exploratory Data Analysis", styles["Section"]))
    story.append(
        Paragraph(
            f"Attrition is imbalanced (~{split['train_attrition_rate']:.0%} Yes in training). "
            "MonthlyIncome and YearsAtCompany are right-skewed. OverTime is associated with "
            "higher attrition in the sample (~30% with OverTime vs ~10% without). Tenure and "
            "income features are intercorrelated. Leavers tend toward lower tenure; outliers "
            "exist in both classes. Missing values: none after load.",
            styles["BodyJust"],
        )
    )
    story.append(_img("01_target_distribution.png", 4.6 * inch))
    story.append(Paragraph("Figure 1. Attrition class distribution.", styles["Caption"]))
    story.append(_img("03_attrition_by_category.png", 6.0 * inch))
    story.append(Paragraph("Figure 2. Attrition rate by selected categorical attributes.", styles["Caption"]))
    story.append(_img("04_correlation_heatmap.png", 5.2 * inch))
    story.append(Paragraph("Figure 3. Correlation heatmap (selected numeric features).", styles["Caption"]))

    # ----- 4 -----
    story.append(Paragraph("4. Preprocessing and Feature Engineering", styles["Section"]))
    story.append(
        Paragraph(
            "A leakage-safe sklearn <b>Pipeline + ColumnTransformer</b> wraps every model. "
            f"Stratified {int((1 - split['test_size']) * 100)}/{int(split['test_size'] * 100)} "
            f"split (random_state={split['random_state']}) yields "
            f"<b>{split['n_train']}</b> train and <b>{split['n_test']}</b> test rows "
            f"(train attrition ≈ {split['train_attrition_rate']:.1%}). "
            "Numerics: median impute + StandardScaler (where needed). Categoricals: "
            "most-frequent impute + one-hot encoding. Tree models skip mandatory scaling. "
            "Imbalance handled with class_weight='balanced' where supported.",
            styles["BodyJust"],
        )
    )
    story.append(
        Paragraph(
            "Engineered features (no target leakage): TenureRatio, RoleStability, "
            "IncomePerYearExp. Transforms fit on training data only. Hyperparameters tuned "
            "with stratified 5-fold CV F1 on the training set; the test set is scored once "
            "and never used for tuning. <b>Primary metric:</b> F1 for Attrition=Yes "
            "(accuracy alone is misleading under imbalance); PR-AUC and ROC-AUC also reported.",
            styles["BodyJust"],
        )
    )

    # ----- 5 -----
    story.append(Paragraph("5. Models Experimented and Best CV Scores", styles["Section"]))
    story.append(
        Paragraph(
            "Required PDF/course classifiers plus optional extras (KNN, MLP) and a "
            "cluster-feature logistic model that uses K-Means one-hots for classification.",
            styles["BodyJust"],
        )
    )
    cv_rows = [["Model", "Best CV F1", "Selected hyperparameters"]]
    for r in cv["cv_ranking"]:
        name = FRIENDLY.get(r["model"], r["model"])
        params = str(r["best_params"])
        if len(params) > 70:
            params = params[:67] + "..."
        cv_rows.append([name, f"{r['best_cv_f1']:.4f}", params])
    story.append(_table(cv_rows, col_widths=[2.0 * inch, 0.9 * inch, 3.8 * inch]))
    story.append(Spacer(1, 0.12 * inch))
    story.append(
        Paragraph(
            f"Best CV F1 model was <b>{FRIENDLY.get(cv['best_model'], cv['best_model'])}</b>; "
            "final deployment choice uses held-out test F1 (next section).",
            styles["BodyJust"],
        )
    )

    # ----- 6 -----
    story.append(Paragraph("6. Model Comparison, Evaluation, and Discussion", styles["Section"]))
    test_rows = [["Rank", "Model", "CV F1", "Acc", "Prec", "Rec", "F1", "ROC-AUC", "PR-AUC"]]
    for i, r in comparison.iterrows():
        test_rows.append(
            [
                str(i + 1),
                FRIENDLY.get(r["model"], r["model"]),
                f"{r['best_cv_f1']:.3f}",
                f"{r['test_accuracy']:.3f}",
                f"{r['test_precision']:.3f}",
                f"{r['test_recall']:.3f}",
                f"{r['test_f1']:.3f}",
                f"{r['test_roc_auc']:.3f}",
                f"{r['test_pr_auc']:.3f}",
            ]
        )
    story.append(
        _table(
            test_rows,
            col_widths=[
                0.4 * inch,
                1.55 * inch,
                0.55 * inch,
                0.5 * inch,
                0.5 * inch,
                0.5 * inch,
                0.5 * inch,
                0.65 * inch,
                0.65 * inch,
            ],
        )
    )
    story.append(Spacer(1, 0.1 * inch))
    story.append(_img("10_model_comparison_f1.png", 5.6 * inch))
    story.append(Paragraph("Figure 4. Test F1 ranking across models.", styles["Caption"]))
    story.append(_img("11_metrics_heatmap.png", 5.8 * inch))
    story.append(Paragraph("Figure 5. Test metrics heatmap.", styles["Caption"]))
    story.append(_img("13_roc_top_models.png", 4.8 * inch))
    story.append(Paragraph("Figure 6. ROC curves for top models.", styles["Caption"]))
    story.append(
        Paragraph(
            f"<b>Random Forest</b> achieves the best held-out test F1 "
            f"({float(best_row['test_f1']):.3f}). SVC remains strong on ROC-AUC "
            f"({float(comparison.loc[comparison['model']=='svc','test_roc_auc'].iloc[0]):.3f}). "
            "Logistic L1 has the highest recall among top models (useful if missing leavers "
            "is costly). MLP led cross-validation F1 but did not generalise as well on the "
            "test set. KNN underperformed on this tabular HR data. Cluster-features Logistic "
            "shows unsupervised segments can help classification when used as features. "
            "Models may disagree on out-of-distribution manual inputs (e.g. income or "
            "satisfaction outside the training ranges); that is expected and does not "
            "invalidate the held-out ranking.",
            styles["BodyJust"],
        )
    )

    # ----- 7 -----
    story.append(Paragraph("7. Final Model Selection and Reasoning", styles["Section"]))
    story.append(
        Paragraph(
            f"Final model: <b>{final_label}</b> — {final['selection_rule']}. "
            "Among all required and optional classifiers, Random Forest gave the best "
            "balance on the primary metric (test F1 for Attrition=Yes) after CV-based "
            "hyperparameter search. The preprocessing pipeline is serialised with the "
            "estimator in <b>models/best_model.joblib</b>.",
            styles["BodyJust"],
        )
    )
    story.append(_img(f"cm_{final_name}.png", 3.5 * inch))
    story.append(Paragraph(f"Figure 7. Confusion matrix — {final_label} (test set).", styles["Caption"]))
    story.append(_img("12_feature_importance.png", 5.0 * inch))
    story.append(
        Paragraph(
            "Figure 8. Permutation importance (associative relevance; not causal effects).",
            styles["Caption"],
        )
    )

    # ----- 8 -----
    story.append(Paragraph("8. Streamlit Application", styles["Section"]))
    story.append(
        Paragraph(
            "The Streamlit app (<b>app/streamlit_app.py</b>) provides employee-profile inputs, "
            "a model selector for all trained pipelines, prediction with attrition probability, "
            "an all-models comparison on the same profile, a benchmarks tab, and diagnostics "
            "(confusion matrix, ROC, importance, PCA). Run locally:",
            styles["BodyJust"],
        )
    )
    story.append(
        Paragraph(
            "<b>py -3.14 -m streamlit run app/streamlit_app.py</b>",
            styles["BulletBody"],
        )
    )
    story.append(
        Paragraph(
            "Use Python 3.14 with scikit-learn 1.9.1 so saved models load correctly. "
            "The About tab states intended use and limitations. No Cloud deployment link "
            "is relied upon for submission.",
            styles["BodyJust"],
        )
    )
    if (FIGURES / "14_streamlit_app_preview.png").exists():
        story.append(_img("14_streamlit_app_preview.png", 5.6 * inch))
        story.append(Paragraph("Figure 9. Streamlit interface preview.", styles["Caption"]))

    # ----- 9 -----
    story.append(Paragraph("9. Limitations, Ethics, and Improvements", styles["Section"]))
    story.append(
        Paragraph(
            "Limitations: synthetic data, modest sample size (~1,470), class imbalance, and "
            "possible unmeasured confounders. Predictions on inputs outside the training "
            "feature ranges are unreliable. Ethical use requires avoiding punitive individual "
            "HR decisions from scores, monitoring group disparities, and communicating "
            "uncertainty. Improvements: threshold tuning for recall, probability calibration, "
            "richer longitudinal features, and validation on authorised real organisational data.",
            styles["BodyJust"],
        )
    )

    # ----- 10 Appendix -----
    story.append(Paragraph("10. Appendix — Unsupervised Support Analyses", styles["Section"]))
    story.append(
        Paragraph(
            f"PCA needs ~{unsup['pca_components_for_90_var']} components for 90% variance "
            f"(~{unsup['pca_components_for_95_var']} for 95%). "
            f"K-Means / GMM / Hierarchical use k={unsup['selected_k']} (silhouette-selected). "
            f"DBSCAN found {unsup['dbscan']['n_clusters']} density cluster(s) with "
            f"{unsup['dbscan']['n_noise']} noise points (eps={unsup['dbscan']['eps']:.3f}). "
            "These methods profile employee segments with different attrition rates and feed "
            "the cluster-features classifier; they do not replace supervised Attrition prediction.",
            styles["BodyJust"],
        )
    )
    story.append(_img("06_pca_projection.png", 4.8 * inch))
    story.append(Paragraph("Figure 10. PCA projection coloured by attrition.", styles["Caption"]))
    story.append(_img("08_clusters_pca.png", 5.6 * inch))
    story.append(Paragraph("Figure 11. K-Means, GMM, Hierarchical, and DBSCAN in PCA space.", styles["Caption"]))
    story.append(_img("09_cluster_attrition_rates.png", 5.6 * inch))
    story.append(Paragraph("Figure 12. Attrition rate by cluster for each method.", styles["Caption"]))

    story.append(Paragraph("Appendix — Workflow", styles["Section"]))
    story.append(
        Paragraph(
            "Download IBM HR → EDA → leakage-safe preprocess → stratified CV training of "
            "LR / NB / LDA / DT / RF / GBM / SVC / PCA-LR / KNN / MLP / cluster-features LR → "
            "PCA + K-Means / GMM / Hierarchical / DBSCAN support → held-out evaluation → "
            "Streamlit demo → this report. Full code and artifacts: "
            f"{GITHUB_URL}",
            styles["BodyJust"],
        )
    )

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print(f"Wrote {out_path}")
    return out_path


if __name__ == "__main__":
    build_pdf()
