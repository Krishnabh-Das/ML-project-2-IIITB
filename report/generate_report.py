"""Generate TEAM_3.8.pdf project report with course-required sections."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch, cm
from reportlab.platypus import (
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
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


def _styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="CoverTitle", parent=styles["Title"], fontSize=22, spaceAfter=12, alignment=TA_CENTER,
        textColor=colors.HexColor("#0B3D91"),
    ))
    styles.add(ParagraphStyle(
        name="CoverSub", parent=styles["Normal"], fontSize=12, alignment=TA_CENTER, spaceAfter=6,
    ))
    styles.add(ParagraphStyle(
        name="Section", parent=styles["Heading1"], fontSize=14, spaceBefore=14, spaceAfter=8,
        textColor=colors.HexColor("#0B3D91"),
    ))
    styles.add(ParagraphStyle(
        name="BodyJust", parent=styles["Normal"], fontSize=10, leading=14, alignment=TA_JUSTIFY,
        spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        name="Small", parent=styles["Normal"], fontSize=8, leading=10, textColor=colors.grey,
    ))
    styles.add(ParagraphStyle(
        name="Caption", parent=styles["Normal"], fontSize=8, alignment=TA_CENTER,
        textColor=colors.HexColor("#444444"), spaceAfter=10,
    ))
    return styles


def _img(name: str, width=6.2 * inch):
    path = FIGURES / name
    if not path.exists():
        return Paragraph(f"[Missing figure: {name}]", _styles()["Small"])
    # preserve aspect
    im = Image(str(path))
    aspect = im.imageHeight / float(im.imageWidth)
    im.drawWidth = width
    im.drawHeight = width * aspect
    if im.drawHeight > 3.6 * inch:
        scale = (3.6 * inch) / im.drawHeight
        im.drawWidth *= scale
        im.drawHeight *= scale
    return im


def _table(data, col_widths=None):
    t = Table(data, colWidths=col_widths, hAlign="CENTER")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0B3D91")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CCCCCC")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F6FB")]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def build_pdf(out_name: str | None = None) -> Path:
    styles = _styles()
    comparison = pd.read_csv(METRICS / "comparison.csv")
    cv = json.loads((METRICS / "cv_results.json").read_text(encoding="utf-8"))
    final = json.loads((METRICS / "final_model.json").read_text(encoding="utf-8"))
    unsup = json.loads((METRICS / "unsupervised_summary.json").read_text(encoding="utf-8"))
    split = json.loads((ROOT / "data" / "processed" / "split_meta.json").read_text(encoding="utf-8"))
    dataset_meta = json.loads((METRICS / "dataset_meta.json").read_text(encoding="utf-8"))

    out_path = REPORT / (out_name or f"{TEAM_NAME}_3.8.pdf")
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=1.7 * cm,
        rightMargin=1.7 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title="AIT511 Project 3.8 Employee Attrition Prediction",
    )

    story = []

    # Cover
    story.append(Spacer(1, 1.2 * inch))
    story.append(Paragraph("AIT511 — Machine Learning Course Project–II", styles["CoverSub"]))
    story.append(Paragraph("Employee Attrition Prediction", styles["CoverTitle"]))
    story.append(Paragraph("Problem Statement 3.8 · Binary Classification", styles["CoverSub"]))
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph(f"Submission file: <b>{out_path.name}</b>", styles["CoverSub"]))
    story.append(Paragraph("Team submission · Total marks mapping: 15", styles["CoverSub"]))
    story.append(Spacer(1, 0.4 * inch))
    story.append(Paragraph(
        "Dataset: IBM HR Analytics Employee Attrition (synthetic/fictional HR data)<br/>"
        "Primary / best model: Support Vector Classifier (RBF)<br/>"
        f"GitHub: {GITHUB_URL}<br/>"
        "Deliverables: code, notebooks, Streamlit app, saved pipelines, requirements, README",
        styles["CoverSub"],
    ))
    story.append(PageBreak())

    # 1
    story.append(Paragraph("1. Problem Statement and Motivation", styles["Section"]))
    story.append(Paragraph(
        "Organisations seek to understand and anticipate employee turnover. Attrition increases "
        "hiring and onboarding cost, disrupts teams, and can signal issues in workload, compensation, "
        "or role fit. This project formulates a supervised binary classification task: predict whether "
        "an employee is likely to leave (Attrition = Yes/No) using work-related, demographic, "
        "compensation, satisfaction, and tenure attributes.",
        styles["BodyJust"],
    ))
    story.append(Paragraph(
        "Beyond predictive score, the project emphasises factor analysis for workforce planning. "
        "All interpretations are associative. We do <b>not</b> claim that changing a feature would "
        "causally prevent attrition; the application is educational and decision-support oriented only.",
        styles["BodyJust"],
    ))

    # 2
    story.append(Paragraph("2. Dataset Source, Description, and Justification", styles["Section"]))
    story.append(Paragraph(
        f"<b>Source:</b> Kaggle — IBM HR Analytics Attrition Dataset "
        f"({dataset_meta.get('kaggle_source')}). "
        f"Downloaded mirror used for reproducibility: {dataset_meta.get('download_url_used')}. "
        f"<b>Code repository:</b> {GITHUB_URL}",
        styles["BodyJust"],
    ))
    story.append(Paragraph(
        f"The file contains <b>{dataset_meta.get('n_rows')}</b> employee records and "
        f"<b>{dataset_meta.get('n_cols')}</b> columns. Target variable: <b>Attrition</b> "
        "(Yes/No). After dropping non-informative identifiers/constants "
        f"({', '.join(split['dropped_columns'])}), the modelling matrix uses "
        f"{split['n_features_raw']} input features. "
        "This dataset is appropriate because it directly matches Problem 3.8 (observed attrition label "
        "with HR-style predictors). The catalogue alternative “Job Change of Data Scientists” predicts "
        "job-change intention, not observed attrition, and was therefore not used as the primary dataset.",
        styles["BodyJust"],
    ))
    story.append(Paragraph(
        "<b>Disclaimer:</b> The IBM HR dataset is synthetic/fictional and must not be described as a "
        "representative sample of actual employee records.",
        styles["BodyJust"],
    ))

    # 3
    story.append(Paragraph("3. Exploratory Data Analysis", styles["Section"]))
    story.append(Paragraph(
        "EDA showed a clear class imbalance (~16.1% attrition). MonthlyIncome and YearsAtCompany are "
        "right-skewed. OverTime is strongly associated with higher attrition rate in the sample "
        "(~30.5% with OverTime vs ~10.4% without). Tenure and income features are intercorrelated. "
        "Employees who left tend toward lower tenure and often lower income, with outliers in both classes. "
        "No missing values were present after load.",
        styles["BodyJust"],
    ))
    story.append(_img("01_target_distribution.png", 4.8 * inch))
    story.append(Paragraph("Figure 1. Attrition class distribution (imbalanced).", styles["Caption"]))
    story.append(_img("03_attrition_by_category.png", 6.2 * inch))
    story.append(Paragraph("Figure 2. Attrition rate by selected categorical attributes.", styles["Caption"]))
    story.append(_img("04_correlation_heatmap.png", 5.4 * inch))
    story.append(Paragraph("Figure 3. Correlation heatmap for selected numeric features.", styles["Caption"]))

    # 4
    story.append(Paragraph("4. Preprocessing and Feature Engineering", styles["Section"]))
    story.append(Paragraph(
        "A leakage-safe sklearn <b>Pipeline + ColumnTransformer</b> was used for every model. "
        f"Stratified train/test split ({int((1-split['test_size'])*100)}/"
        f"{int(split['test_size']*100)}, random_state={split['random_state']}) produced "
        f"<b>{split['n_train']} train</b> and <b>{split['n_test']} test</b> rows "
        f"(train attrition rate ≈ {split['train_attrition_rate']:.1%}, "
        f"test ≈ {split['test_attrition_rate']:.1%}). "
        "Numeric features: median imputation + StandardScaler (LR / NB / LDA / SVC / PCA-LR). "
        "Categorical features: most-frequent imputation + one-hot encoding. Tree/boosting models "
        "use encoding without mandatory scaling. Class imbalance was handled with "
        "class_weight='balanced' where supported; model selection used minority-class F1.",
        styles["BodyJust"],
    ))
    story.append(Paragraph(
        "Engineered features (justified, no target leakage): TenureRatio = YearsAtCompany / "
        "TotalWorkingYears; RoleStability = YearsInCurrentRole / YearsAtCompany; "
        "IncomePerYearExp = MonthlyIncome / (TotalWorkingYears + 1). All transformers were fitted "
        "on training data only and persisted inside each model artifact. Hyperparameters were tuned "
        "with stratified 5-fold CV on the training set; the test set was evaluated once and never used for tuning.",
        styles["BodyJust"],
    ))

    # 5
    story.append(Paragraph("5. Models Experimented, Configurations, and Best CV Scores", styles["Section"]))
    story.append(Paragraph(
        "Models required by the course classification list were trained with stratified 5-fold CV "
        "optimising F1 for Attrition=Yes. Hyperparameter grids were modest. The held-out test set was "
        "not used for tuning.",
        styles["BodyJust"],
    ))
    cv_rows = [["Model", "Best CV F1", "Selected hyperparameters"]]
    for r in cv["cv_ranking"]:
        cv_rows.append([
            r["model"],
            f"{r['best_cv_f1']:.4f}",
            str(r["best_params"]),
        ])
    story.append(_table(cv_rows, col_widths=[2.1 * inch, 1.0 * inch, 3.6 * inch]))
    story.append(Spacer(1, 0.15 * inch))
    story.append(Paragraph(
        "Support experiments: PCA + Logistic Regression (95% variance components), PCA visualisation, "
        f"K-Means/GMM with k={unsup['selected_k']} (silhouette-selected). "
        f"PCA needed ~{unsup['pca_components_for_90_var']} components for 90% variance. "
        "Clusters show different attrition rates and support segmentation, but do not replace supervised prediction.",
        styles["BodyJust"],
    ))
    story.append(_img("06_pca_projection.png", 5.0 * inch))
    story.append(Paragraph("Figure 4. PCA projection colored by attrition.", styles["Caption"]))
    story.append(_img("09_cluster_attrition_rates.png", 5.6 * inch))
    story.append(Paragraph("Figure 5. Attrition rates by unsupervised clusters.", styles["Caption"]))

    # 6
    story.append(Paragraph("6. Model Comparison, Evaluation, and Discussion", styles["Section"]))
    story.append(Paragraph(
        "<b>Primary metric:</b> F1-score for the attrition class, because accuracy is inflated by the "
        "majority “No” class. Precision, recall, ROC-AUC, and PR-AUC are also reported. PR-AUC is "
        "especially informative under imbalance.",
        styles["BodyJust"],
    ))
    test_rows = [["Rank", "Model", "CV F1", "Acc", "Prec", "Rec", "F1", "ROC-AUC", "PR-AUC"]]
    for i, r in comparison.iterrows():
        test_rows.append([
            str(i + 1),
            r["model"],
            f"{r['best_cv_f1']:.3f}",
            f"{r['test_accuracy']:.3f}",
            f"{r['test_precision']:.3f}",
            f"{r['test_recall']:.3f}",
            f"{r['test_f1']:.3f}",
            f"{r['test_roc_auc']:.3f}",
            f"{r['test_pr_auc']:.3f}",
        ])
    story.append(_table(test_rows, col_widths=[0.45*inch, 1.55*inch, 0.55*inch, 0.5*inch, 0.5*inch, 0.5*inch, 0.5*inch, 0.65*inch, 0.65*inch]))
    story.append(Spacer(1, 0.12 * inch))
    story.append(_img("10_model_comparison_f1.png", 5.8 * inch))
    story.append(Paragraph("Figure 6. Test F1 ranking across models.", styles["Caption"]))
    story.append(_img("11_metrics_heatmap.png", 6.0 * inch))
    story.append(Paragraph("Figure 7. Test metrics heatmap.", styles["Caption"]))
    story.append(_img("13_roc_top_models.png", 5.0 * inch))
    story.append(Paragraph("Figure 8. ROC curves for top models.", styles["Caption"]))
    story.append(Paragraph(
        "SVC achieved the best CV F1 and best test F1, with competitive ROC-AUC. Logistic Regression L1 "
        "offered higher recall (useful if missing leavers is costly) at lower precision. Gradient Boosting "
        "reached high accuracy/ROC but poor recall for attrition, illustrating why accuracy alone is "
        "insufficient. Decision Tree underfit relative to ensembles. LDA was competitive and interpretable "
        "as a linear baseline from the course list.",
        styles["BodyJust"],
    ))

    # 7
    story.append(Paragraph("7. Final Model Selection and Reasoning", styles["Section"]))
    story.append(Paragraph(
        f"Final selected model: <b>{final['final_model']}</b> "
        f"({final['selection_rule']}). "
        "SVC with RBF kernel (C=1.0, gamma=scale, class_weight=balanced) best balanced minority-class "
        "detection under the project’s primary metric while retaining strong ranking quality (ROC-AUC≈0.82). "
        "The full preprocessing pipeline is serialised with the estimator in models/best_model.joblib.",
        styles["BodyJust"],
    ))
    story.append(_img(f"cm_{final['final_model']}.png", 3.8 * inch))
    story.append(Paragraph("Figure 9. Confusion matrix of the final model on the test set.", styles["Caption"]))
    story.append(_img("12_feature_importance.png", 5.2 * inch))
    story.append(Paragraph(
        "Figure 10. Permutation importance (associative feature relevance; not causal effects).",
        styles["Caption"],
    ))

    # 8
    story.append(Paragraph("8. Streamlit Application", styles["Section"]))
    story.append(Paragraph(
        "A Streamlit application (app/streamlit_app.py) provides: (i) an input form for employee "
        "features, (ii) a <b>model selector</b> to switch among all trained pipelines "
        "(LR L1/L2, NB, LDA, DT, RF, GBM, SVC, PCA-LR), (iii) Yes/No prediction with attrition "
        "probability for the selected model, (iv) an <b>all-models comparison table</b> on the same "
        "input, (v) a benchmarks tab highlighting the best test-F1 model (SVC), diagnostic plots, "
        "and (vi) About text with intended use, limitations, dataset link, and GitHub URL. "
        "Run locally with: <b>streamlit run app/streamlit_app.py</b>.",
        styles["BodyJust"],
    ))
    story.append(_img("14_streamlit_app_preview.png", 6.0 * inch))
    story.append(Paragraph("Figure 11. Streamlit application interface preview.", styles["Caption"]))

    # 9
    story.append(Paragraph("9. Limitations, Ethical Considerations, and Improvements", styles["Section"]))
    story.append(Paragraph(
        "Limitations include synthetic data, modest sample size (~1,470), class imbalance, and possible "
        "unmeasured confounders (manager quality, external labour market). Ethical use requires avoiding "
        "punitive individual decisions from model scores, monitoring bias across groups, and communicating "
        "uncertainty. Possible improvements: cost-sensitive thresholds, richer longitudinal HR features, "
        "calibrated probabilities, and external validation on real (authorised) organisational data.",
        styles["BodyJust"],
    ))

    story.append(Paragraph("Appendix — Project Workflow", styles["Section"]))
    story.append(Paragraph(
        "Download IBM HR → EDA → leakage-safe preprocess → stratified CV training of LR(L1/L2), NB, LDA, "
        "DT, RF, GBM, SVC (+ PCA-LR) → PCA/K-Means/GMM support → held-out evaluation → Streamlit demo → "
        "report artifacts.",
        styles["BodyJust"],
    ))
    story.append(Paragraph(
        f"Code and artifacts are hosted at <b>{GITHUB_URL}</b>. The repository includes source "
        "scripts under src/, Streamlit under app/, metrics/figures under outputs/, saved pipelines "
        "under models/, requirements.txt, and README with reproduction steps.",
        styles["BodyJust"],
    ))

    def _footer(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(1.7 * cm, 1.0 * cm, "AIT511 Project-II | Problem 3.8 Employee Attrition")
        canvas.drawRightString(A4[0] - 1.7 * cm, 1.0 * cm, f"Page {doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print(f"Wrote {out_path}")
    return out_path


if __name__ == "__main__":
    build_pdf()
