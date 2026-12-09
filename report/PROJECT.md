# Project Technical Log — AIT511 Problem 3.8 Employee Attrition

**GitHub repository:** https://github.com/Krishnabh-Das/ML-project-2-IIITB

## 1. Problem

Predict whether an employee is likely to leave (`Attrition`: Yes/No) using work-related, demographic, compensation, satisfaction, and tenure attributes. Analyse associated factors for workforce planning **without causal claims**.

## 2. Dataset

| Item | Value |
|---|---|
| Name | IBM HR Analytics Employee Attrition |
| Kaggle | https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset |
| Rows × cols | 1,470 × 35 |
| Target | `Attrition` (Yes/No → 1/0) |
| Disclaimer | Synthetic/fictional HR data |

**Why this dataset:** Direct match to Problem 3.8 (observed attrition label). The catalogue alternative “Job Change of Data Scientists” (~19k) predicts job-change intention, not attrition, so it was not used as primary data.

**Dropped columns (non-informative):** `EmployeeCount`, `Over18`, `StandardHours`, `EmployeeNumber`.

## 3. EDA observations

- No missing values after load.
- Class imbalance: **16.1% Yes / 83.9% No**.
- `MonthlyIncome`, `YearsAtCompany` are right-skewed.
- OverTime attrition rates (associative only): No ≈ 10.4%, Yes ≈ 30.5%.
- Leavers tend toward lower tenure / often lower income; outliers exist in both classes.
- Figures: `outputs/figures/01_*.png` … `05_*.png`.

## 4. Preprocessing (leakage-safe)

| Step | Detail |
|---|---|
| Split | Stratified **80% train / 20% test**, `random_state=42` |
| Sizes | Train **1,176** · Test **294** |
| Train attrition rate | ≈ 16.16% |
| Test attrition rate | ≈ 15.99% |
| Numeric | Median impute + `StandardScaler` (for LR / NB / LDA / SVC / PCA-LR) |
| Categorical | Most-frequent impute + one-hot encoding |
| Trees / boosting | Encoding without mandatory scaling |
| Imbalance | `class_weight='balanced'` where supported |
| Pipelines | sklearn `Pipeline` + `ColumnTransformer`; **fit on train only**; saved inside each `.joblib` |

**Engineered features (no target leakage):**

- `TenureRatio` = YearsAtCompany / TotalWorkingYears
- `RoleStability` = YearsInCurrentRole / YearsAtCompany
- `IncomePerYearExp` = MonthlyIncome / (TotalWorkingYears + 1)

**Input feature count after drops + engineering:** 33 columns before one-hot expansion.

## 5. Training protocol

- Stratified **5-fold CV** on the **training set only**
- Scoring / model selection metric: **F1 for Attrition=Yes** (imbalanced)
- Modest `GridSearchCV` for hyperparameters
- Held-out **test set scored once** after selection (not used for tuning)
- Artifacts: `models/<name>.joblib`, final copy `models/best_model.joblib`

## 6. Models used (course + PDF list)

| Course / PDF topic | Implementation |
|---|---|
| Logistic Regression | L1 and L2 logistic regression |
| Bayes Classifier | Gaussian Naive Bayes |
| Decision Trees | Decision Tree Classifier |
| Bagging | Random Forest |
| Boosting | Gradient Boosting |
| SVM | SVC (RBF, `probability=True`) |
| LDA (PDF list) | Linear Discriminant Analysis |
| PCA | PCA visualisation + PCA + Logistic Regression experiment |
| Clustering / GMM | K-Means and GMM segments vs attrition rate |

Skipped as planned: Linear Regression (wrong task), Neural Nets / KNN (optional extras only).

### Best CV F1 (train, stratified 5-fold)

| Model | Best CV F1 | Best params |
|---|---:|---|
| svc | **0.5605** | C=1.0, gamma=scale |
| lda | 0.5322 | solver=svd |
| logistic_regression_l1 | 0.4956 | C=0.1 |
| logistic_regression_l2 | 0.4935 | C=3.0 |
| pca_logistic_regression | 0.4874 | n_components=0.95, C=1.0 |
| gradient_boosting | 0.4733 | lr=0.1, max_depth=2, n_estimators=200 |
| random_forest | 0.4443 | max_depth=None, min_samples_leaf=4 |
| naive_bayes | 0.4247 | var_smoothing=1e-08 |
| decision_tree | 0.3985 | max_depth=8, min_samples_leaf=10 |

## 7. Unsupervised support

- PCA: ~24 components for 90% variance; ~29 for 95%.
- K-Means / GMM: k=2 by silhouette.
- K-Means attrition rates: cluster0 ≈ 20.0%, cluster1 ≈ 9.1%.
- GMM attrition rates: cluster0 ≈ 21.1%, cluster1 ≈ 5.2%.
- Support only — not used as the final classifier.

## 8. Held-out test benchmarks (ranked by F1)

**Primary metric:** F1 for attrition=Yes (also report PR-AUC under imbalance). Accuracy alone is misleading at ~16% positives.

| Rank | Model | Acc | Prec | Rec | F1 | ROC-AUC | PR-AUC |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **svc** | 0.820 | 0.448 | 0.553 | **0.495** | 0.816 | 0.550 |
| 2 | logistic_regression_l1 | 0.772 | 0.381 | 0.681 | 0.489 | 0.811 | 0.599 |
| 3 | lda | 0.861 | 0.600 | 0.383 | 0.468 | 0.800 | 0.492 |
| 4 | pca_logistic_regression | 0.752 | 0.356 | 0.681 | 0.467 | 0.809 | 0.591 |
| 5 | logistic_regression_l2 | 0.745 | 0.337 | 0.617 | 0.436 | 0.802 | 0.532 |
| 6 | random_forest | 0.840 | 0.500 | 0.340 | 0.405 | 0.788 | 0.435 |
| 7 | naive_bayes | 0.667 | 0.274 | 0.660 | 0.388 | 0.702 | 0.308 |
| 8 | gradient_boosting | 0.864 | 0.733 | 0.234 | 0.355 | 0.825 | 0.529 |
| 9 | decision_tree | 0.670 | 0.234 | 0.468 | 0.312 | 0.640 | 0.301 |

## 9. Final model selection

- **Winner: SVC (RBF)** with `class_weight='balanced'`, C=1.0, gamma=scale.
- Why: best **test F1** and best **CV F1**; strong ROC-AUC (~0.816).
- Note: L1 Logistic has **higher recall** (0.681) if missing leavers is more costly than false alarms; SVC was chosen for overall F1 balance.
- Artifact: `models/best_model.joblib` (preprocessing + estimator).

## 10. Streamlit application

- Path: `app/streamlit_app.py`
- Features:
  - Enter employee attributes
  - **Switch among all trained models**
  - Prediction + attrition probability
  - **All-models comparison table** on the same input
  - Benchmark ranking tab (best model highlighted)
  - Diagnostics (confusion matrix, ROC, importance, PCA)
  - Limitations / dataset / GitHub links
- Run: `streamlit run app/streamlit_app.py`

## 11. How to reproduce

```bash
python -m pip install -r requirements.txt
python -m src.run_all
python -m src.make_app_preview
python report/generate_report.py
streamlit run app/streamlit_app.py
```

## 12. Limitations / ethics

Synthetic data; modest N; class imbalance; feature importance is associative only; not for punitive HR decisions. Possible improvements: threshold tuning, calibration, authorised real organisational data.
