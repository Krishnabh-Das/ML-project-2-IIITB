# Project Technical Log — AIT511 Problem 3.8 Employee Attrition

**GitHub:** https://github.com/Krishnabh-Das/ML-project-2-IIITB  
**PDF report:** `report/TEAM_3.8.pdf` (rename to `<TEAM_NAME>_3.8.pdf` for submission)

## 1. Problem

Binary classification: predict Attrition Yes/No from HR-style attributes. Interpretations are associative only (no causal claims).

## 2. Dataset

| Item | Value |
|---|---|
| Name | IBM HR Analytics Employee Attrition |
| Source | https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset |
| Size | 1,470 × 35 |
| Target | `Attrition` |
| Note | Synthetic / fictional HR data |

Dropped: `EmployeeCount`, `Over18`, `StandardHours`, `EmployeeNumber`.

## 3. EDA

- No missing values; ~16% attrition (imbalanced).
- OverTime linked to higher attrition rates in-sample.
- Income/tenure skewed; modest individual correlations with attrition.
- Figures: `outputs/figures/01_*.png` … `05_*.png`.

## 4. Preprocessing

- Stratified 80/20 (`random_state=42`): train 1,176 / test 294.
- Pipeline: impute, one-hot, scale (where needed); fit on train only.
- Features: `TenureRatio`, `RoleStability`, `IncomePerYearExp`.
- Primary metric: **F1 (Attrition=Yes)**; also Acc/Prec/Rec/ROC-AUC/PR-AUC.

## 5. Supervised models

LR L1/L2, Naive Bayes, LDA, Decision Tree, Random Forest, Gradient Boosting, SVC, PCA+Logistic, **KNN**, **MLP**, **Cluster-features Logistic**.

## 6. Unsupervised support

PCA; **K-Means**, **GMM**, **Hierarchical**, **DBSCAN** (attrition by cluster). Cluster one-hots also used in `cluster_features_logistic`.

## 7. Test ranking (by F1)

| Rank | Model | CV F1 | Test F1 | Recall | ROC-AUC |
|---:|---|---:|---:|---:|---:|
| 1 | **random_forest** | 0.488 | **0.538** | 0.596 | 0.779 |
| 2 | svc | 0.560 | 0.495 | 0.553 | 0.816 |
| 3 | logistic_regression_l1 | 0.496 | 0.489 | 0.681 | 0.811 |
| 4 | cluster_features_logistic | 0.509 | 0.477 | 0.660 | 0.804 |
| 5 | neural_network_mlp | 0.572 | 0.468 | 0.383 | 0.781 |
| 6 | lda | 0.532 | 0.468 | 0.383 | 0.800 |
| 7 | pca_logistic_regression | 0.487 | 0.467 | 0.681 | 0.809 |
| 8 | logistic_regression_l2 | 0.493 | 0.436 | 0.617 | 0.802 |
| 9 | naive_bayes | 0.425 | 0.388 | 0.660 | 0.702 |
| 10 | gradient_boosting | 0.473 | 0.355 | 0.234 | 0.825 |
| 11 | decision_tree | 0.405 | 0.312 | 0.468 | 0.640 |
| 12 | knn | 0.275 | 0.197 | 0.128 | 0.596 |

**Final model: Random Forest** (highest held-out test F1).  
MLP best on CV F1 but weaker on test. L1 Logistic best recall among strong models. Models may disagree on out-of-range manual inputs; that does not invalidate the test ranking.

## 8. Streamlit

```bash
py -3.14 -m streamlit run app/streamlit_app.py
```

## 9. Limitations

Synthetic data; imbalance; OOD inputs unreliable; not for punitive HR decisions.
