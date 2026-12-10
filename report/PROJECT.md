# Project Technical Log — AIT511 Problem 3.8 Employee Attrition

**GitHub repository:** https://github.com/Krishnabh-Das/ML-project-2-IIITB

## 1. Problem

Predict whether an employee is likely to leave (`Attrition`: Yes/No). Analyse associated factors without causal claims.

## 2. Dataset

IBM HR Analytics Employee Attrition (synthetic): 1,470 × 35, target `Attrition`.  
Source: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset

## 3. Preprocessing

- Stratified 80/20 split (`random_state=42`): train 1,176 / test 294
- Pipeline: median/most-frequent impute, scale numerics, one-hot categoricals
- Engineered: `TenureRatio`, `RoleStability`, `IncomePerYearExp`
- Primary metric: **F1 (Attrition=Yes)** under ~16% class imbalance

## 4. Models trained

### Supervised classifiers
| Model | Role |
|---|---|
| Logistic Regression L1/L2 | Required |
| Naive Bayes | Required |
| LDA | PDF list |
| Decision Tree | Required |
| Random Forest | Bagging |
| Gradient Boosting | Boosting |
| SVC | SVM |
| PCA + Logistic | PCA support experiment |
| **K-Nearest Neighbors** | Course optional extra |
| **Neural Network (MLP)** | Course optional extra |
| **Cluster Features + Logistic** | Clustering used for classification (K-Means one-hots + features) |

### Unsupervised support (not stand-alone Attrition targets)
PCA, **K-Means**, **GMM**, **Hierarchical (Agglomerative)**, **DBSCAN** — segments related to attrition rates; cluster labels also feed `cluster_features_logistic`.

## 5. Held-out test ranking (by F1)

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

**Final model:** Random Forest (highest test F1).  
MLP had the best CV F1 but did not generalise as well on the hold-out set. KNN underperformed on this tabular HR set.

## 6. Clustering notes

- Selected k=2 by K-Means silhouette for K-Means/GMM/Hierarchical.
- DBSCAN: density-based clusters + noise; attrition rates differ by cluster/noise.
- Figures: `outputs/figures/08_clusters_pca.png`, `09_cluster_attrition_rates.png`.

## 7. Streamlit

`streamlit run app/streamlit_app.py` (prefer `py -3.14 -m streamlit run app/streamlit_app.py`).  
All supervised models selectable; benchmarks + diagnostics tabs.

## 8. Reproduce

```bash
py -3.14 -m pip install -r requirements.txt
py -3.14 -m src.run_all
py -3.14 -m src.train_extra   # if only adding extras
py -3.14 -m streamlit run app/streamlit_app.py
```
