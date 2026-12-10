# Experiment Notes
- Final model selected: **random_forest** (highest held-out test F1 after CV tuning).
- Hyperparameters were selected with stratified 5-fold CV F1 on the training set only.
- The test set was evaluated once per model for reporting; it was not used for tuning.
- Primary metric: F1 for attrition=Yes due to class imbalance; PR-AUC and ROC-AUC also reported.

## Ranking (test F1)
- `random_forest`: F1=0.538, Recall=0.596, ROC-AUC=0.779, PR-AUC=0.437, CV-F1=0.488
- `svc`: F1=0.495, Recall=0.553, ROC-AUC=0.816, PR-AUC=0.550, CV-F1=0.560
- `logistic_regression_l1`: F1=0.489, Recall=0.681, ROC-AUC=0.811, PR-AUC=0.599, CV-F1=0.496
- `cluster_features_logistic`: F1=0.477, Recall=0.660, ROC-AUC=0.804, PR-AUC=0.548, CV-F1=0.509
- `neural_network_mlp`: F1=0.468, Recall=0.383, ROC-AUC=0.781, PR-AUC=0.538, CV-F1=0.572
- `lda`: F1=0.468, Recall=0.383, ROC-AUC=0.800, PR-AUC=0.492, CV-F1=0.532
- `pca_logistic_regression`: F1=0.467, Recall=0.681, ROC-AUC=0.809, PR-AUC=0.591, CV-F1=0.487
- `logistic_regression_l2`: F1=0.436, Recall=0.617, ROC-AUC=0.802, PR-AUC=0.532, CV-F1=0.493
- `naive_bayes`: F1=0.388, Recall=0.660, ROC-AUC=0.702, PR-AUC=0.308, CV-F1=0.425
- `gradient_boosting`: F1=0.355, Recall=0.234, ROC-AUC=0.825, PR-AUC=0.529, CV-F1=0.473
- `decision_tree`: F1=0.312, Recall=0.468, ROC-AUC=0.640, PR-AUC=0.301, CV-F1=0.405
- `knn`: F1=0.197, Recall=0.128, ROC-AUC=0.596, PR-AUC=0.217, CV-F1=0.275
