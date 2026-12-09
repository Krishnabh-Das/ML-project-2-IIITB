# EDA Observations

- Dataset shape after dropping ID/constant columns: 1470 rows, 34 columns (including target).
- Missing values total: 0 (IBM HR is typically complete).
- Class imbalance: attrition rate = 16.1% Yes vs 83.9% No. Primary metrics should emphasise F1/recall/PR-AUC for the minority class.
- Numeric features such as MonthlyIncome and YearsAtCompany are right-skewed; tree models handle this well while linear/SVM models benefit from scaling.
- OverTime shows a strong association with attrition (rates: {'No': 0.104, 'Yes': 0.305}). Association is correlational, not causal.
- Tenure and income-related features are correlated with each other; attrition correlations are modest individually, suggesting a multi-factor pattern.
- Employees who left tend to have lower tenure and often lower monthly income in the sample; outliers exist in income for both classes.
