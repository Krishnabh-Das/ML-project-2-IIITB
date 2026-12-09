# AIT511 Project-II — Problem 3.8: Employee Attrition Prediction

**Repository:** https://github.com/Krishnabh-Das/ML-project-2-IIITB

Binary classification project that predicts whether an employee is likely to leave using the **IBM HR Analytics Employee Attrition** dataset, compares course models, and demonstrates a **Streamlit** application.

## Dataset

- **Source (Kaggle):** https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
- **Target:** `Attrition` (Yes/No)
- **Size:** 1,470 rows × 35 columns
- **Note:** Synthetic/fictional HR data — not a real employee sample.
- Download script pulls a public mirror into `data/raw/` for local reproducibility.

Do **not** use the “HR Analytics: Job Change of Data Scientists” dataset as the primary data; it measures job-change intention, not observed attrition.

## Project layout

```text
data/raw/                 # downloaded CSV
data/processed/           # split metadata
src/                      # download, EDA, preprocess, train, evaluate
models/                   # saved .joblib pipelines + best_model.joblib
outputs/figures/          # EDA + evaluation plots
outputs/metrics/          # CV/test metrics JSON/CSV
app/streamlit_app.py      # interactive demo
notebooks/                # EDA/training notebook
report/PROJECT.md         # full technical write-up
report/TEAM_3.8.pdf       # submission-style PDF report
requirements.txt
```

## Setup (Python 3.10 recommended)

```bash
python -m pip install -r requirements.txt
```

On this machine the training environment used:

```bash
C:\Users\krish\AppData\Local\Programs\Python\Python310\python.exe -m pip install -r requirements.txt
```

## Reproduce end-to-end

```bash
python -m src.download_data
python -m src.eda
python -m src.preprocess
python -m src.train
python -m src.unsupervised
python -m src.evaluate
python -m src.make_app_preview
python report/generate_report.py
```

Or one command:

```bash
python -m src.run_all
python -m src.make_app_preview
python report/generate_report.py
```

## Streamlit app

**Live:** https://krishnabh-das-ml-project-2-iiitb-appstreamlit-app-y9qvti.streamlit.app/

```bash
# Use the same Python as Streamlit Cloud (3.14 + scikit-learn 1.9.1)
py -3.14 -m streamlit run app/streamlit_app.py
```

If predictions show **Error** for some models, you are on the wrong Python/sklearn version. Do not use Python 3.10 for the app after the Cloud-aligned retrain.

Choose a model in the sidebar, enter an employee profile, run prediction, and compare all models on the same input. Benchmarks and diagnostics are on separate tabs.

## Models trained

Logistic Regression (L1/L2), Naive Bayes, LDA, Decision Tree, Random Forest, Gradient Boosting, SVC, plus PCA+Logistic support. Unsupervised support: PCA, K-Means, GMM.

**Final model (by test F1):** Support Vector Classifier (RBF).

## Report

- Technical log: [`report/PROJECT.md`](report/PROJECT.md)
- PDF: [`report/TEAM_3.8.pdf`](report/TEAM_3.8.pdf) — rename to `<TEAM_NAME>_3.8.pdf` before submission.

## Licence / redistribution

Follow the Kaggle dataset terms. Raw CSV is gitignored by default; always cite the dataset source link above.
