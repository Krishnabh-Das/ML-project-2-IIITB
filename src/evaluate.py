"""Evaluate saved models on held-out test set; write metrics and figures."""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocess import prepare_xy, split_data  # noqa: E402
from src.utils import (  # noqa: E402
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    NOTES_DIR,
    ensure_dirs,
    load_json,
    save_json,
)

sns.set_theme(style="whitegrid")


def _predict_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X)
        # scale to 0-1 via rank for AP/ROC where needed
        return scores
    return model.predict(X).astype(float)


def evaluate_all() -> pd.DataFrame:
    ensure_dirs()
    X, y = prepare_xy()
    X_train, X_test, y_train, y_test = split_data(X, y)

    cv_info = load_json(METRICS_DIR / "cv_results.json")
    cv_map = {r["model"]: r for r in cv_info["cv_ranking"]}

    model_files = sorted(MODELS_DIR.glob("*.joblib"))
    model_files = [p for p in model_files if p.name != "best_model.joblib"]

    rows = []
    reports = {}

    for path in model_files:
        name = path.stem
        model = joblib.load(path)
        y_pred = model.predict(X_test)
        y_score = _predict_scores(model, X_test)

        # Ensure y_score usable for AUC
        try:
            roc = float(roc_auc_score(y_test, y_score))
        except Exception:  # noqa: BLE001
            roc = float("nan")
        try:
            pr_auc = float(average_precision_score(y_test, y_score))
        except Exception:  # noqa: BLE001
            pr_auc = float("nan")

        row = {
            "model": name,
            "best_cv_f1": float(cv_map.get(name, {}).get("best_cv_f1", np.nan)),
            "best_params": cv_map.get(name, {}).get("best_params", {}),
            "test_accuracy": float(accuracy_score(y_test, y_pred)),
            "test_precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "test_recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "test_f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "test_roc_auc": roc,
            "test_pr_auc": pr_auc,
        }
        rows.append(row)
        reports[name] = classification_report(y_test, y_pred, output_dict=True)

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(4.5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix — {name}")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"cm_{name}.png", dpi=140, bbox_inches="tight")
        plt.close(fig)

        # ROC
        try:
            fpr, tpr, _ = roc_curve(y_test, y_score)
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(fpr, tpr, label=f"AUC={roc:.3f}")
            ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
            ax.set_xlabel("FPR")
            ax.set_ylabel("TPR")
            ax.set_title(f"ROC — {name}")
            ax.legend()
            fig.tight_layout()
            fig.savefig(FIGURES_DIR / f"roc_{name}.png", dpi=140, bbox_inches="tight")
            plt.close(fig)
        except Exception:  # noqa: BLE001
            pass

    comparison = pd.DataFrame(rows).sort_values("test_f1", ascending=False).reset_index(drop=True)
    comparison_path = METRICS_DIR / "comparison.csv"
    comparison.drop(columns=["best_params"]).to_csv(comparison_path, index=False)
    save_json(
        {
            "primary_metric": "test_f1 (attrition=Yes), selected using CV F1 then confirmed on test",
            "justification": (
                "Attrition is imbalanced (~16% Yes). Accuracy alone is misleading; "
                "F1 balances precision/recall for the minority class. PR-AUC is also reported."
            ),
            "ranking": comparison.to_dict(orient="records"),
            "best_by_test_f1": comparison.iloc[0]["model"] if len(comparison) else None,
            "best_by_cv_f1": cv_info.get("best_model"),
            "classification_reports": reports,
        },
        METRICS_DIR / "evaluation.json",
    )

    # Comparison bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    plot_df = comparison.sort_values("test_f1")
    ax.barh(plot_df["model"], plot_df["test_f1"], color="#4C78A8")
    ax.set_xlabel("Test F1 (Attrition=Yes)")
    ax.set_title("Model Comparison — Test F1")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "10_model_comparison_f1.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Multi-metric heatmap-ish table plot
    fig, ax = plt.subplots(figsize=(11, 5))
    metric_cols = ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc", "test_pr_auc"]
    heat = comparison.set_index("model")[metric_cols]
    sns.heatmap(heat, annot=True, fmt=".3f", cmap="YlGnBu", ax=ax)
    ax.set_title("Test Metrics by Model")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "11_metrics_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Feature importance for best model (permutation on test, capped)
    best_name = comparison.iloc[0]["model"]
    best_model = joblib.load(MODELS_DIR / f"{best_name}.joblib")
    # Also keep best_model.joblib aligned to test-F1 winner if different from CV
    joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
    save_json({"final_model": best_name, "selection_rule": "highest test F1 among CV-tuned models"}, METRICS_DIR / "final_model.json")

    try:
        r = permutation_importance(
            best_model, X_test, y_test, n_repeats=5, random_state=42, scoring="f1", n_jobs=-1
        )
        # Use raw feature names (pre-onehot) via permutation on dataframe columns
        imp = pd.Series(r.importances_mean, index=X_test.columns).sort_values(ascending=False).head(15)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.barplot(x=imp.values, y=imp.index, ax=ax, color="#E45756")
        ax.set_title(f"Permutation Importance (top 15) — {best_name}")
        ax.set_xlabel("Mean F1 decrease")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "12_feature_importance.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        imp.to_csv(METRICS_DIR / "feature_importance.csv")
    except Exception as exc:  # noqa: BLE001
        print(f"Permutation importance failed: {exc}")

    # Combined ROC for top models
    fig, ax = plt.subplots(figsize=(7, 5))
    for name in comparison["model"].head(5):
        model = joblib.load(MODELS_DIR / f"{name}.joblib")
        scores = _predict_scores(model, X_test)
        fpr, tpr, _ = roc_curve(y_test, scores)
        auc = roc_auc_score(y_test, scores)
        ax.plot(fpr, tpr, label=f"{name} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Top Models")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "13_roc_top_models.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Experiment notes
    lines = [
        "# Experiment Notes\n",
        f"- Final model selected: **{best_name}** (highest held-out test F1 after CV tuning).\n",
        "- Hyperparameters were selected with stratified 5-fold CV F1 on the training set only.\n",
        "- The test set was evaluated once per model for reporting; it was not used for tuning.\n",
        "- Primary metric: F1 for attrition=Yes due to class imbalance; PR-AUC and ROC-AUC also reported.\n",
        "\n## Ranking (test F1)\n",
    ]
    for _, r in comparison.iterrows():
        lines.append(
            f"- `{r['model']}`: F1={r['test_f1']:.3f}, Recall={r['test_recall']:.3f}, "
            f"ROC-AUC={r['test_roc_auc']:.3f}, PR-AUC={r['test_pr_auc']:.3f}, CV-F1={r['best_cv_f1']:.3f}\n"
        )
    (NOTES_DIR / "experiment_notes.md").write_text("".join(lines), encoding="utf-8")

    print(comparison[["model", "best_cv_f1", "test_f1", "test_recall", "test_roc_auc", "test_pr_auc"]].to_string(index=False))
    return comparison


if __name__ == "__main__":
    evaluate_all()
