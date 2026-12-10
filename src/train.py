"""Train course classification models with stratified CV; save pipelines."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def _identity_features(X):
    """Picklable passthrough for FeatureUnion."""
    return X


class KMeansClusterFeatures(BaseEstimator, TransformerMixin):
    """Fit K-Means on preprocessed X and emit one-hot cluster indicators."""

    def __init__(self, n_clusters: int = 2, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state

    def fit(self, X, y=None):
        self.kmeans_ = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10,
        )
        self.kmeans_.fit(X)
        labels = self.kmeans_.predict(X).reshape(-1, 1)
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.encoder_.fit(labels)
        return self

    def transform(self, X):
        labels = self.kmeans_.predict(X).reshape(-1, 1)
        return self.encoder_.transform(labels)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocess import (  # noqa: E402
    build_model_pipeline,
    prepare_xy,
    save_split_metadata,
    split_data,
)
from src.utils import (  # noqa: E402
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    ensure_dirs,
    save_json,
    save_model,
)

warnings.filterwarnings("ignore")

F1_SCORER = make_scorer(f1_score, pos_label=1)
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def _fit_grid(name: str, pipe: Pipeline, param_grid: dict, X, y) -> dict:
    print(f"\n=== Training {name} ===")
    if param_grid:
        search = GridSearchCV(
            pipe,
            param_grid=param_grid,
            scoring=F1_SCORER,
            cv=CV,
            n_jobs=-1,
            refit=True,
            verbose=0,
        )
        search.fit(X, y)
        best = search.best_estimator_
        best_cv = float(search.best_score_)
        best_params = search.best_params_
        print(f"Best CV F1={best_cv:.4f} params={best_params}")
    else:
        scores = cross_val_score(pipe, X, y, scoring=F1_SCORER, cv=CV, n_jobs=-1)
        best_cv = float(scores.mean())
        best_params = {}
        best = clone(pipe)
        best.fit(X, y)
        print(f"CV F1 mean={best_cv:.4f} (+/- {scores.std():.4f})")

    path = save_model(best, f"{name}.joblib")
    return {
        "model": name,
        "best_cv_f1": best_cv,
        "best_params": best_params,
        "artifact": str(path.name),
        "estimator": best,
    }


def get_model_specs(X_train: pd.DataFrame) -> list[tuple[str, Pipeline, dict]]:
    specs = []

    # Logistic Regression L2
    specs.append(
        (
            "logistic_regression_l2",
            build_model_pipeline(
                LogisticRegression(
                    penalty="l2",
                    solver="lbfgs",
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
                X_train,
                scale_numeric=True,
            ),
            {"model__C": [0.1, 1.0, 3.0]},
        )
    )

    # Logistic Regression L1
    specs.append(
        (
            "logistic_regression_l1",
            build_model_pipeline(
                LogisticRegression(
                    penalty="l1",
                    solver="saga",
                    max_iter=4000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
                X_train,
                scale_numeric=True,
            ),
            {"model__C": [0.1, 1.0, 3.0]},
        )
    )

    # Naive Bayes
    specs.append(
        (
            "naive_bayes",
            build_model_pipeline(GaussianNB(), X_train, scale_numeric=True),
            {"model__var_smoothing": [1e-9, 1e-8, 1e-7]},
        )
    )

    # LDA
    specs.append(
        (
            "lda",
            build_model_pipeline(
                LinearDiscriminantAnalysis(),
                X_train,
                scale_numeric=True,
            ),
            {"model__solver": ["svd", "lsqr"]},
        )
    )

    # Decision Tree
    specs.append(
        (
            "decision_tree",
            build_model_pipeline(
                DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
                X_train,
                scale_numeric=False,
            ),
            {
                "model__max_depth": [3, 5, 8, None],
                "model__min_samples_leaf": [1, 5, 10],
            },
        )
    )

    # Random Forest (Bagging)
    specs.append(
        (
            "random_forest",
            build_model_pipeline(
                RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
                X_train,
                scale_numeric=False,
            ),
            {
                "model__max_depth": [None, 10, 20],
                "model__min_samples_leaf": [1, 2, 4],
            },
        )
    )

    # Gradient Boosting
    specs.append(
        (
            "gradient_boosting",
            build_model_pipeline(
                GradientBoostingClassifier(random_state=RANDOM_STATE),
                X_train,
                scale_numeric=False,
            ),
            {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [2, 3],
            },
        )
    )

    # SVC
    specs.append(
        (
            "svc",
            build_model_pipeline(
                SVC(
                    kernel="rbf",
                    probability=True,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
                X_train,
                scale_numeric=True,
            ),
            {"model__C": [0.5, 1.0, 3.0], "model__gamma": ["scale", 0.01]},
        )
    )

    # PCA + Logistic Regression support experiment
    pca_pipe = Pipeline(
        steps=[
            ("preprocess", build_model_pipeline(
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
                X_train,
                scale_numeric=True,
            ).named_steps["preprocess"]),
            ("pca", PCA(random_state=RANDOM_STATE)),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    specs.append(
        (
            "pca_logistic_regression",
            pca_pipe,
            {"pca__n_components": [0.90, 0.95], "model__C": [0.5, 1.0]},
        )
    )

    # Nearest Neighbor (optional course extra)
    specs.append(
        (
            "knn",
            build_model_pipeline(
                KNeighborsClassifier(),
                X_train,
                scale_numeric=True,
            ),
            {
                "model__n_neighbors": [3, 5, 11, 21],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
        )
    )

    # Neural network MLP (optional course extra)
    specs.append(
        (
            "neural_network_mlp",
            build_model_pipeline(
                MLPClassifier(
                    max_iter=800,
                    early_stopping=True,
                    random_state=RANDOM_STATE,
                ),
                X_train,
                scale_numeric=True,
            ),
            {
                "model__hidden_layer_sizes": [(32,), (64, 32), (128, 64)],
                "model__alpha": [1e-4, 1e-3],
                "model__learning_rate_init": [0.001, 0.01],
            },
        )
    )

    # Clustering → classification: original features + K-Means cluster one-hots
    preprocess = build_model_pipeline(
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
        X_train,
        scale_numeric=True,
    ).named_steps["preprocess"]
    cluster_clf = Pipeline(
        steps=[
            ("preprocess", preprocess),
            (
                "features",
                FeatureUnion(
                    transformer_list=[
                        ("orig", FunctionTransformer(_identity_features, validate=False)),
                        ("clusters", KMeansClusterFeatures(random_state=RANDOM_STATE)),
                    ]
                ),
            ),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    specs.append(
        (
            "cluster_features_logistic",
            cluster_clf,
            {
                "features__clusters__n_clusters": [2, 3, 4],
                "model__C": [0.5, 1.0, 3.0],
            },
        )
    )

    return specs


def train_all() -> dict:
    ensure_dirs()
    X, y = prepare_xy()
    X_train, X_test, y_train, y_test = split_data(X, y)
    save_split_metadata(X_train, X_test, y_train, y_test)

    # Persist split indices for evaluate reproducibility
    split = {
        "train_index": X_train.index.tolist(),
        "test_index": X_test.index.tolist(),
    }
    save_json(split, METRICS_DIR / "split_indices.json")
    # Also save feature frame snapshot for app defaults
    X_train.to_pickle(MODELS_DIR / "X_train_sample.pkl")
    y_train.to_frame("Attrition").to_pickle(MODELS_DIR / "y_train_sample.pkl")

    results = []
    fitted = {}
    for name, pipe, grid in get_model_specs(X_train):
        info = _fit_grid(name, pipe, grid, X_train, y_train)
        fitted[name] = info.pop("estimator")
        results.append(info)

    # Choose best by CV F1 among supervised (exclude pure support naming if desired)
    ranking = sorted(results, key=lambda r: r["best_cv_f1"], reverse=True)
    best_name = ranking[0]["model"]
    save_model(fitted[best_name], "best_model.joblib")
    save_json({"best_model": best_name, "cv_ranking": ranking}, METRICS_DIR / "cv_results.json")

    # Save lightweight feature columns for Streamlit
    save_json(
        {
            "feature_columns": list(X_train.columns),
            "dtypes": {c: str(X_train[c].dtype) for c in X_train.columns},
            "categorical_uniques": {
                c: sorted(map(str, X_train[c].dropna().unique().tolist()))
                for c in X_train.select_dtypes(exclude=["number"]).columns
            },
            "numeric_defaults": {
                c: float(X_train[c].median())
                for c in X_train.select_dtypes(include=["number"]).columns
            },
        },
        MODELS_DIR / "feature_schema.json",
    )

    print(f"\nBest model by CV F1: {best_name}")
    return {"ranking": ranking, "best_model": best_name, "X_test": X_test, "y_test": y_test, "fitted": fitted}


if __name__ == "__main__":
    train_all()
