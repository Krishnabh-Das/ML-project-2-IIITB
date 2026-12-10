"""Train only the added optional models and merge into existing CV/artifacts."""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocess import prepare_xy, split_data  # noqa: E402
from src.train import _fit_grid, get_model_specs  # noqa: E402
from src.utils import METRICS_DIR, MODELS_DIR, ensure_dirs, load_json, save_json, save_model  # noqa: E402

warnings.filterwarnings("ignore")

EXTRA_MODELS = {"knn", "neural_network_mlp", "cluster_features_logistic"}


def train_extra() -> dict:
    ensure_dirs()
    X, y = prepare_xy()
    X_train, X_test, y_train, y_test = split_data(X, y)

    existing = {}
    if (METRICS_DIR / "cv_results.json").exists():
        existing = load_json(METRICS_DIR / "cv_results.json")
    old_ranking = {
        r["model"]: r
        for r in existing.get("cv_ranking", [])
        if r["model"] not in EXTRA_MODELS
    }

    results = list(old_ranking.values())
    fitted = {}
    for name, pipe, grid in get_model_specs(X_train):
        if name not in EXTRA_MODELS:
            continue
        info = _fit_grid(name, pipe, grid, X_train, y_train)
        fitted[name] = info.pop("estimator")
        results.append(info)

    ranking = sorted(results, key=lambda r: r["best_cv_f1"], reverse=True)
    best_name = ranking[0]["model"]
    # Keep previous best_model unless a new one wins CV F1
    if best_name in fitted:
        save_model(fitted[best_name], "best_model.joblib")
    elif (MODELS_DIR / f"{best_name}.joblib").exists():
        # reload and copy
        import joblib

        save_model(joblib.load(MODELS_DIR / f"{best_name}.joblib"), "best_model.joblib")

    save_json({"best_model": best_name, "cv_ranking": ranking}, METRICS_DIR / "cv_results.json")
    print(f"\nUpdated ranking. Best CV F1 model: {best_name}")
    return {"ranking": ranking, "best_model": best_name}


if __name__ == "__main__":
    train_extra()
