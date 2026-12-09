"""PCA visualization and K-Means / GMM employee segments (support analyses)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocess import build_preprocessor, prepare_xy, split_data  # noqa: E402
from src.utils import FIGURES_DIR, METRICS_DIR, NOTES_DIR, RANDOM_STATE, ensure_dirs, save_json  # noqa: E402

sns.set_theme(style="whitegrid")


def run_unsupervised() -> dict:
    ensure_dirs()
    X, y = prepare_xy()
    X_train, _, y_train, _ = split_data(X, y)

    prep = build_preprocessor(X_train, scale_numeric=True)
    X_scaled = prep.fit_transform(X_train)

    # PCA for visualization (2 components) + variance explained
    pca_full = PCA(random_state=RANDOM_STATE).fit(X_scaled)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)
    n90 = int(np.searchsorted(cumvar, 0.90) + 1)
    n95 = int(np.searchsorted(cumvar, 0.95) + 1)

    pca2 = PCA(n_components=2, random_state=RANDOM_STATE)
    emb = pca2.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(
        emb[:, 0],
        emb[:, 1],
        c=y_train.values,
        cmap="coolwarm",
        alpha=0.7,
        edgecolor="k",
        linewidth=0.2,
    )
    ax.set_xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}% var)")
    ax.set_ylabel(f"PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}% var)")
    ax.set_title("PCA Projection of Employees (colored by Attrition)")
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Attrition (1=Yes)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_pca_projection.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, len(cumvar) + 1), cumvar, marker="o", markersize=3)
    ax.axhline(0.90, color="gray", ls="--", label="90%")
    ax.axhline(0.95, color="black", ls="--", label="95%")
    ax.set_xlabel("Number of components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title("PCA Cumulative Explained Variance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_pca_variance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Choose k via silhouette on a small grid
    sil_scores = {}
    for k in range(2, 7):
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil_scores[k] = float(silhouette_score(X_scaled, labels))
    best_k = max(sil_scores, key=sil_scores.get)

    kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    km_labels = kmeans.fit_predict(X_scaled)

    gmm = GaussianMixture(n_components=best_k, random_state=RANDOM_STATE)
    gmm_labels = gmm.fit_predict(X_scaled)

    def attrition_by_cluster(labels, name: str) -> pd.DataFrame:
        tab = (
            pd.DataFrame({"cluster": labels, "attrition": y_train.values})
            .groupby("cluster")["attrition"]
            .agg(["mean", "count"])
            .reset_index()
        )
        tab["method"] = name
        return tab

    km_tab = attrition_by_cluster(km_labels, "kmeans")
    gmm_tab = attrition_by_cluster(gmm_labels, "gmm")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, emb_labels, title in [
        (axes[0], km_labels, f"K-Means (k={best_k})"),
        (axes[1], gmm_labels, f"GMM (k={best_k})"),
    ]:
        ax.scatter(emb[:, 0], emb[:, 1], c=emb_labels, cmap="tab10", alpha=0.75, s=25)
        ax.set_title(title)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    fig.suptitle("Unsupervised Employee Segments in PCA Space")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_clusters_pca.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, tab, title in [
        (axes[0], km_tab, "Attrition rate by K-Means cluster"),
        (axes[1], gmm_tab, "Attrition rate by GMM cluster"),
    ]:
        sns.barplot(data=tab, x="cluster", y="mean", ax=ax, color="#54A24B")
        ax.set_ylabel("Attrition rate")
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "09_cluster_attrition_rates.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "pca_components_for_90_var": n90,
        "pca_components_for_95_var": n95,
        "pca2_explained_variance_ratio": pca2.explained_variance_ratio_.tolist(),
        "kmeans_silhouette_by_k": sil_scores,
        "selected_k": best_k,
        "kmeans_attrition_by_cluster": km_tab.to_dict(orient="records"),
        "gmm_attrition_by_cluster": gmm_tab.to_dict(orient="records"),
        "relevance": (
            "PCA supports visualization and a reduced-feature logistic experiment; "
            "K-Means/GMM reveal employee segments with different attrition rates and "
            "support workforce profiling, but they do not replace supervised prediction."
        ),
    }
    save_json(summary, METRICS_DIR / "unsupervised_summary.json")

    notes = NOTES_DIR / "unsupervised_observations.md"
    notes.write_text(
        "# Unsupervised Support Analyses\n\n"
        f"- PCA needs ~{n90} components for 90% variance and ~{n95} for 95%.\n"
        f"- Selected clustering k={best_k} by silhouette score ({sil_scores}).\n"
        "- Clusters differ in attrition rate, suggesting heterogeneous employee risk profiles.\n"
        "- These methods support the supervised task (EDA / segmentation) and are not "
        "used as the final attrition classifier.\n",
        encoding="utf-8",
    )
    print(f"Unsupervised summary saved. best_k={best_k}, pca90={n90}")
    return summary


if __name__ == "__main__":
    run_unsupervised()
