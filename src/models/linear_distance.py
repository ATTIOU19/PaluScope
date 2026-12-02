"""Régression logistique, KNN, SVM : estimateurs et grilles petites (bloc P2-B)."""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def get_models(seed: int = 42) -> dict:
    """{nom: (pipeline, grille)}. Standardisation dans le pipeline (pas de fuite)."""
    return {
        "logreg": (
            make_pipeline(StandardScaler(), LogisticRegression(
                solver="liblinear", class_weight="balanced", max_iter=2000, random_state=seed)),
            {"logisticregression__C": [0.01, 0.1, 1, 10],
             "logisticregression__penalty": ["l1", "l2"]}),
        "knn": (
            make_pipeline(StandardScaler(), KNeighborsClassifier()),
            {"kneighborsclassifier__n_neighbors": [5, 15, 31],
             "kneighborsclassifier__weights": ["uniform", "distance"]}),
        "svm": (
            make_pipeline(StandardScaler(), SVC(class_weight="balanced")),
            {"svc__kernel": ["linear", "rbf"], "svc__C": [0.5, 1, 4]}),
    }