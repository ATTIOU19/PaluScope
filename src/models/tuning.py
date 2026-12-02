"""Réglage par grille petite, validation croisée groupée sur le TRAIN, critère PR-AUC."""
from __future__ import annotations

from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold


def tune(estimator, grid, X, y, groups, seed=42, n_splits=5, n_jobs=-1):
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(skf.split(X, y, groups))
    gs = GridSearchCV(estimator, grid, scoring="average_precision", cv=splits,
                      n_jobs=n_jobs, refit=True)
    return gs.fit(X, y)