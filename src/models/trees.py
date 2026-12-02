"""Arbre, Random Forest, Gradient Boosting : estimateurs et grilles petites (bloc P2-C)."""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def get_models(seed: int = 42) -> dict:
    return {
        "tree": (
            make_pipeline(StandardScaler(), DecisionTreeClassifier(
                class_weight="balanced", random_state=seed)),
            {"decisiontreeclassifier__max_depth": [4, 6, 8, 12],
             "decisiontreeclassifier__min_samples_leaf": [10, 20, 50]}),
        "rf": (
            make_pipeline(StandardScaler(), RandomForestClassifier(
                n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed)),
            {"randomforestclassifier__max_depth": [8, 12, None],
             "randomforestclassifier__min_samples_leaf": [3, 5, 10]}),
        "gboost": (
            make_pipeline(StandardScaler(), HistGradientBoostingClassifier(
                class_weight="balanced", random_state=seed)),
            {"histgradientboostingclassifier__learning_rate": [0.05, 0.1],
             "histgradientboostingclassifier__max_depth": [3, 4, 6],
             "histgradientboostingclassifier__max_iter": [200, 400]}),
    }