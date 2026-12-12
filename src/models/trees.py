"""Arbre, forêt aléatoire et Gradient Boosting réglés (bloc P2-C, Membre 3).

Réglages choisis en validation croisée par groupes (5 plis) sur le TRAIN, avec l'ensemble F3.
PR-AUC de validation croisée obtenue (moyenne ± écart entre plis) :
  - arbre    : max_depth=10, min_samples_leaf=100        -> environ 0,814 ± 0,011
  - forêt    : 200 arbres, max_depth=12, min_samples_leaf=5 -> environ 0,869 ± 0,009
  - boosting : HistGradientBoosting, taux 0,1, profondeur 3, 200 itérations -> environ 0,876 ± 0,009
Le jeu de test n'a pas été utilisé. Les choix sont détaillés dans docs/decisions.md.
"""
from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


def get_models(seed: int = 42, class_weight: str | None = "balanced") -> dict:
    """Renvoie {"tree", "rf", "gboost"} (mêmes clés que src/models/zoo.py).

    class_weight suit le protocole commun de zoo.py ; il n'a pas d'effet mesurable sur la
    PR-AUC de la forêt (0,869 sans, 0,868 avec). Le boosting ne l'utilise pas, comme dans zoo.py.
    Pas de StandardScaler : les arbres ne sont pas sensibles à l'échelle des colonnes.
    """
    return {
        "tree": DecisionTreeClassifier(
            max_depth=10, min_samples_leaf=100, class_weight=class_weight, random_state=seed),
        "rf": RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=5, class_weight=class_weight,
            n_jobs=-1, random_state=seed),
        "gboost": HistGradientBoostingClassifier(
            learning_rate=0.1, max_depth=3, max_iter=200, random_state=seed),
    }