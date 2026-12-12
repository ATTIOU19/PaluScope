import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from src.models.trees import get_models


def donnees_jouet(n=600, graine=0):
    """Petit jeu de données où la réponse dépend surtout de la première colonne."""
    rng = np.random.default_rng(graine)
    X = rng.normal(size=(n, 6))
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.5, size=n) > 0).astype(int)
    return X, y


def test_les_trois_modeles_et_leurs_reglages():
    modeles = get_models(seed=1)
    assert list(modeles) == ["tree", "rf", "gboost"]
    assert isinstance(modeles["tree"], DecisionTreeClassifier)
    assert isinstance(modeles["rf"], RandomForestClassifier)
    assert isinstance(modeles["gboost"], HistGradientBoostingClassifier)
    assert (modeles["tree"].max_depth, modeles["tree"].min_samples_leaf) == (10, 100)
    assert (modeles["rf"].n_estimators, modeles["rf"].max_depth, modeles["rf"].min_samples_leaf) == (200, 12, 5)
    assert (modeles["gboost"].max_depth, modeles["gboost"].max_iter) == (3, 200)


def test_chaque_modele_apprend_et_donne_un_score_entre_0_et_1():
    X, y = donnees_jouet()
    for nom, modele in get_models(seed=1).items():
        modele.fit(X, y)
        proba = modele.predict_proba(X)[:, 1]
        assert proba.shape == (len(y),), nom
        assert ((proba >= 0) & (proba <= 1)).all(), nom
        assert (modele.predict(X) == y).mean() > 0.7, nom


def test_meme_graine_meme_resultat():
    X, y = donnees_jouet()
    a = get_models(seed=3)["rf"].fit(X, y).predict_proba(X)
    b = get_models(seed=3)["rf"].fit(X, y).predict_proba(X)
    assert np.allclose(a, b)