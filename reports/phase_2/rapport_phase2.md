# PaluScope — Phase 2 : apprentissage supervisé

**Rapport : Classical Malaria Detector (V1)** · Équipe PaluScope, AMA PIIA Cohorte 2 · 2 décembre 2026

> **Positionnement médical.** PaluScope est un prototype de recherche, de formation, d'assistance à la lecture et d'assurance qualité. Il ne délivre aucun diagnostic clinique, ne prescrit aucun traitement et n'est pas un dispositif médical validé. Toutes les performances ci-dessous sont *in-domain* (un seul jeu, un seul appareil, un seul type de frottis) : elles ne disent rien de la robustesse, objet des Phases 3 et 4.

## 1. Objet et chaîne

Problème : Y ∈ {Parasite, Non-parasite/artefact}, au niveau des candidats.

Chaîne : image brute → qualité → candidats (réglages figés) → variables explicites → classificateur → comptage.

Données : Uganda Mobile Thick (Makerere), 1 182 images, 21 611 candidats, 8 540 positifs (39,5 %).

## 2. Protocole

- Séparation `split_v1` par groupes de quasi-doublons (pHash), 70/15/15, graine 42.
- Validation croisée groupée (5 plis, par `group_id`) sur le train uniquement. Seuil choisi sur la validation. Test lu une seule fois (`test_result.json`).
- Pipelines scikit-learn : standardisation dans le pipeline, filtre de variance appris sur le train (6 variables constantes retirées).
- Déséquilibre : `class_weight` équilibré. Métrique principale : PR-AUC, toujours lue par rapport à la prévalence de sa partition.
- Jeu de référence F3 = géométrie + couleur + gradients + texture (90 variables après filtre). Les variables `qual_` sont exclues par défaut.
- Seuil : rappel cible 0,95 sur la validation, spécificité maximale.

## 3. Résultats

### 3.1 Comparaison des modèles (jeu F3)

Baselines sur la validation : classifieur trivial PR-AUC 0,418 (égale à la prévalence) ; règle à un seuil sur la circularité PR-AUC 0,449 (ROC-AUC 0,556).

| Modèle | PR-AUC (CV groupée) | PR-AUC (validation) |
|---|---|---|
| Gradient Boosting | 0,880 | 0,899 |
| Random Forest | 0,873 | 0,900 |
| SVM (RBF) | 0,871 | 0,891 |
| Régression logistique | 0,834 | 0,866 |
| KNN | 0,821 | 0,851 |
| Arbre de décision | 0,810 | 0,849 |

Réglage par grille petite (critère : PR-AUC en CV groupée, train seul). Écart-type entre plis : environ 0,01.

Les trois premiers modèles sont séparés de moins de 0,01, soit moins que l'écart-type entre plis, avec une seule graine : le classement n'est pas établi. Le choix a été fixé avant le test par une règle écrite (meilleur PR-AUC en CV sur F3, jeu le plus petit à égalité), ce qui désigne le Gradient Boosting. Plusieurs valeurs retenues sont au bord des grilles (C = 10, `max_depth` = 12, `min_samples_leaf` = 50, profondeur illimitée pour la forêt) : les grilles n'ont pas été étendues faute de temps.

### 3.2 Ablations

PR-AUC en validation croisée groupée, par jeu de variables :

| Configuration | Boosting (CV) | SVM (CV) |
|---|---|---|
| F1 (géométrie) | 0,725 ± 0,016 | 0,700 ± 0,011 |
| F2 (+ couleur) | 0,843 ± 0,012 | 0,837 ± 0,009 |
| F3 (+ gradients, texture) | 0,880 ± 0,010 | 0,871 ± 0,007 |
| F4 (+ HOG) | 0,880 ± 0,009 | 0,852 ± 0,010 |
| F3 + `qual_` | 0,879 ± 0,010 | 0,870 ± 0,010 |

- Le gain vient de la couleur (F1 → F2 : +0,12 pour le boosting), puis des gradients et de la texture (+0,04). HOG, qui représente 76 % des colonnes, n'apporte rien au boosting et dégrade le SVM.
- Les variables `qual_` n'ont aucun effet mesurable (écart de 0,001).
- Normalisation `gray_world` : CV 0,875 (boosting) et 0,866 (SVM), sans gain par rapport à `none` (0,880 et 0,871).
- Images non annotées retirées du train : sur la validation restreinte aux images annotées, +0,003 (boosting) et +0,002 (SVM), sans effet net. Elles sont conservées.

### 3.3 Modèle final : validation et test

Gradient Boosting, jeu F3, paramètres réglés.

| | Validation | Test (lu une fois) |
|---|---|---|
| Prévalence des candidats positifs | 0,418 | 0,387 |
| PR-AUC | 0,899 | 0,871 |
| ROC-AUC | 0,930 | 0,916 |
| Seuil figé | 0,215 | 0,215 |
| Rappel | 0,950 | 0,944 |
| Précision | 0,700 | 0,643 |
| Spécificité | 0,708 | 0,670 |
| F1 | 0,807 | 0,765 |
| Rappel objet (boîtes retrouvées) | 0,957 | 0,958 |
| MAE du comptage par image | 2,95 | 3,64 |

Le seuil choisi sur la validation tient sur le test (rappel 0,950 contre 0,944). La baisse de PR-AUC (0,028) est en partie liée à la prévalence plus basse du test.

Matrice de confusion du test : TP 1 186, FN 71, FP 658, TN 1 335. Au niveau objet, 1 065 boîtes sur 1 112 sont retrouvées. Le plafond du détecteur de candidats est de 0,994 (validation) : le comptage est limité surtout par les faux positifs (MAE du classifieur trivial : 10,7).

## 4. Analyse d'erreurs (validation)

Le test n'a pas servi à l'analyse d'erreurs. Matrice en validation : TP 1 263, FN 66, FP 540, TN 1 312.

**Où se perdent les parasites.** Sur 1 162 boîtes annotées, 7 sont perdues par le détecteur de candidats, 43 par le classificateur et 1 112 sont retrouvées. Le classificateur est le principal goulot (3,7 % des boîtes), le détecteur très peu (0,6 %).

**Profil des erreurs.** Médianes par issue (descriptif) :

| Issue | Aire (px²) | `col_gray_std` | `col_gray_diff` |
|---|---|---|---|
| Vrai positif | 66 | 10,5 | −37,2 |
| Faux négatif | 28 | 4,1 | −25,5 |
| Faux positif | 58 | 6,9 | −31,9 |
| Vrai négatif | 27 | 3,0 | −22,2 |

Les faux négatifs ressemblent aux vrais négatifs (petits, peu contrastés) : les parasites petits ou pâles sont manqués. Les faux positifs sont plus grands et plus variés que les vrais négatifs. La circularité (médiane 1,0 pour toutes les issues) n'est pas discriminante. Une partie des faux positifs peut venir de l'étiquetage (candidat proche d'une boîte mais hors de celle-ci, ou parasite non annoté) : cet effet n'a pas été mesuré.

**Qualité de l'image.** Les taux d'erreur varient peu selon les terciles de netteté, de contraste et de luminosité (faux négatifs : 0,034 à 0,067, soit 15 à 30 cas par tercile ; faux positifs : 0,275 à 0,305). Il n'y a pas de tendance nette pour la netteté et la luminosité, et un léger gradient pour le contraste. Les candidats d'une même image n'étant pas indépendants, ces écarts sont descriptifs. Sur les images non annotées, 28,6 % des candidats sont prédits positifs (29,2 % sur les images annotées) : cela ne prouve pas qu'elles sont sans parasite.

**Galeries.** Échantillons aléatoires de faux négatifs (gauche) et de faux positifs (droite), validation, graine 42, avec leur score.

![Faux négatifs](fn_gallery.png) ![Faux positifs](fp_gallery.png)

> **À COMPLÉTER après lecture des galeries : ce qu'on y observe (flou, débris, coloration, parasites petits).**

## 5. Explicabilité

Importance par permutation (validation, perte de PR-AUC) : `grd_sobel_std` 0,077, `col_b_std` 0,022, `geo_area` 0,017, `tex_glcm_correlation` 0,017. Les gradients dominent, ce qui concorde avec le gain F2 → F3. Les variables étant très corrélées (écart-type par canal, différence au fond par canal), l'importance se lit par famille et non variable par variable.

Les coefficients de la régression logistique sont instables pour la même raison (`col_gray_ratio` −12,6 et `col_gray_diff` +5,8 se compensent) : ils sont donnés à titre illustratif.

## 6. Limites

- Pas d'identifiant de lame ni de patient : séparation par quasi-doublons, risque de fuite résiduel pour des doublons très décalés.
- Un seul dataset, un seul appareil, un seul type de frottis : aucune conclusion de robustesse.
- Étiquettes dérivées de boîtes grossières (environ 1,12 candidat positif par boîte).
- Écarts entre modèles inférieurs à l'écart-type entre plis, une seule graine.
- Comptage en inférence préliminaire : fusion des positifs à moins de 20 px.
- La table de candidats est écrite avec 6 chiffres significatifs : les scores de l'inférence concordent à cet arrondi près.

## 7. Points ouverts pour le mentor

Critère de seuil (rappel cible 0,95 retenu), définition du comptage, valeur de `label_shrink`, traitement des images non annotées, licence du jeu de données (à confirmer auprès des auteurs).

## 8. Suite

Phase 3 : non supervisé et robustesse de domaine (le modèle apprend-il le parasite ou l'appareil ?), puis évaluation cross-domain en Phase 4.