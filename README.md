<p align="center">
  <img src="docs/assets/banner.svg" alt="PaluScope : microscopie intelligente du paludisme" width="100%">
</p>

<p align="center">
  <img alt="Phase" src="https://img.shields.io/badge/phase-2%20%C2%B7%20ML%20supervis%C3%A9-6f42c1">
  <img alt="Statut" src="https://img.shields.io/badge/statut-en%20d%C3%A9veloppement-orange">
  <img alt="Python" src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white">
</p>

> **Prototype de recherche et de formation.** PaluScope n'est pas un dispositif médical : il ne pose aucun diagnostic clinique et ne prescrit aucun traitement. Il assiste la lecture de frottis sanguins par un humain.

PaluScope est un prototype de recherche et d'assistance qui analyse des images de frottis sanguins : il contrôle leur
qualité, repère les parasites suspects, les compte, et mesure la robustesse du système quand on change de microscope,
de téléphone, de laboratoire ou de jeu de données.

**Chaîne de traitement :** Image → Contrôle qualité → Candidats → Classification / localisation → Comptage → Revue humaine

## Phase 2 : Classical Malaria Detector (V1)

- Période : novembre - début décembre 2026
- Livrable : **V1 · Classical Malaria Detector**, pipeline complet par variables explicites, modèle sauvegardé, résultats reproductibles
- Hors périmètre : CNN, Transfer Learning, évaluation cross-domain (Phases 3 à 5), application finale
- Rapport : [reports/phase_2/rapport_phase2.md](reports/phase_2/rapport_phase2.md)

Chaîne : image brute → qualité → candidats (réglages figés) → 90 variables explicites (jeu F3) → classificateur → comptage.

**Modèle retenu** : Gradient Boosting, jeu F3 (géométrie, couleur, gradients, texture), paramètres réglés, seuil de décision choisi sur la validation pour un rappel de 0,95. Règle de choix fixée avant le test : meilleur PR-AUC en validation croisée groupée sur le train. Les écarts avec la forêt aléatoire et le SVM (moins de 0,01 de PR-AUC) sont inférieurs à l'écart-type entre plis : le classement n'est pas établi.

| Partition | PR-AUC | Rappel | Précision | Spécificité | Rappel objet | MAE comptage |
|---|---|---|---|---|---|---|
| Validation | 0,899 | 0,950 | 0,70 | 0,71 | 0,957 | 2,95 |
| Test (lu une seule fois) | 0,871 | 0,944 | 0,64 | 0,67 | 0,958 | 3,64 |

Prévalence des candidats positifs : 0,418 (validation), 0,387 (test) ; la PR-AUC se lit par rapport à la prévalence de sa partition (classifieur trivial : 0,418 en validation). Plafond du détecteur de candidats : rappel de 0,994 sur la validation. Ce sont des performances **in-domain** (un seul jeu, un seul appareil, un seul type de frottis) : elles ne disent rien de la robustesse, qui est l'objet des Phases 3 et 4.

Principaux constats (détails dans le rapport) :

- Le gain vient de la couleur puis des gradients et de la texture ; HOG, les variables `qual_` et la normalisation `gray_world` n'apportent rien de mesurable.
- Les parasites perdus le sont surtout par le classificateur (43 boîtes sur 1 162 en validation), très peu par le détecteur de candidats (7).
- Les faux négatifs sont surtout des parasites petits ou peu contrastés ; environ un candidat prédit positif sur trois est un faux positif.

### Reproduire

```bash
python scripts/build_dataset.py                                   # table de candidats (Phase 1)
PYTHONPATH=. python scripts/train_classical.py --feature-set F3 --tuned --models gboost,rf,svm
PYTHONPATH=. python scripts/run_ablations.py --models gboost,svm --tag none
PYTHONPATH=. python scripts/error_analysis.py                     # validation uniquement
```

L'évaluation finale sur le test (`--final-test --final-model gboost`) ne peut être lancée qu'une fois : `reports/phase_2/test_result.json` bloque tout second appel.

### Utiliser le détecteur

```python
from src.pipeline.detect_parasites import detect_parasites

r = detect_parasites("data/raw/plasmodium_phonecamera/plasmodium-phone-0001.jpg")
print(r["count"], r["meta"]["threshold"])
print(r["candidates"][0])   # {"id", "bbox", "score", "label_pred"}
```

Le modèle est dans `models/classical_v1.joblib`, avec ses métadonnées dans `models/classical_v1.json` (variables, graine, version de scikit-learn, seuil, métriques). Le comptage est préliminaire : les positifs dont les centres sont à moins de 20 px sont fusionnés ; sa définition sera formalisée en Phase 4.

**Limites** : pas d'identifiant de lame (séparation par groupes de quasi-doublons), étiquettes dérivées de boîtes grossières, un seul domaine d'acquisition, une seule graine.

## Phase 1 : Jeu de données, candidats et variables

- Période : octobre - début novembre 2026
- Livrable : table de candidats étiquetés avec 425 variables, découpage sans fuite entre groupes de quasi-doublons, détecteur de candidats gelé
- Hors périmètre : CNN, Transfer Learning, application finale

### Ce que contient la Phase 1

| Brique | Rôle | Code |
|---|---|---|
| Registre et découpage | 1 182 images, groupes de quasi-doublons (pHash), `split_v1` 70/15/15 | `src/data/`, `data/registry/`, `data/splits/` |
| Détecteur gelé | Paramètres figés, rappel des boîtes annotées 0,991 (train) et 0,994 (val) | `configs/candidates_v1.json` |
| Étiquetage et patches | Candidat positif si son centre tombe dans une boîte annotée ; patches 48×48 | `src/data/labeling.py`, `patches.py` |
| Variables | geo_, col_, grd_, tex_, hog_ et qual_ (425 au total) | `src/features/`, `src/preprocessing/normalize.py` |
| Table de candidats | 21 611 candidats, 0 NaN, contrôles anti-fuite | `scripts/build_dataset.py` |

Bilan chiffré et limites : [docs/phase1_synthese.md](docs/phase1_synthese.md). Registre des données : [docs/dataset_registry.md](docs/dataset_registry.md).

```bash
python scripts/build_registry.py --threshold 8
python scripts/make_split.py
python scripts/build_dataset.py
```

## Phase 0 : vision classique et mathématiques

- Période : 26 septembre 2026 - début octobre 2026
- Livrable : **V0 · Blood Smear Quality Analyzer**
- Démo : https://paluscope.streamlit.app
- Hors périmètre : CNN, Transfer Learning, ML supervisé, application finale

### Ce que contient la V0

| Brique | Rôle | Code |
|---|---|---|
| Contrôle qualité | Netteté, luminosité, contraste, saturation, couleur, et alertes (flou, trop sombre, surexposé…) | `src/quality/` |
| Régions candidates | Taches sombres plausibles (black-hat, seuillage, morphologie, composantes connexes) avec aire, périmètre, circularité | `src/candidates/` |
| Démo | Application Streamlit qui enchaîne les deux briques | `app/streamlit_app.py` |

## Démo Streamlit

```bash
streamlit run app/streamlit_app.py
```

L'application permet de choisir un échantillon du dépôt (`data/samples/`) ou d'importer une image JPEG/PNG, puis :

1. d'afficher les métriques de qualité et les alertes ;
2. de détecter les régions candidates, de régler la détection, et de les comparer aux annotations du jeu de données ;
3. de télécharger les candidats (CSV) et l'image annotée (PNG).

La démo correspond à la V0 (Phase 0) ; le détecteur V1 s'utilise pour l'instant par le code (voir plus haut).

<!-- Quand la capture sera prête : ![Aperçu de la démo](docs/assets/demo.png) -->

## Utiliser le code

```python
from src.quality.analyzer import analyze_image
from src.candidates.extract import extract_candidates

quality = analyze_image("data/samples/plasmodium-phone-0001.jpg")
print(quality["flags"])            # blurry, low_contrast, too_dark, too_bright, overexposed, dark_borders

# extract_candidates attend un tableau RGB uint8 (H, W, 3) : cv2.imread donne du BGR, il faut convertir
candidates = extract_candidates(image_rgb)
print(candidates[0])               # {"id", "bbox": (x, y, w, h), "area", "perimeter", "circularity"}
```

Les formats d'échange entre modules sont décrits dans [docs/conventions.md](docs/conventions.md).

## Installation

```bash
git clone https://github.com/ATTIOU19/PaluScope.git
cd PaluScope
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

Le modèle sauvegardé a été entraîné avec la version de scikit-learn notée dans `models/classical_v1.json` : utiliser la même version pour le recharger sans avertissement.

### Tests

```bash
python -m pytest
```

## Données

### Dataset de départ : Microscopy Malaria Dataset, split `plasmodium-phonecamera`

- Auteurs : J. Quinn, R. Nakasi, P. K. B. Mugagga, P. Byanyima, W. Lubega, A. Andama
  (Makerere University AI Lab, Ouganda), 2016
- Page officielle : https://air.ug/microscopy/
- Téléchargement : http://air.ug/downloads/plasmodium-phonecamera.zip
- Licence : non précisée sur la page officielle ; CC0 1.0 selon le site tiers Dataset Ninja, à confirmer auprès des auteurs (voir `docs/dataset_registry.md`)
- Contenu : frottis sanguins épais (coloration de Field), ×1000, photographiés au smartphone via un adaptateur de
  microscope ; 1 182 images (750 × 750 px) avec annotations Pascal VOC. Les auteurs annoncent 7 245 plasmodiums
  annotés ; les fichiers XML contiennent 7 628 boîtes (d'environ 40 × 40 px).
- Citation : Quinn et al., Microscopy Malaria Dataset, 2016, https://air.ug/microscopy/

### Organisation

- `data/raw/` : dataset brut, **non versionné**. Dézipper ici le fichier téléchargé.
- `data/processed/` : données transformées, **non versionnées**.
- `data/samples/` : petit jeu d'images d'exemple (versionné), utilisé par les tests et la démo.

Les gros fichiers ne sont **pas** poussés sur GitHub. Voir `data/README.md` pour où les télécharger et où les placer.

## Structure

```
app/         démo Streamlit de la Phase 0 (PaluScope Studio viendra dans une phase ultérieure)
configs/     paramètres figés (détecteur de candidats, variables)
data/        raw/ (non versionné) · registry/ · splits/ · processed/ (non versionné) · samples/
docs/        décisions, conventions, registre des données, note de synthèse Phase 1
models/      classical_v1.joblib et classical_v1.json (modèle V1 et métadonnées)
notebooks/   phase_0/ : exploration, qualité, candidats · phase_1/ : exploration des variables
reports/     phase_0/, phase_1/, phase_2/ : notes, rapports, tableaux de résultats, figures
scripts/     registre, découpage, table de candidats, entraînement, réglage, ablations, analyse d'erreurs
src/         quality/ · preprocessing/ · candidates/ · data/ · features/ · models/ · evaluation/ · pipeline/
tests/       tests unitaires et test de fumée de l'application
```

## Équipe

| Membre | Responsabilité Phase 0 | Répartition Phase 1 | Répartition Phase 2 |
|---|---|---|---|
| Narcisse ATTIOU | Coordination, exploration des données, intégration V0 | **P1-A - Registre et découpage** : registre de données, métadonnées des images, groupes de quasi-doublons et `split_v1` (`docs/dataset_registry.md`, `data/registry/`, `data/splits/split_v1.csv`, `src/data/`).<br>**P1-D - Assemblage** : `build_dataset.py`, contrôles anti-fuite et qualité du jeu, notebook de synthèse et documentation (`scripts/build_dataset.py`, `src/features/builder.py`, `notebooks/phase_1/`). | **P2-A - Protocole** : métriques, validation croisée groupée, baselines, choix du seuil (`src/evaluation/`).<br>**P2-E - Intégration V1** : `detect_parasites`, sauvegarde du modèle, évaluation finale, rapport (`src/pipeline/`, `models/`, `reports/phase_2/`). |
| Juste AGBO | Quality Analyzer (`src/quality/`) | **P1-C - Normalisation et variables** : normalisation couleur, variables couleur, gradients, texture, HOG et variables de contexte `qual_` (`src/preprocessing/normalize.py`, `src/features/color.py`, `src/features/texture.py`, `src/features/hog.py`). | **P2-B - Modèles linéaires et à distance** : régression logistique, KNN, SVM (`src/models/linear_distance.py`).<br>**P2-D - Analyse d'erreurs** : faux négatifs et ablations (`scripts/run_ablations.py`, `scripts/error_analysis.py`). |
| Aichatou TRAORE | Candidate Detection (`src/preprocessing/`, `src/candidates/`) | **P1-B - Étiquetage et patches** : évaluation et gel du détecteur (`R_cand`), règle d’étiquetage, extraction des patches et variables géométriques (`configs/candidates_v1.json`, `src/features/geometry.py`, `src/data/labeling.py`, `src/data/patches.py`). | **P2-C - Modèles à arbres** : arbre, forêt aléatoire, Gradient Boosting, importance des variables (`src/models/trees.py`).<br>**P2-D - Analyse d'erreurs** : faux positifs. |

Programme : Académie des Mathématiques Appliquées (AMA), PIIA Cohorte 2, spécial Machine Learning.

## Règles de travail

Voir [CONTRIBUTING.md](CONTRIBUTING.md) et [docs/decisions.md](docs/decisions.md).