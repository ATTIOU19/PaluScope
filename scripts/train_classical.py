"""Comparaison des modèles (CV groupée + validation) et évaluation finale unique sur le test.

Sans --final-test : écrit comparison_<jeu>_<imbalance>.csv, ne touche JAMAIS au test.
Avec --final-test --final-model M : ajuste M sur le train, choisit le seuil sur val,
évalue le test UNE fois (test_result.json), sauvegarde models/classical_v1.{joblib,json}.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.evaluation.baselines import SingleFeatureRule, make_dummy
from src.evaluation.cv import SEED, fit_model, grouped_cv, positive_score, summarize_folds
from src.evaluation.dataset import feature_columns, load_table
from src.evaluation.metrics import choose_threshold, evaluate, object_level
from src.models import linear_distance, trees
from src.models.zoo import default_models

FAMILY = {"logreg": ("linear_distance", linear_distance), "knn": ("linear_distance", linear_distance),
          "svm": ("linear_distance", linear_distance), "tree": ("trees", trees),
          "rf": ("trees", trees), "gboost": ("trees", trees)}


def tuned_model(name, params_dir):
    fam, mod = FAMILY[name]
    est, _ = mod.get_models(SEED)[name]
    params = json.loads((Path(params_dir) / f"best_params_{fam}_F3.json").read_text())[name]
    step = est.steps[-1][0]
    est.set_params(**{f"{step}__{k}": v for k, v in params.items()})
    return est

ALL_MODELS = "logreg,knn,svm,tree,rf,gboost"
UNDERSAMPLE_RATIO = 3.0


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="data/processed/candidates_v1.csv.gz")
    p.add_argument("--registry", default="data/registry/images.csv")
    p.add_argument("--out", default="reports/phase_2")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--feature-set", default="F3", choices=["F1", "F2", "F3", "F4"])
    p.add_argument("--use-qual", action="store_true")
    p.add_argument("--models", default=ALL_MODELS)
    p.add_argument("--imbalance", default="class_weight", choices=["class_weight", "undersample"])
    p.add_argument("--target-recall", type=float, default=0.95)
    p.add_argument("--final-test", action="store_true")
    p.add_argument("--final-model", default=None)
    p.add_argument("--tuned", action="store_true", help="paramètres de best_params_*_F3.json")
    p.add_argument("--params-dir", default="reports/phase_2")
    return p.parse_args(argv)


def partition_images(df: pd.DataFrame, reg: pd.DataFrame, part: str) -> pd.DataFrame:
    """Registre restreint à une partition (le registre n'a pas de colonne split)."""
    split_of = df.drop_duplicates("image_id").set_index("image_id")["split"]
    sp = reg["image_id"].map(split_of)
    if "group_id" in reg.columns and "group_id" in df.columns:
        grp = df.drop_duplicates("group_id").set_index("group_id")["split"]
        sp = sp.fillna(reg["group_id"].map(grp))
    return reg[sp == part]

def obj_frame(d: pd.DataFrame) -> pd.DataFrame:
    """Pour object_level : match_box_id vide quand le candidat n'est pas positif (code « aucune boîte » exclu)."""
    x = d[["image_id", "match_box_id"]].copy()
    x.loc[d["label"].to_numpy() == 0, "match_box_id"] = np.nan
    return x


def build_estimators(cols, models, class_weight, tuned=False, params_dir="reports/phase_2"):
    est = {"dummy": make_dummy()}
    if "geo_circularity" in cols:
        est["rule:geo_circularity"] = SingleFeatureRule(cols.index("geo_circularity"))
    zoo = default_models(SEED, class_weight)
    for m in models:
        if m not in zoo:
            sys.exit(f"Modèle inconnu : {m!r} (attendu : {sorted(zoo)})")
        est[m] = tuned_model(m, params_dir) if tuned else zoo[m]
    return est


def main(argv=None) -> int:
    a = parse(argv)
    out, mdir = Path(a.out), Path(a.models_dir)
    if a.final_test:
        if not a.final_model:
            sys.exit("--final-test exige --final-model")
        if (out / "test_result.json").exists():
            sys.exit("Le test a déjà été utilisé (test_result.json existe) : refus de le relire.")

    df = load_table(a.dataset)
    reg = pd.read_csv(a.registry)
    cols = feature_columns(df, a.feature_set, a.use_qual)
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    const = [c for c in cols if tr[c].std() == 0]          # filtre de variance appris sur le TRAIN
    cols = [c for c in cols if c not in const]
    if const:
        print(f"{len(const)} variables constantes sur le train retirées")

    X = {k: d[cols].to_numpy(float) for k, d in (("tr", tr), ("va", va), ("te", te))}
    y = {k: d["label"].to_numpy(int) for k, d in (("tr", tr), ("va", va), ("te", te))}
    cw = "balanced" if a.imbalance == "class_weight" else None
    ratio = UNDERSAMPLE_RATIO if a.imbalance == "undersample" else None
    models = [m for m in a.models.split(",") if m]
    if a.final_test:
        models = [a.final_model]
    est = build_estimators(cols, models, cw, a.tuned, a.params_dir)
    if a.final_test and a.final_model not in est:
        sys.exit(f"Modèle final inconnu : {a.final_model!r}")
    imgs_va = partition_images(df, reg, "val")

    rows, fitted = [], {}
    for name, e in est.items():
        if a.final_test and name != a.final_model:
            continue
        row = {"model": name, "feature_set": a.feature_set, "imbalance": a.imbalance}
        if not a.final_test:
            cv = grouped_cv(e, X["tr"], y["tr"], tr["group_id"].to_numpy(), undersample_ratio=ratio)
            row.update(summarize_folds(cv["folds"]))
        model = fit_model(e, X["tr"], y["tr"], ratio)
        s = positive_score(model, X["va"])
        thr = choose_threshold(y["va"], s, a.target_recall)
        m = evaluate(y["va"], s, thr["thr"])
        obj = object_level(obj_frame(va), s, thr["thr"], imgs_va)
        row.update({f"val_{k}": m[k] for k in
                    ("roc_auc", "pr_auc", "precision", "recall", "specificity", "f1", "prevalence")})
        row.update({"thr_val": thr["thr"], "val_object_recall": obj["object_recall"],
                    "val_count_mae": obj["count_mae"]})
        rows.append(row)
        fitted[name] = (model, thr, m)
        print(f"{name:22s} val PR-AUC={m['pr_auc']:.3f} ROC-AUC={m['roc_auc']:.3f}")

    out.mkdir(parents=True, exist_ok=True)
    if not a.final_test:
        suffix = "_tuned" if a.tuned else ""
        pd.DataFrame(rows).to_csv(out / f"comparison_{a.feature_set}_{a.imbalance}{suffix}.csv", index=False)
        return 0

    # --- Évaluation finale : le test est lu ici, une seule fois ---
    model, thr, mval = fitted[a.final_model]
    s_te = positive_score(model, X["te"])
    mte = evaluate(y["te"], s_te, thr["thr"])
    obj = object_level(obj_frame(te), s_te, thr["thr"], partition_images(df, reg, "test"))
    (out / "test_result.json").write_text(json.dumps(
        {"model": a.final_model, "feature_set": a.feature_set, "threshold": thr["thr"],
         "test": mte, "test_object": obj}, indent=2))
    mdir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, mdir / "classical_v1.joblib")
    (mdir / "classical_v1.json").write_text(json.dumps(
        {"model_version": "classical_v1", "model": a.final_model, "split_version": "split_v1",
         "feature_set": a.feature_set, "use_qual": a.use_qual, "features": cols,
         "imbalance": a.imbalance, "tuned": a.tuned, "seed": SEED, "sklearn_version": sklearn.__version__,
         "threshold": thr["thr"], "target_recall": a.target_recall,
         "val": mval, "test": mte}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())