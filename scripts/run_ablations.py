"""Ablations (familles de features, qual_, normalisation, images non annotées). Ne lit jamais le test.

Ex. : PYTHONPATH=. python scripts/run_ablations.py --models svm,gboost --tag none
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.evaluation.cv import SEED, fit_model, grouped_cv, positive_score, summarize_folds
from src.evaluation.dataset import feature_columns, load_table
from src.evaluation.metrics import evaluate
from src.models import linear_distance, trees

FAMILY = {"logreg": ("linear_distance", linear_distance), "knn": ("linear_distance", linear_distance),
          "svm": ("linear_distance", linear_distance), "tree": ("trees", trees),
          "rf": ("trees", trees), "gboost": ("trees", trees)}


def build(name, reports):
    fam, mod = FAMILY[name]
    est, _ = mod.get_models(SEED)[name]
    params = json.loads((reports / f"best_params_{fam}_F3.json").read_text())[name]
    step = est.steps[-1][0]
    est.set_params(**{f"{step}__{k}": v for k, v in params.items()})
    return est


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="data/processed/candidates_v1.csv.gz")
    p.add_argument("--reports", default="reports/phase_2")
    p.add_argument("--models", default="svm,gboost")
    p.add_argument("--configs", default="F1,F2,F3,F4,F3+qual")
    p.add_argument("--tag", default="none", help="étiquette de normalisation du jeu (none, gray_world...)")
    p.add_argument("--drop-unannotated", action="store_true", help="retire les images non annotées du TRAIN")
    a = p.parse_args(argv)

    reports = Path(a.reports)
    df = load_table(a.dataset)
    tr_all, va = df[df["split"] == "train"], df[df["split"] == "val"]
    va_ann = va[~va["image_unannotated"].astype(bool)]
    tr = tr_all[~tr_all["image_unannotated"].astype(bool)] if a.drop_unannotated else tr_all

    rows = []
    for name in a.models.split(","):
        for cfg in a.configs.split(","):
            fs, *extra = cfg.split("+")
            cols = feature_columns(df, fs, use_qual=bool(extra))
            cols = [c for c in cols if tr[c].std() > 0]
            Xtr, ytr, g = tr[cols].to_numpy(float), tr["label"].to_numpy(int), tr["group_id"].to_numpy()
            est = build(name, reports)
            cv = summarize_folds(grouped_cv(est, Xtr, ytr, g)["folds"])
            model = fit_model(est, Xtr, ytr)
            m_all = evaluate(va["label"], positive_score(model, va[cols].to_numpy(float)), 0.0)
            m_ann = evaluate(va_ann["label"], positive_score(model, va_ann[cols].to_numpy(float)), 0.0)
            rows.append({"model": name, "config": cfg, "norm": a.tag, "drop_unannotated": a.drop_unannotated,
                         "n_features": len(cols), "cv_pr_auc_mean": cv["pr_auc_mean"],
                         "cv_pr_auc_std": cv["pr_auc_std"], "val_pr_auc": m_all["pr_auc"],
                         "val_pr_auc_annot": m_ann["pr_auc"], "val_prev_annot": m_ann["prevalence"]})
            print(f"{name:7s} {cfg:8s} norm={a.tag} drop={a.drop_unannotated} "
                  f"CV={cv['pr_auc_mean']:.3f}±{cv['pr_auc_std']:.3f} val={m_all['pr_auc']:.3f} "
                  f"val_annot={m_ann['pr_auc']:.3f}", flush=True)

    suffix = f"{a.tag}{'_dropunann' if a.drop_unannotated else ''}"
    pd.DataFrame(rows).to_csv(reports / f"ablations_{suffix}.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())