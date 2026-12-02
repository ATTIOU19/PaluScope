"""Réglage d'une famille de modèles. Ne lit jamais le test.

Usage : PYTHONPATH=. python scripts/tune_family.py --family linear_distance --feature-set F3
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.cv import SEED, positive_score
from src.evaluation.dataset import feature_columns, load_table
from src.evaluation.metrics import evaluate
from src.models.tuning import tune

FAMILIES = {"linear_distance": "src.models.linear_distance", "trees": "src.models.trees"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", required=True, choices=sorted(FAMILIES))
    p.add_argument("--dataset", default="data/processed/candidates_v1.csv.gz")
    p.add_argument("--out", default="reports/phase_2")
    p.add_argument("--feature-set", default="F3", choices=["F1", "F2", "F3", "F4"])
    p.add_argument("--use-qual", action="store_true")
    p.add_argument("--models", default=None, help="sous-ensemble, ex. logreg,knn")
    a = p.parse_args(argv)

    df = load_table(a.dataset)
    cols = feature_columns(df, a.feature_set, a.use_qual)
    tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
    cols = [c for c in cols if tr[c].std() > 0]               # filtre de variance sur le train
    Xtr, ytr, gtr = tr[cols].to_numpy(float), tr["label"].to_numpy(int), tr["group_id"].to_numpy()
    Xva, yva = va[cols].to_numpy(float), va["label"].to_numpy(int)

    zoo = importlib.import_module(FAMILIES[a.family]).get_models(SEED)
    wanted = a.models.split(",") if a.models else list(zoo)
    rows, best = [], {}
    for name in wanted:
        est, grid = zoo[name]
        gs = tune(est, grid, Xtr, ytr, gtr, SEED)
        m = evaluate(yva, positive_score(gs.best_estimator_, Xva), thr=0.0)
        params = {k.split("__", 1)[1]: (None if v is None else v) for k, v in gs.best_params_.items()}
        best[name] = params
        rows.append({"model": name, "feature_set": a.feature_set, "cv_pr_auc": gs.best_score_,
                     "val_pr_auc": m["pr_auc"], "val_roc_auc": m["roc_auc"],
                     "best_params": json.dumps(params)})
        print(f"{name:8s} CV PR-AUC={gs.best_score_:.3f}  val PR-AUC={m['pr_auc']:.3f}  {params}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"tuning_{a.family}_{a.feature_set}.csv", index=False)
    (out / f"best_params_{a.family}_{a.feature_set}.json").write_text(json.dumps(best, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())