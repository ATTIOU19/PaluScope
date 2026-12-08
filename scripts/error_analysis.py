"""Analyse d'erreurs et explicabilité sur la VALIDATION (le test n'est jamais lu).

PYTHONPATH=. python scripts/error_analysis.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

from scripts.train_classical import partition_images, tuned_model
from src.data.candidate_eval import load_rgb
from src.data.patches import extract_patch
from src.evaluation.cv import SEED, fit_model, positive_score
from src.evaluation.dataset import load_table

TERCILES = ["bas", "moyen", "haut"]


def rates(g: pd.DataFrame) -> dict:
    tp, fn, fp, tn = (int((g["kind"] == k).sum()) for k in ("TP", "FN", "FP", "TN"))
    return {"n": len(g), "fn_rate": fn / (tp + fn) if tp + fn else np.nan,
            "fp_rate": fp / (fp + tn) if fp + tn else np.nan}


def gallery(d: pd.DataFrame, paths: dict, path: Path, title: str, n: int):
    d = d.sample(min(n, len(d)), random_state=SEED).sort_values("score")   # échantillon aléatoire : pas de tri sur le pire cas
    cols = 8
    rows = int(np.ceil(len(d) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.7, rows * 1.9))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (_, r) in zip(axes, d.iterrows()):
        ax.imshow(extract_patch(load_rgb(paths[r["image_id"]]), (r["x"], r["y"], r["w"], r["h"]), 48))
        ax.set_title(f"{r['score']:.2f}", fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="data/processed/candidates_v1.csv.gz")
    p.add_argument("--registry", default="data/registry/images.csv")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--out", default="reports/phase_2")
    p.add_argument("--n-gallery", type=int, default=24)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df, reg = load_table(a.dataset), pd.read_csv(a.registry)
    est = joblib.load(Path(a.models_dir) / "classical_v1.joblib")
    meta = json.loads((Path(a.models_dir) / "classical_v1.json").read_text())
    feats, thr = meta["features"], meta["threshold"]
    tr, va = df[df["split"] == "train"], df[df["split"] == "val"].copy()

    va["score"] = positive_score(est, va[feats].to_numpy(float))
    va["pred"] = va["score"] >= thr
    y = va["label"].to_numpy(int)
    va["kind"] = np.select([(y == 1) & va["pred"], (y == 1) & ~va["pred"], (y == 0) & va["pred"]],
                           ["TP", "FN", "FP"], default="TN")
    counts = va["kind"].value_counts().to_dict()
    print("Matrice (validation, seuil figé) :", counts)

    # 1. Plafond : où se perdent les parasites (détecteur ou classificateur) ?
    imgs = partition_images(df, reg, "val")
    n_true = int(imgs["n_boxes"].sum())
    boxes = va[va["label"] == 1].groupby(["image_id", "match_box_id"])["pred"].any()
    n_det, n_cls = len(boxes), int(boxes.sum())
    chain = {"boites_annotees": n_true, "perdues_par_le_detecteur": n_true - n_det,
             "perdues_par_le_classificateur": n_det - n_cls, "retrouvees": n_cls}
    print("Pertes au niveau boîte :", chain)

    # 2. Erreurs selon la qualité de l'image (terciles) et selon l'annotation
    rows = []
    for q in ("qual_sharpness", "qual_contrast", "qual_brightness"):
        if q in va.columns:
            t = pd.qcut(va[q].rank(method="first"), 3, labels=TERCILES)
            rows += [{"variable": q, "tercile": lab, **rates(va[t == lab])} for lab in TERCILES]
    for flag in (False, True):
        g = va[va["image_unannotated"].astype(bool) == flag]
        if len(g):
            rows.append({"variable": "image_unannotated", "tercile": str(flag), **rates(g)})
    err = pd.DataFrame(rows)
    err.to_csv(out / "errors_by_quality.csv", index=False)
    print(err.round(3).to_string(index=False))

    # 3. Profil des erreurs : médianes de quelques variables par issue
    key = [c for c in ("geo_area", "geo_circularity", "col_gray_std", "col_gray_diff") if c in va.columns]
    prof = va.groupby("kind")[key].median().round(3)
    prof.to_csv(out / "feature_medians_by_outcome.csv")
    print(prof.to_string())

    # 4. Galeries (échantillons aléatoires de FN et de FP)
    paths = reg.set_index("image_id")["image_path"].to_dict()
    gallery(va[va["kind"] == "FN"], paths, out / "fn_gallery.png", "Faux négatifs (validation)", a.n_gallery)
    gallery(va[va["kind"] == "FP"], paths, out / "fp_gallery.png", "Faux positifs (validation)", a.n_gallery)

    # 5. Explicabilité : importance par permutation (validation) et coefficients de la régression logistique
    pi = permutation_importance(est, va[feats].to_numpy(float), y, scoring="average_precision",
                                n_repeats=5, random_state=SEED, n_jobs=-1)
    imp = pd.DataFrame({"feature": feats, "drop_pr_auc": pi.importances_mean,
                        "std": pi.importances_std}).sort_values("drop_pr_auc", ascending=False)
    imp.to_csv(out / "permutation_importance.csv", index=False)
    print(imp.head(12).round(4).to_string(index=False))

    lr = fit_model(tuned_model("logreg", out), tr[feats].to_numpy(float), tr["label"].to_numpy(int))
    coef = pd.DataFrame({"feature": feats, "coef": lr.steps[-1][1].coef_[0]})
    coef = coef.reindex(coef["coef"].abs().sort_values(ascending=False).index)
    coef.to_csv(out / "logreg_coefficients.csv", index=False)
    print(coef.head(12).round(3).to_string(index=False))

    (out / "error_analysis.json").write_text(json.dumps(
        {"split": "val", "threshold": thr, "confusion": counts, "box_losses": chain}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())