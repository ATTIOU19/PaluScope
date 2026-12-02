"""Détecteur classique V1 : image brute -> qualité -> candidats -> features -> score -> comptage.

Prototype de recherche : aucun diagnostic clinique. Le comptage est préliminaire (voir merge_dist).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.candidates.extract import CandidateParams
from src.data.candidate_eval import load_rgb
from src.evaluation.cv import positive_score
from src.features.builder import FAMILIES, candidate_rows, load_features_config
from src.quality.analyzer import analyze_image

DEFAULTS = {
    "model_dir": "models",
    "model_name": "classical_v1",
    "candidates_config": "configs/candidates_v1.json",
    "features_config": "configs/features_v1.json",
    "merge_dist": 20.0,   # px : deux positifs dont les centres sont plus proches comptent pour un seul parasite
}


def load_model(model_dir="models", name="classical_v1"):
    d = Path(model_dir)
    meta = json.loads((d / f"{name}.json").read_text(encoding="utf-8"))
    return joblib.load(d / f"{name}.joblib"), meta


def _families(features):
    present = {c.split("_", 1)[0] for c in features}
    return tuple(f for f in FAMILIES if f in present)


def merge_count(centers, dist: float) -> int:
    """Nombre de groupes de centres reliés par une distance < dist (composantes connexes)."""
    n = len(centers)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if np.hypot(centers[i][0] - centers[j][0], centers[i][1] - centers[j][1]) < dist:
                parent[find(i)] = find(j)
    return len({find(i) for i in range(n)})


def detect_parasites(image, model=None, config=None) -> dict:
    cfg = {**DEFAULTS, **(config or {})}
    est, meta = model if model is not None else load_model(cfg["model_dir"], cfg["model_name"])
    features = meta["features"]

    img = load_rgb(image) if isinstance(image, (str, Path)) else np.asarray(image)
    params = CandidateParams(**json.loads(Path(cfg["candidates_config"]).read_text(encoding="utf-8"))["params"])
    fcfg = load_features_config(cfg["features_config"])

    rows, _ = candidate_rows(img, [], params, norm_mode=fcfg.get("norm_mode", "none"),
                             families=_families(features), shrink=fcfg.get("label_shrink", 1.0),
                             patch_size=fcfg.get("patch_size", 48))
    out_meta = {"model_version": meta.get("model_version"), "candidates_cfg": "candidates_v1",
                "features_cfg": "features_v1", "threshold": meta["threshold"],
                "norm_mode": fcfg.get("norm_mode", "none"), "merge_dist": cfg["merge_dist"]}
    result = {"candidates": [], "count": 0, "quality": analyze_image(img), "meta": out_meta}
    if not rows:
        return result

    df = pd.DataFrame(rows)
    scores = positive_score(est, df[features].to_numpy(float))
    thr = meta["threshold"]
    centers = []
    for r, s in zip(rows, scores):
        pos = bool(s >= thr)
        result["candidates"].append({"id": int(r["candidate_index"]), "bbox": (r["x"], r["y"], r["w"], r["h"]),
                                     "score": float(s), "label_pred": int(pos)})
        if pos:
            centers.append((r["x"] + r["w"] / 2, r["y"] + r["h"] / 2))
    result["count"] = merge_count(centers, cfg["merge_dist"]) if centers else 0
    return result