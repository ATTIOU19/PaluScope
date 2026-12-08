from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.evaluation.cv import positive_score
from src.pipeline.detect_parasites import detect_parasites, load_model, merge_count

TABLE, REG = Path("data/processed/candidates_v1.csv.gz"), Path("data/registry/images.csv")


def test_merge_count():
    assert merge_count([], 20) == 0
    assert merge_count([(0, 0), (10, 0), (100, 100)], 20) == 2
    assert merge_count([(0, 0), (15, 0), (30, 0)], 20) == 1      # chaîne : composantes connexes


def test_synthetic_image_structure():
    img = np.full((750, 750, 3), 210, np.uint8)
    for cx, cy in [(100, 100), (300, 400), (600, 200)]:
        cv2.circle(img, (cx, cy), 6, (90, 40, 110), -1)
    r = detect_parasites(img)
    assert set(r) == {"candidates", "count", "quality", "meta"}
    assert r["count"] <= len([c for c in r["candidates"] if c["label_pred"]])
    assert all(0.0 <= c["score"] <= 1.0 for c in r["candidates"])


@pytest.mark.skipif(not (TABLE.exists() and REG.exists()), reason="table ou registre absents")
def test_scores_match_the_table():
    df, reg = pd.read_csv(TABLE), pd.read_csv(REG).set_index("image_id")
    model = load_model()
    est, meta = model
    ids = [i for i in df[df["split"] == "val"]["image_id"].unique()
           if (Path(reg.loc[i, "image_path"])).exists()][:3]
    if not ids:
        pytest.skip("images brutes absentes")
    for i in ids:
        ref = df[df["image_id"] == i].sort_values(["x", "y"])
        res = detect_parasites(reg.loc[i, "image_path"], model=model)
        got = sorted(res["candidates"], key=lambda c: (c["bbox"][0], c["bbox"][1]))
        assert len(got) == len(ref)
        exp = positive_score(est, ref[meta["features"]].to_numpy(float))
        s_got = np.array([c["score"] for c in got])
        assert np.abs(s_got - exp).max() < 0.02                                   # arrondi %.6g de la table
        assert ((s_got >= meta["threshold"]) == (exp >= meta["threshold"])).mean() >= 0.98