"""Check outputs/model/: plain recount of the scores, luck, and whether the guesses make football sense.

Run after both commands of src.train_shot_model.

    python -m scripts.check_shot_model
"""
from __future__ import annotations

import json
import math

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.train_shot_model import LABEL, MODELS, model_dir

BLOCK_S = 300   # neighbouring actions are alike, so luck is judged on 5-minute blocks, not rows


def recount(y: list, p: list) -> dict[str, float]:
    """AUC pair by pair, log loss and Brier row by row, without scikit-learn."""
    yes, no = [b for a, b in zip(y, p) if a], np.array([b for a, b in zip(y, p) if not a])
    auc = sum((no < s).sum() + (no == s).sum() / 2 for s in yes) / (len(yes) * len(no))
    penalty = sum(-math.log(b if a else 1 - b) for a, b in zip(y, p)) / len(y)
    return {"auc": auc, "log_loss": penalty, "brier": sum((b - a) ** 2 for a, b in zip(y, p)) / len(y)}


def main() -> None:
    cfg = load_config()
    f = pd.read_parquet(ROOT / cfg["paths"]["outputs"] / "features.parquet")
    metrics = json.loads((model_dir() / "metrics.json").read_text(encoding="utf-8"))
    by_split = f.groupby("match_id")["split"].nunique()
    assert (by_split == 1).all(), "a match is in two splits"
    models = {k: lgb.Booster(model_file=model_dir() / f"shot_{k}.txt") for k in MODELS}
    for k, features in MODELS.items():
        assert models[k].feature_name() == features, (k, models[k].feature_name())
        f[k] = models[k].predict(f[features])
    f["average"] = metrics["train_average"]

    for split in ("validation", "test"):
        for saved in metrics[split]:
            rows = f[f["split"] == split]
            if saved["rows"] != "combined":
                rows = rows[rows["match_id"] == int(saved["rows"])]
            for name, value in recount(rows[LABEL].tolist(), rows[saved["model"]].tolist()).items():
                assert abs(value - saved[name]) < 1e-6, (split, saved, name, value)
    print("saved models reproduce every AUC, log loss and Brier score in metrics.json (plain recount)")

    print("\n== full minus ball: log loss, resampling 5-minute blocks (below 0: positions help) ==")
    rng = np.random.default_rng(0)
    for split in ("validation", "test"):
        v = f[f["split"] == split]
        loss = {k: -np.log(np.where(v[LABEL], v[k], 1 - v[k])) for k in MODELS}
        blocks = (v.assign(gain=loss["full"] - loss["ball"], block=v["frame"] // (BLOCK_S * cfg["video"]["fps"]))
                  .groupby(["match_id", "half", "block"])["gain"].agg(["sum", "size"]).to_numpy())
        draws = blocks[rng.integers(0, len(blocks), (5000, len(blocks)))].sum(axis=1)
        low, high = np.percentile(draws[:, 0] / draws[:, 1], [2.5, 97.5])
        print(f"{split}: {blocks[:, 0].sum() / blocks[:, 1].sum():+.4f}, 95 % range {low:+.4f} to {high:+.4f}")

    t = f[f["split"] == "test"]
    print("\n== test matches: average guess and reality (%) by distance to goal ==")
    g = t.groupby(pd.cut(t["goal_distance"], [0, 15, 25, 35, 50, 120]), observed=True)
    print((100 * g[["full", "ball", LABEL]].mean()).round(1).assign(rows=g.size()).to_string())
    gain = pd.Series(models["full"].feature_importance("gain"), index=MODELS["full"])
    print("\n== full model: share of training gain (%) ==")
    print((100 * gain / gain.sum()).sort_values(ascending=False).round(1).to_string())


if __name__ == "__main__":
    main()
