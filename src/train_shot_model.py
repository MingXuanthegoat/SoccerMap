"""Stage 6: the shot-likelihood model -> outputs/model/.

For each ball action, the chance (0 to 1) that the acting team shoots within
shot_model.label_horizon_s seconds. Two LightGBM models are trained the same way:
- full: ball and tracking features. Stage 7 uses this one for expected threat.
- ball: ball features only, a yardstick that shows what the player positions add.

No class weights: they would inflate every probability, and expected threat subtracts them.
Settings are chosen by log loss on the validation matches. The test matches are scored by a
separate command, so they cannot influence a choice.

    python -m src.train_shot_model          # tune on validation, save both models
    python -m src.train_shot_model --test   # score the saved models on the test matches
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from src.config import ROOT, load_config
from src.features import BALL_FEATURES, TRACKING_FEATURES

LABEL = "shot_10s"
MODELS = {"full": BALL_FEATURES + TRACKING_FEATURES, "ball": BALL_FEATURES}


def model_dir() -> Path:
    """outputs/model, where this stage writes."""
    return ROOT / load_config()["paths"]["outputs"] / "model"


def fit(train: pd.DataFrame, valid: pd.DataFrame, features: list[str], leaves: int, min_rows: int,
        cfg: dict) -> lgb.Booster:
    """One model. Trees are added until validation log loss stops improving."""
    params = {"objective": "binary", "metric": "binary_logloss", "num_leaves": leaves,
              "min_data_in_leaf": min_rows, "learning_rate": cfg["learning_rate"],
              "seed": 0, "deterministic": True, "force_row_wise": True, "verbose": -1}
    data = lgb.Dataset(train[features], train[LABEL].astype(int))
    check = lgb.Dataset(valid[features], valid[LABEL].astype(int), reference=data)
    return lgb.train(params, data, cfg["max_trees"], valid_sets=[check],
                     callbacks=[lgb.early_stopping(cfg["early_stopping_trees"], verbose=False)])


def tune(train: pd.DataFrame, valid: pd.DataFrame, features: list[str], cfg: dict
         ) -> tuple[lgb.Booster, pd.DataFrame]:
    """Try every setting. Among those within tie_log_loss of the best, take the simplest."""
    tried, models = [], []
    for leaves, min_rows in itertools.product(cfg["num_leaves"], cfg["min_rows_per_leaf"]):
        model = fit(train, valid, features, leaves, min_rows, cfg)
        models.append(model)
        tried.append({"leaves": leaves, "min_rows": min_rows, "trees": model.best_iteration,
                      "log_loss": model.best_score["valid_0"]["binary_logloss"]})
    table = pd.DataFrame(tried)
    tied = table[table["log_loss"] <= table["log_loss"].min() + cfg["tie_log_loss"]]
    chosen = tied.sort_values(["leaves", "min_rows"], ascending=[True, False]).index[0]
    table["chosen"] = table.index == chosen
    return models[chosen], table


def score(rows: pd.DataFrame, p: np.ndarray) -> dict[str, float]:
    """AUC (higher is better), log loss and Brier (lower is better), mean guess against what happened."""
    y = rows[LABEL].astype(int)
    return {"auc": roc_auc_score(y, p), "log_loss": log_loss(y, p), "brier": brier_score_loss(y, p),
            "mean_guess": float(np.mean(p)), "shot_share": float(y.mean())}


def evaluate(rows: pd.DataFrame, models: dict[str, lgb.Booster], average: float, name: str) -> pd.DataFrame:
    """Scores per match and combined, next to always guessing the training average. Saves the plot."""
    guesses = {k: m.predict(rows[MODELS[k]]) for k, m in models.items()}
    guesses["average"] = np.full(len(rows), average)
    groups = {str(m): (rows["match_id"] == m).to_numpy() for m in rows["match_id"].unique()}
    groups["combined"] = np.ones(len(rows), dtype=bool)
    table = pd.DataFrame([{"rows": g, "model": k, **score(rows[mask], p[mask])}
                          for g, mask in groups.items() for k, p in guesses.items()])
    print(f"\n== {name} ==\n{table.round(4).to_string(index=False)}")

    fig, ax = plt.subplots(figsize=(6.5, 6))
    for k, colour in (("full", "tab:blue"), ("ball", "tab:orange")):
        happened, guessed = calibration_curve(rows[LABEL], guesses[k], n_bins=10, strategy="quantile")
        ax.plot(100 * guessed, 100 * happened, "o-", color=colour, label=f"{k} model")
    top = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, top], [0, top], "--", color="grey", lw=1, label="perfectly honest")
    ax.set(xlabel="Model's average guess (%)", ylabel="Shot within 10 s in reality (%)",
           title=f"Calibration on the {name} matches\n(each dot: a tenth of {len(rows):,} actions)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(model_dir() / f"calibration_{name}.png", dpi=110)
    plt.close(fig)
    return table


def save_metrics(**parts: object) -> None:
    """Add parts to outputs/model/metrics.json."""
    path = model_dir() / "metrics.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.write_text(json.dumps(old | parts, indent=1), encoding="utf-8")


def train_models(table: pd.DataFrame, cfg: dict) -> None:
    """Tune and save both models, and score them on validation."""
    train, valid = table[table["split"] == "train"], table[table["split"] == "validation"]
    (model_dir() / "metrics.json").unlink(missing_ok=True)   # test scores of older models are void
    models, tuning = {}, {}
    for name, features in MODELS.items():
        models[name], tried = tune(train, valid, features, cfg)
        models[name].save_model(model_dir() / f"shot_{name}.txt")
        tuning[name] = tried.to_dict("records")
        print(f"\n== tuning: {name} ==\n{tried.round(5).to_string(index=False)}")
    average = float(train[LABEL].mean())
    scores = evaluate(valid, models, average, "validation")

    # How much does the model lean on the one-sided match? Same settings, without it.
    best = next(t for t in tuning["full"] if t["chosen"])
    less = train[train["match_id"] != cfg["one_sided_match"]]
    without = score(valid, fit(less, valid, MODELS["full"], best["leaves"], best["min_rows"], cfg)
                    .predict(valid[MODELS["full"]]))
    print(f"\nfull model trained without {cfg['one_sided_match']}, on validation:",
          {k: round(v, 4) for k, v in without.items()})
    save_metrics(train_average=average, tuning=tuning, validation=scores.to_dict("records"),
                 validation_without_one_sided_match=without)


def test_models(table: pd.DataFrame) -> None:
    """Score the saved models on the test matches."""
    average = json.loads((model_dir() / "metrics.json").read_text(encoding="utf-8"))["train_average"]
    models = {k: lgb.Booster(model_file=model_dir() / f"shot_{k}.txt") for k in MODELS}
    scores = evaluate(table[table["split"] == "test"], models, average, "test")
    save_metrics(test=scores.to_dict("records"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", action="store_true", help="score the saved models on the test matches")
    args = parser.parse_args()
    cfg = load_config()
    model_dir().mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet(ROOT / cfg["paths"]["outputs"] / "features.parquet")
    if args.test:
        test_models(table)
    else:
        train_models(table, cfg["shot_model"])


if __name__ == "__main__":
    main()
