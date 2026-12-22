"""Default vs. tuned models with nested day-based cross-validation.

Outer loop: the 3 day folds (used only for testing).
Inner loop: GridSearchCV on the two remaining day groups, leave one group out.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut

from data_processing import ROOT, TARGET, prepare
from evaluation import (MACRO_F1_SCORER, RESULTS, cross_predict, day_splits, fold_ids,
                        save_table, scores)
from models import PARAM_GRIDS, default_models

MODEL_DIR = ROOT / "models" / "saved_models"


def search(name, model, X, y, groups):
    n_jobs = 1 if name in ("Random Forest", "XGBoost") else -1
    gs = GridSearchCV(model, PARAM_GRIDS[name], scoring=MACRO_F1_SCORER,
                      cv=LeaveOneGroupOut(), n_jobs=n_jobs, refit=True, error_score="raise")
    return gs.fit(X, y, groups=groups)


def main():
    df, sets = prepare()
    y, fold, splits = df[TARGET].to_numpy(), fold_ids(df), day_splits(df)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    rows, preds, chosen = [], {}, {}
    # default settings on both feature sets
    for fs, cols in sets.items():
        for name, model in default_models().items():
            yp = cross_predict(model, df[cols], y, splits)
            rows.append({"model": name, "features": fs, "setting": "default", **scores(y, yp, fold)})
            preds[f"{name}|{fs}|default"] = yp
            print(f"default {fs:8s} {name:20s} mF1={rows[-1]['macro_f1']:.3f}", flush=True)

    # tuned settings, engineered features
    X = df[sets["raw+eng"]].to_numpy()
    for name, model in default_models().items():
        if name not in PARAM_GRIDS:
            continue
        t0, yp, per_fold = time.time(), np.empty_like(y), []
        for k, (train, test) in enumerate(splits):
            gs = search(name, clone(model), X[train], y[train], fold[train])
            yp[test] = gs.predict(X[test])
            per_fold.append({"test_fold": k, "params": gs.best_params_,
                             "inner_macro_f1": round(float(gs.best_score_), 4)})
        rows.append({"model": name, "features": "raw+eng", "setting": "tuned", **scores(y, yp, fold)})
        preds[f"{name}|raw+eng|tuned"] = yp
        chosen[name] = {"per_outer_fold": per_fold, "search_seconds": round(time.time() - t0, 1),
                        "grid_size": int(np.prod([len(v) for v in PARAM_GRIDS[name].values()]))}
        print(f"tuned   raw+eng  {name:20s} mF1={rows[-1]['macro_f1']:.3f} "
              f"({chosen[name]['search_seconds']} s)", flush=True)

    table = save_table(rows, "tuning", "tuned_vs_default.csv")
    pd.DataFrame(preds).to_csv(RESULTS / "tuning" / "predictions.csv", index=False)
    with open(RESULTS / "tuning" / "best_params.json", "w") as f:
        json.dump(chosen, f, indent=1)

    # Selected model = highest pooled macro-F1. Keep one copy per fold (so demos
    # can predict a day the model never saw) and one trained on all days.
    candidates = table[table.features == "raw+eng"]
    best = candidates.loc[candidates.macro_f1.idxmax()]
    base = default_models()[best.model]

    def fit(rows_idx):
        if best.setting == "tuned":
            return search(best.model, clone(base), X[rows_idx], y[rows_idx], fold[rows_idx]).best_estimator_
        return clone(base).fit(X[rows_idx], y[rows_idx])

    bundle = {"name": best.model, "setting": best.setting, "features": sets["raw+eng"],
              "fold_models": [fit(train) for train, _ in splits],
              "final_model": fit(np.arange(len(y)))}
    joblib.dump(bundle, MODEL_DIR / "occupancy_model.joblib", compress=3)
    with open(RESULTS / "tuning" / "selected_model.json", "w") as f:
        json.dump({"model": best.model, "setting": best.setting,
                   "macro_f1": float(best.macro_f1)}, f, indent=1)
    print("selected:", best.model, best.setting, round(best.macro_f1, 3))


if __name__ == "__main__":
    main()
