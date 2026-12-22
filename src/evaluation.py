"""Day-based cross-validation and metrics shared by every experiment."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             make_scorer, recall_score)

from data_processing import CLASSES, ROOT

# Only 3 of the 7 days contain people, so each fold holds out ONE occupied day
# plus one or two empty days.
FOLD_OF_DAY = {"2017/12/22": 0, "2017/12/24": 0, "2018/01/11": 0,
               "2017/12/23": 1, "2017/12/25": 1,
               "2018/01/10": 2, "2017/12/26": 2}
N_FOLDS = 3
FOLD_NAMES = ["22Dec", "23Dec", "10Jan"]
RESULTS = ROOT / "results"
FIGURES = ROOT / "reports" / "figures"

# error cost: a missed person (comfort loss) vs. a false alarm (wasted energy)
COST_MISSED = 2.0
COST_FALSE_ALARM = 1.0


def fold_ids(df):
    return df["Date"].map(FOLD_OF_DAY).to_numpy()


def day_splits(df):
    fold = fold_ids(df)
    return [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(N_FOLDS)]


def present_macro_f1(y_true, y_pred):
    """Macro-F1 over the classes that occur in y_true (10 Jan has no class 1)."""
    return f1_score(y_true, y_pred, labels=np.unique(y_true), average="macro", zero_division=0)


MACRO_F1_SCORER = make_scorer(present_macro_f1)


def cross_predict(model, X, y, splits):
    """Out-of-fold predictions; a fresh copy of the model is fitted per fold."""
    X, y = np.asarray(X), np.asarray(y)
    pred = np.empty_like(y)
    for train, test in splits:
        pred[test] = clone(model).fit(X[train], y[train]).predict(X[test])
    return pred


def error_cost(y_true, y_pred, missed=COST_MISSED, false_alarm=COST_FALSE_ALARM):
    """Weighted presence errors per 1000 readings (miscounts are not included)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n_missed = ((y_true > 0) & (y_pred == 0)).sum()
    n_false = ((y_true == 0) & (y_pred > 0)).sum()
    return 1000.0 * (missed * n_missed + false_alarm * n_false) / len(y_true)


def scores(y_true, y_pred, fold):
    """All reported metrics: pooled out-of-fold values plus one F1 per fold."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    occupied = y_true > 0
    per_fold = [present_macro_f1(y_true[fold == k], y_pred[fold == k]) for k in range(N_FOLDS)]
    recall = recall_score(y_true, y_pred, average=None, labels=CLASSES, zero_division=0)
    out = {
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "fold_mean": float(np.mean(per_fold)),
        "fold_std": float(np.std(per_fold)),
    }
    out.update({f"f1_{n}": v for n, v in zip(FOLD_NAMES, per_fold)})
    out.update({f"recall_{c}": r for c, r in zip(CLASSES, recall)})
    out["occupied_as_empty"] = float((y_pred[occupied] == 0).mean())
    out["empty_as_occupied"] = float((y_pred[~occupied] > 0).mean())
    out["error_cost"] = error_cost(y_true, y_pred)
    return out


def save_table(rows, folder, name):
    path = RESULTS / folder
    path.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(path / name, index=False)
    return table
