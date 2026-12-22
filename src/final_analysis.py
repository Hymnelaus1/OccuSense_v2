"""Final comparison: cost, uncertainty, importance, confusion matrix, figures."""
import json

import joblib
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold

from data_processing import CLASSES, SENSOR_GROUPS, TARGET, prepare
from evaluation import (RESULTS, cross_predict, day_splits, error_cost, fold_ids, present_macro_f1,
                        save_table, scores)
from models import SEED, default_models
from plotting import BLUE, GREY, ORANGE, plt, save
from tuning import MODEL_DIR

N_BOOT = 2000
N_REPEAT = 10


def bootstrap_ci(y, preds, dates, occupied_days):
    """Day-block bootstrap: resample whole days, occupied and empty separately."""
    rng = np.random.default_rng(SEED)
    index = {d: np.where(dates == d)[0] for d in np.unique(dates)}
    occupied = [d for d in index if d in occupied_days]
    empty = [d for d in index if d not in occupied_days]
    values = []
    for _ in range(N_BOOT):
        days = list(rng.choice(occupied, len(occupied))) + list(rng.choice(empty, len(empty)))
        idx = np.concatenate([index[d] for d in days])
        values.append(present_macro_f1(y[idx], preds[idx]))
    return np.percentile(values, [2.5, 97.5])


def main():
    df, sets = prepare()
    y, splits = df[TARGET].to_numpy(), day_splits(df)
    dates = df["Date"].to_numpy()
    occupied_days = set(df.loc[df[TARGET] > 0, "Date"])
    table = pd.read_csv(RESULTS / "tuning" / "tuned_vs_default.csv")
    preds = pd.read_csv(RESULTS / "tuning" / "predictions.csv")
    with open(RESULTS / "tuning" / "selected_model.json") as f:
        selected = json.load(f)
    best_key = f"{selected['model']}|raw+eng|{selected['setting']}"
    best = preds[best_key].to_numpy()

    eng = table[table.features == "raw+eng"].copy()
    intervals, costs = [], []
    for r in eng.itertuples():
        p = preds[f"{r.model}|raw+eng|{r.setting}"].to_numpy()
        low, high = bootstrap_ci(y, p, dates, occupied_days)
        intervals.append({"model": r.model, "setting": r.setting, "macro_f1": r.macro_f1,
                          "ci_low": low, "ci_high": high})
        costs.append({"model": r.model, "setting": r.setting,
                      **{f"cost_missed_{w}": error_cost(y, p, missed=w) for w in (1, 2, 3, 5)}})
    save_table(intervals, "final", "bootstrap_ci.csv")
    save_table(costs, "final", "cost_sensitivity.csv")
    save_table(eng.sort_values("macro_f1", ascending=False), "final", "model_comparison.csv")

    # grouped permutation importance on the held-out days
    bundle = joblib.load(MODEL_DIR / "occupancy_model.joblib")
    cols = bundle["features"]
    X = df[cols].to_numpy()
    rng = np.random.default_rng(SEED)
    drops = {g: [] for g in SENSOR_GROUPS}
    for model, (_, test) in zip(bundle["fold_models"], splits):
        base = present_macro_f1(y[test], model.predict(X[test]))
        for group, belongs in SENSOR_GROUPS.items():
            idx = [i for i, c in enumerate(cols) if belongs(c)]
            for _ in range(N_REPEAT):
                shuffled = X[test].copy()
                shuffled[:, idx] = shuffled[rng.permutation(len(shuffled))][:, idx]
                drops[group].append(base - present_macro_f1(y[test], model.predict(shuffled)))
    ranked = sorted([{"group": g, "f1_drop": float(np.mean(v)), "std": float(np.std(v))}
                     for g, v in drops.items()], key=lambda r: -r["f1_drop"])
    imp = save_table(ranked, "final", "permutation_importance.csv")

    cm = confusion_matrix(y, best, labels=CLASSES)
    save_table([{"true": i, **{f"pred_{j}": int(cm[i, j]) for j in CLASSES}} for i in CLASSES],
               "final", "confusion_matrix.csv")
    errors = []
    for d in sorted(occupied_days):
        m = dates == d
        errors.append({"date": d, "rows": int(m.sum()), "errors": int((best[m] != y[m]).sum()),
                       "occupied_as_empty": int((m & (y > 0) & (best == 0)).sum()),
                       "two_as_three": int((m & (y == 2) & (best == 3)).sum()),
                       "three_as_two": int((m & (y == 3) & (best == 2)).sum())})
    save_table(errors, "final", "errors_by_day.csv")

    # how optimistic is a shuffled split? (for comparison only, never for selection)
    shuffled_cv = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, y))
    leak = []
    for name in ("Logistic Regression", "Random Forest"):
        for split_name, cv in (("day folds", splits), ("random 5-fold", shuffled_cv)):
            p = cross_predict(default_models()[name], df[sets["raw16"]], y, cv)
            leak.append({"model": name, "split": split_name,
                         "macro_f1": scores(y, p, fold_ids(df))["macro_f1"]})
    save_table(leak, "final", "random_vs_day_split.csv")

    # ---- figures
    pick = eng.set_index(["model", "setting"]).macro_f1
    names = [n for n in eng.model.unique() if n != "Majority class"]
    order = sorted(names, key=lambda n: pick[(n, "default")])
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    pos = np.arange(len(order))
    ax.barh(pos - 0.2, [pick[(n, "default")] for n in order], 0.4, color=GREY, label="default")
    ax.barh(pos + 0.2, [pick[(n, "tuned")] for n in order], 0.4, color=BLUE, label="tuned (nested CV)")
    ax.axvline(0.80, ls="--", color="#444", lw=1)
    ax.axvline(pick[("Majority class", "default")], ls=":", color=ORANGE, lw=1.5)
    ax.set_yticks(pos, order)
    ax.set(xlim=(0, 1), xlabel="Macro-F1 (dashed: 0.80 target, dotted: majority class)")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    save(fig, "model_comparison")

    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in CLASSES:
        for j in CLASSES:
            ax.text(j, i, f"{cm[i, j]}\n{100 * norm[i, j]:.0f}%", ha="center", va="center",
                    fontsize=8, color="white" if norm[i, j] > 0.6 else "black")
    ax.set(xticks=CLASSES, yticks=CLASSES, xlabel="Predicted", ylabel="True",
           title=f"{selected['model']} ({selected['setting']})")
    save(fig, "confusion_matrix")

    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    ax.barh(imp.group[::-1], imp.f1_drop[::-1], xerr=imp["std"][::-1], color=BLUE)
    ax.set(xlabel="Macro-F1 lost when the sensor group is shuffled", title="Permutation importance")
    save(fig, "permutation_importance")

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.4))
    for ax, d, title in zip(axes, sorted(occupied_days), ["22 December", "23 December", "10 January"]):
        m = dates == d
        t = df.timestamp[m]
        ax.step(t, y[m], where="post", color="#333", label="true")
        ax.plot(t, best[m], ".", ms=2.5, color=ORANGE, label="predicted")
        ax.set(title=title, yticks=CLASSES)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    save(fig, "timeline_predictions")
    # what the sensors and the model did on the difficult day
    m = dates == "2018/01/10"
    t = df.timestamp[m]
    fig, axes = plt.subplots(5, 1, figsize=(5.6, 6.8), sharex=True)
    axes[0].step(t, y[m], where="post", color="#333", label="true")
    axes[0].plot(t, best[m], ".", ms=2.5, color=ORANGE, label="predicted")
    axes[0].set(yticks=CLASSES, ylabel="People", title="10 January")
    axes[0].legend(frameon=False, fontsize=8)
    for ax, column, label in zip(axes[1:], ["light_mean", "sound_mean", "S5_CO2", "pir_roll10"],
                                 ["Light (lux)", "Sound (V)", "CO2 (ppm)", "PIR share"]):
        ax.plot(t, df.loc[m, column], color=BLUE, lw=0.9)
        ax.set_ylabel(label)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    save(fig, "jan10_signals")
    print("final analysis done for", best_key)


if __name__ == "__main__":
    main()
