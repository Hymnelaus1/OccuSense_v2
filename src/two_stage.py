"""Two-stage model: (1) is the room occupied? (2) if so, how many people?

The aim is the 10 January weakness, where people sit with very little light.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import confusion_matrix

from data_processing import CLASSES, SENSOR_GROUPS, TARGET, prepare
from evaluation import cross_predict, day_splits, fold_ids, save_table, scores
from models import default_models
from plotting import plt, save


class TwoStage(ClassifierMixin, BaseEstimator):
    """Stage 1 decides empty/occupied, stage 2 counts on occupied rows only."""

    def __init__(self, presence, counter, presence_idx, counter_idx):
        self.presence = presence
        self.counter = counter
        self.presence_idx = presence_idx
        self.counter_idx = counter_idx

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        self.presence_ = clone(self.presence).fit(X[:, self.presence_idx], (y > 0).astype(int))
        self.counter_ = clone(self.counter).fit(X[y > 0][:, self.counter_idx], y[y > 0])
        return self

    def predict(self, X):
        X = np.asarray(X)
        occupied = self.presence_.predict(X[:, self.presence_idx]).astype(bool)
        out = np.zeros(len(X), dtype=int)
        if occupied.any():
            out[occupied] = self.counter_.predict(X[occupied][:, self.counter_idx])
        return out


def main():
    df, sets = prepare()
    cols = sets["raw+eng"]
    y, fold, splits = df[TARGET].to_numpy(), fold_ids(df), day_splits(df)
    every = list(range(len(cols)))
    motion = [i for i, c in enumerate(cols)
              if SENSOR_GROUPS["PIR"](c) or SENSOR_GROUPS["sound"](c)
              or c in ("co2_diff1", "co2_diff10", "S5_CO2_Slope")]
    dark = [i for i, c in enumerate(cols) if not SENSOR_GROUPS["light"](c)]
    models = default_models()
    rf, lr = models["Random Forest"], models["Logistic Regression"]

    variants = {
        "Single-stage RF": rf,
        "Two-stage: RF presence (PIR, sound, CO2 change) + RF count": TwoStage(rf, rf, motion, every),
        "Two-stage: LR presence (PIR, sound, CO2 change) + RF count": TwoStage(lr, rf, motion, every),
        "Two-stage: RF presence (no light) + RF count": TwoStage(rf, rf, dark, every),
        "Two-stage: RF presence (PIR, sound, CO2 change) + RF count (no light)":
            TwoStage(rf, rf, motion, dark),
    }
    rows, preds = [], {}
    jan = fold == 2
    for name, model in variants.items():
        yp = cross_predict(model, df[cols], y, splits)
        preds[name] = yp
        rows.append({"variant": name, **scores(y, yp, fold),
                     "jan10_3p_as_empty": int((jan & (y == 3) & (yp == 0)).sum()),
                     "jan10_occupied_as_empty": int((jan & (y > 0) & (yp == 0)).sum()),
                     "jan10_3p_correct": int((jan & (y == 3) & (yp == 3)).sum())})
        print(f"{name:70s} mF1={rows[-1]['macro_f1']:.3f} 10Jan={rows[-1]['f1_10Jan']:.3f} "
              f"3p->empty={rows[-1]['jan10_3p_as_empty']}", flush=True)
    save_table(rows, "two_stage", "comparison.csv")

    # what do the sensors show in the missed rows?
    check = []
    for label, mask in [("10 Jan, 3 people", jan & (y == 3)), ("22-23 Dec, 3 people", (~jan) & (y == 3)),
                        ("all empty rows", y == 0)]:
        part = df[mask]
        check.append({"rows": label, "n": int(mask.sum()), "light_mean": part.light_mean.mean(),
                      "pir_active_share": part.pir_any.mean(), "sound_mean": part.sound_mean.mean(),
                      "co2": part.S5_CO2.mean(), "co2_change_5min": part.co2_diff10.mean()})
    save_table(check, "two_stage", "jan10_sensor_check.csv")

    shown = list(variants)[:2]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for ax, name, title in zip(axes, shown, ["Single-stage", "Two-stage"]):
        cm = confusion_matrix(y[jan], preds[name][jan], labels=CLASSES)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in CLASSES:
            for j in CLASSES:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if norm[i, j] > 0.6 else "black")
        ax.set(xticks=CLASSES, yticks=CLASSES, xlabel="Predicted", ylabel="True",
               title=f"{title}, 10 January")
    save(fig, "two_stage_jan10")


if __name__ == "__main__":
    main()
