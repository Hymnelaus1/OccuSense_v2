"""ENG345 progress report - Room Occupancy Estimation (OccuSense).
EDA, preprocessing, feature engineering, baselines and first models.
Usage: python analysis.py <path to Occupancy_Estimation.csv> <output dir>
"""
import sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                             confusion_matrix, balanced_accuracy_score)
from xgboost import XGBClassifier

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})
C4 = ["#9aa5b1", "#4c78a8", "#f58518", "#e45756"]   # 0,1,2,3 people
R = {}                                               # all numbers for the report

# ------------------------------------------------------------------ 1. load + quality
df = pd.read_csv(SRC)
df["timestamp"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%Y/%m/%d %H:%M:%S")
df = df.sort_values("timestamp").reset_index(drop=True)
y = df["Room_Occupancy_Count"]
SENS = [c for c in df.columns if c.startswith("S")]
R["shape"] = list(df.shape)
R["n_sensor_features"] = len(SENS)
R["missing"] = int(df.isna().sum().sum())
R["dup_rows"] = int(df.duplicated().sum())
R["dup_sensor_rows"] = int(df[SENS].duplicated().sum())
R["class_counts"] = y.value_counts().sort_index().to_dict()
R["class_pct"] = (y.value_counts(normalize=True).sort_index() * 100).round(1).to_dict()
R["per_day"] = pd.crosstab(df["Date"], y).to_dict(orient="index")
dt = df["timestamp"].diff().dt.total_seconds()
R["dt_median"] = float(dt.median())
R["n_gaps_gt_2min"] = int((dt > 120).sum())
R["max_gap_days"] = round(float(dt.max()) / 86400, 1)
R["time_range"] = [str(df.timestamp.min()), str(df.timestamp.max())]

desc = df[SENS].describe().T[["mean", "std", "min", "max"]].round(2)
desc["mean_empty"] = df.loc[y == 0, SENS].mean().round(2)
desc["mean_3p"] = df.loc[y == 3, SENS].mean().round(2)
desc.to_csv(OUT / "sensor_stats.csv")

# IQR outlier screen (lecture method) - report only, values are physically plausible
q1, q3 = df[SENS].quantile(0.25), df[SENS].quantile(0.75)
iqr = q3 - q1
iqr_out = ((df[SENS] < q1 - 1.5 * iqr) | (df[SENS] > q3 + 1.5 * iqr))
R["iqr_outlier_share"] = (iqr_out.mean() * 100).round(1).to_dict()
R["iqr_outliers_occupied_share"] = round(float(y[iqr_out.any(axis=1)].gt(0).mean() * 100), 1)

# group-level means by class
groups = {"Temp": [f"S{i}_Temp" for i in range(1, 5)],
          "Light": [f"S{i}_Light" for i in range(1, 5)],
          "Sound": [f"S{i}_Sound" for i in range(1, 5)]}
bycls = pd.DataFrame({g: df[c].mean(axis=1) for g, c in groups.items()})
bycls["CO2"] = df["S5_CO2"]
bycls["PIR_any"] = df[["S6_PIR", "S7_PIR"]].max(axis=1)
R["mean_by_class"] = bycls.groupby(y).mean().round(3).to_dict(orient="index")
R["corr_with_target"] = df[SENS].corrwith(y, method="spearman").round(2).sort_values(ascending=False).to_dict()

# ------------------------------------------------------------------ 2. feature engineering
def add_features(d):
    """Causal features: only current and past readings, computed inside each
    continuous recording segment so rolling windows never cross a time gap."""
    d = d.copy()
    seg = (d["timestamp"].diff().dt.total_seconds() > 120).cumsum()
    T, L, S = groups["Temp"], groups["Light"], groups["Sound"]
    d["temp_mean"], d["temp_range"] = d[T].mean(axis=1), d[T].max(axis=1) - d[T].min(axis=1)
    d["light_mean"], d["light_max"], d["light_std"] = d[L].mean(axis=1), d[L].max(axis=1), d[L].std(axis=1)
    d["lights_on"] = (d[L] > 100).sum(axis=1)            # desk lamps switched on
    d["sound_mean"], d["sound_max"] = d[S].mean(axis=1), d[S].max(axis=1)
    d["pir_any"] = d[["S6_PIR", "S7_PIR"]].max(axis=1)
    g = d.groupby(seg)
    for w in (5, 10):                                # 2.5 and 5 minutes
        d[f"sound_mean_roll{w}"] = g["sound_mean"].transform(lambda s: s.rolling(w, 1).mean())
        d[f"pir_roll{w}"] = g["pir_any"].transform(lambda s: s.rolling(w, 1).mean())
    d["light_mean_roll5"] = g["light_mean"].transform(lambda s: s.rolling(5, 1).mean())
    d["co2_diff1"] = g["S5_CO2"].diff(1).fillna(0)
    d["co2_diff10"] = g["S5_CO2"].diff(10).fillna(0)  # 5-min CO2 change
    d["temp_diff10"] = g["temp_mean"].diff(10).fillna(0)
    d["light_lag1"] = g["light_mean"].shift(1).bfill()
    d["sound_lag1"] = g["sound_mean"].shift(1).bfill()
    h = d["timestamp"].dt.hour + d["timestamp"].dt.minute / 60
    d["hour_sin"], d["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    return d

df = add_features(df)
ENG = [c for c in df.columns if c not in SENS + ["Date", "Time", "timestamp", "Room_Occupancy_Count"]]
ENG_NOTIME = [c for c in ENG if not c.startswith("hour")]
FEATS = {"raw16": SENS, "raw+eng": SENS + ENG_NOTIME, "raw+eng+time": SENS + ENG}
R["n_new_features"] = len(ENG)
R["new_features"] = ENG
R["n_segments"] = int((df["timestamp"].diff().dt.total_seconds() > 120).sum() + 1)

# ------------------------------------------------------------------ 3. day-based CV folds
# Only 3 of 7 days contain people, so plain leave-one-day-out gives folds with a
# single class.  Each fold holds out ONE occupied day plus 1-2 empty days.
FOLD_OF_DAY = {"2017/12/22": 0, "2017/12/24": 0, "2018/01/11": 0,
               "2017/12/23": 1, "2017/12/25": 1,
               "2018/01/10": 2, "2017/12/26": 2}
fold = df["Date"].map(FOLD_OF_DAY).values
day_cv = [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(3)]
R["fold_sizes"] = [int((fold == k).sum()) for k in range(3)]
R["fold_test_classes"] = [pd.Series(y[fold == k]).value_counts().sort_index().to_dict() for k in range(3)]

def models():
    sc = lambda m: make_pipeline(StandardScaler(), m)
    return {
        "Majority class": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": sc(LogisticRegression(max_iter=2000, class_weight="balanced")),
        "Gaussian NB": sc(GaussianNB()),
        "KNN (k=5)": sc(KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42),
        "SVM (RBF)": sc(SVC(C=1.0, gamma="scale", class_weight="balanced")),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                class_weight="balanced", n_jobs=-1, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                                 subsample=0.8, colsample_bytree=0.8, n_jobs=4,
                                 random_state=42, eval_metric="mlogloss"),
    }

def scores(yt, yp):
    yt, yp = np.asarray(yt), np.asarray(yp)
    occ = yt > 0
    return {"acc": accuracy_score(yt, yp),
            "macro_f1": f1_score(yt, yp, average="macro", labels=[0, 1, 2, 3], zero_division=0),
            "bal_acc": balanced_accuracy_score(yt, yp),
            "recall": recall_score(yt, yp, average=None, labels=[0, 1, 2, 3], zero_division=0).tolist(),
            # error types from the proposal
            "false_empty_rate": float((yp[occ] == 0).mean()),      # comfort loss
            "false_occupied_rate": float((yp[~occ] > 0).mean())}   # wasted energy

def per_fold_f1(yt, yp):
    out = []
    for k in range(3):
        m = fold == k
        labs = sorted(set(yt[m]))
        out.append(f1_score(yt[m], yp[m], average="macro", labels=labs, zero_division=0))
    return out

results, preds = [], {}
yv = y.values
for fs_name, cols in FEATS.items():
    X = df[cols].values
    for name, mdl in models().items():
        if fs_name != "raw16" and name in ("Majority class",):
            continue
        t0 = time.time()
        yp = cross_val_predict(mdl, X, yv, cv=day_cv, n_jobs=1)
        s = scores(yv, yp)
        s.update(model=name, features=fs_name, n_feats=len(cols),
                 fold_f1=per_fold_f1(yv, yp), sec=round(time.time() - t0, 1))
        results.append(s)
        preds[(name, fs_name)] = yp
        print(f"{fs_name:13s} {name:20s} acc={s['acc']:.3f} mF1={s['macro_f1']:.3f} "
              f"folds={np.round(s['fold_f1'], 3)}", flush=True)

# random split for comparison (shows leakage / optimistic score)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name in ("Logistic Regression", "Random Forest"):
    yp = cross_val_predict(models()[name], df[SENS].values, yv, cv=skf)
    s = scores(yv, yp); s.update(model=name + " [random 5-fold]", features="raw16", n_feats=16,
                                 fold_f1=[], sec=0)
    results.append(s)
    print("random", name, round(s["macro_f1"], 3))

# sensor-group removal preview (Random Forest, raw+eng)
base = FEATS["raw+eng"]
drop = {"no light": lambda c: "ight" in c, "no sound": lambda c: "ound" in c,
        "no PIR": lambda c: "PIR" in c or "pir" in c, "no CO2": lambda c: "CO2" in c or "co2" in c,
        "no temp": lambda c: "emp" in c}
abl = []
for nm, f in drop.items():
    cols = [c for c in base if not f(c)]
    yp = cross_val_predict(models()["Random Forest"], df[cols].values, yv, cv=day_cv)
    s = scores(yv, yp); s.update(set=nm, n_feats=len(cols), fold_f1=per_fold_f1(yv, yp))
    abl.append(s); print("ablation", nm, round(s["macro_f1"], 3), round(s["false_empty_rate"], 3))
pd.DataFrame(abl).to_csv(OUT / "ablation.csv", index=False)
R["jan10_3p_pred_empty"] = int(((fold == 2) & (yv == 3) & (preds[("Random Forest", "raw+eng")] == 0)).sum())

res = pd.DataFrame(results)
res.to_csv(OUT / "results.csv", index=False)

# ------------------------------------------------------------------ 4. figures
# Fig 1: EDA (class balance, timeline, sensors by class)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw={"width_ratios": [0.8, 1.6, 1.6]})
cc = y.value_counts().sort_index()
ax[0].bar(cc.index.astype(str), cc.values, color=C4)
for i, v in enumerate(cc.values):
    ax[0].text(i, v + 120, f"{v/len(y)*100:.0f}%", ha="center", fontsize=7)
ax[0].set_title("(a) Classes", fontsize=8); ax[0].set_xlabel("Occupants"); ax[0].set_ylabel("Samples")
d1 = df[df["Date"] == "2017/12/22"]
a2 = ax[1]; a2.plot(d1.timestamp, d1.S5_CO2, color="#333", lw=0.9, label="CO2 (ppm)")
a2.set_ylabel("CO2 (ppm)")
a3 = a2.twinx(); a3.fill_between(d1.timestamp, d1.Room_Occupancy_Count, step="post", color="#f58518", alpha=0.35)
a3.set_ylabel("Occupants", color="#c05f00"); a3.set_yticks([0, 1, 2, 3]); a3.spines["top"].set_visible(False)
a2.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
a2.set_title("(b) 22 Dec: CO2 vs. occupants", fontsize=8)
a2.xaxis.set_major_locator(matplotlib.dates.HourLocator(interval=3))
for lab in a2.get_xticklabels(): lab.set_fontsize(7)
show = bycls.groupby(y).mean()
norm = (show - show.min()) / (show.max() - show.min())
for i, c in enumerate(["Temp", "Light", "Sound", "CO2", "PIR_any"]):
    ax[2].plot(range(4), norm[c].values, marker="o", ms=3, label=c.replace("_any", ""))
ax[2].set_xticks(range(4)); ax[2].set_xlabel("Occupants"); ax[2].set_ylabel("Mean (min-max scaled)")
ax[2].set_title("(c) Sensor means by class", fontsize=8); ax[2].legend(fontsize=6.5, frameon=False, ncol=2)
fig.tight_layout(); fig.savefig(OUT / "fig1_eda.png", dpi=220); plt.close(fig)

# Fig 2: correlation heatmap (spearman) + PCA preview (advanced option)
corr = df[SENS + ["Room_Occupancy_Count"]].corr(method="spearman")
Z = StandardScaler().fit_transform(df[SENS])
pca = PCA(n_components=2, random_state=42).fit(Z)
P = pca.transform(Z)
R["pca_var"] = pca.explained_variance_ratio_.round(3).tolist()
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.1, 1]})
im = ax[0].imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
lbl = [c.replace("Room_Occupancy_Count", "Occupancy").replace("_Slope", "_slp") for c in corr.columns]
ax[0].set_xticks(range(len(lbl))); ax[0].set_xticklabels(lbl, rotation=90, fontsize=5.5)
ax[0].set_yticks(range(len(lbl))); ax[0].set_yticklabels(lbl, fontsize=5.5)
fig.colorbar(im, ax=ax[0], fraction=0.046, pad=0.03).ax.tick_params(labelsize=6)
ax[0].set_title("(a) Spearman correlation", fontsize=8)
for k in [0, 1, 2, 3]:
    m = (yv == k)
    ax[1].scatter(P[m, 0], P[m, 1], s=2, alpha=0.4 if k == 0 else 0.7, color=C4[k], label=f"{k} people")
ax[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.0f}% variance)")
ax[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.0f}% variance)")
ax[1].set_title("(b) PCA of the 16 sensors (preview)", fontsize=8)
ax[1].legend(fontsize=6, markerscale=3, frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig2_corr_pca.png", dpi=220); plt.close(fig)

# Fig 4: confusion matrix of best day-CV model + RF feature importance
day = res[~res.model.str.contains("random")]
best = day.sort_values("macro_f1", ascending=False).iloc[0]
R["best"] = {"model": best.model, "features": best.features, "macro_f1": best.macro_f1}
cm = confusion_matrix(yv, preds[(best.model, best.features)], labels=[0, 1, 2, 3])
R["best_cm"] = cm.tolist()
rf = models()["Random Forest"].fit(df[FEATS["raw+eng"]], yv)
imp = pd.Series(rf.feature_importances_, index=FEATS["raw+eng"]).sort_values(ascending=False)
R["rf_importance_top"] = imp.head(10).round(3).to_dict()
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1, 1.35]})
cmn = cm / cm.sum(1, keepdims=True)
ax[0].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(4):
    for j in range(4):
        ax[0].text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=7,
                   color="white" if cmn[i, j] > 0.6 else "black")
ax[0].set_xticks(range(4)); ax[0].set_yticks(range(4))
ax[0].set_xlabel("Predicted"); ax[0].set_ylabel("True")
ax[0].set_title(f"(a) {best.model}, day-based CV", fontsize=8)
top = imp.head(10)[::-1]
ax[1].barh(top.index, top.values, color="#4c78a8")
ax[1].set_title("(b) Random Forest importance (top 10)", fontsize=8); ax[1].tick_params(labelsize=6.5)
fig.tight_layout(); fig.savefig(OUT / "fig4_results.png", dpi=220); plt.close(fig)

json.dump(R, open(OUT / "numbers.json", "w"), indent=1, default=str)
print(json.dumps({k: R[k] for k in ["best", "pca_var", "n_new_features", "n_segments",
                                    "fold_sizes", "iqr_outliers_occupied_share"]}, default=str))
