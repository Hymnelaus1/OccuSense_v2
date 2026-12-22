"""Which sensors are needed? Remove one group, or keep only one group."""
from data_processing import SENSOR_GROUPS, TARGET, prepare
from evaluation import cross_predict, day_splits, fold_ids, save_table, scores
from models import default_models
from plotting import BLUE, ORANGE, plt, save


def main():
    df, sets = prepare()
    cols = sets["raw+eng"]
    y, fold, splits = df[TARGET].to_numpy(), fold_ids(df), day_splits(df)
    models = default_models()

    subsets = {"all sensors": cols}
    for group, belongs in SENSOR_GROUPS.items():
        subsets[f"without {group}"] = [c for c in cols if not belongs(c)]
        subsets[f"only {group}"] = [c for c in cols if belongs(c)]
    rows = []
    for name in ("Random Forest", "XGBoost"):
        for label, subset in subsets.items():
            yp = cross_predict(models[name], df[subset], y, splits)
            rows.append({"model": name, "sensors": label, "n_features": len(subset),
                         **scores(y, yp, fold)})
            print(f"{name:14s} {label:22s} mF1={rows[-1]['macro_f1']:.3f}", flush=True)
    table = save_table(rows, "ablation", "sensor_ablation.csv")

    # which model copes best when there is no light sensor at all?
    dark = subsets["without light"]
    rows = []
    for name, model in models.items():
        yp = cross_predict(model, df[dark], y, splits)
        rows.append({"model": name, **scores(y, yp, fold)})
    save_table(rows, "ablation", "no_light_all_models.csv")

    rf = table[table.model == "Random Forest"].set_index("sensors")
    groups = list(SENSOR_GROUPS)
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    x = range(len(groups))
    ax.bar([i - 0.2 for i in x], [rf.loc[f"without {g}", "macro_f1"] for g in groups], 0.4,
           label="without this sensor", color=BLUE)
    ax.bar([i + 0.2 for i in x], [rf.loc[f"only {g}", "macro_f1"] for g in groups], 0.4,
           label="only this sensor", color=ORANGE)
    ax.axhline(rf.loc["all sensors", "macro_f1"], ls="--", color="#444", lw=1, label="all sensors")
    ax.set_xticks(list(x), groups)
    ax.set(ylabel="Macro-F1 (day CV)", ylim=(0, 1.15), title="Random Forest sensor ablation")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    save(fig, "sensor_ablation")


if __name__ == "__main__":
    main()
