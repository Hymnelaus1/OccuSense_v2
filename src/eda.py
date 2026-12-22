"""Data exploration: statistics and figures."""
import json

import matplotlib.dates as mdates
import pandas as pd

from data_processing import LIGHT, SOUND, TARGET, TEMP, prepare, segment_ids, sensor_columns
from evaluation import RESULTS, save_table
from plotting import CLASS_COLORS, plt, save


def main():
    df, _ = prepare(save=True)
    y, sensors = df[TARGET], sensor_columns(df)
    out = RESULTS / "eda"
    out.mkdir(parents=True, exist_ok=True)

    q1, q3 = df[sensors].quantile(0.25), df[sensors].quantile(0.75)
    iqr = q3 - q1
    outlier = ((df[sensors] < q1 - 1.5 * iqr) | (df[sensors] > q3 + 1.5 * iqr)).any(axis=1)
    summary = {
        "rows": len(df), "sensor_features": len(sensors),
        "missing": int(df[sensors].isna().sum().sum()),
        "duplicate_rows": int(df[["Date", "Time"] + sensors].duplicated().sum()),
        "repeated_sensor_rows": int(df[sensors].duplicated().sum()),
        "segments": int(segment_ids(df).nunique()),
        "median_interval_s": float(df.timestamp.diff().dt.total_seconds().median()),
        "class_counts": {int(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "outlier_rows_pct": round(100 * float(outlier.mean()), 1),
        "outlier_pct_of_occupied": round(100 * float(outlier[y > 0].mean()), 1),
        "outlier_pct_of_empty": round(100 * float(outlier[y == 0].mean()), 1),
    }
    json.dump(summary, open(out / "summary.json", "w"), indent=1)

    days = pd.crosstab(df["Date"], y)
    days.to_csv(out / "samples_per_day.csv")
    df[sensors].describe().T[["mean", "std", "min", "max"]].round(2).to_csv(out / "sensor_stats.csv")

    by_class = pd.DataFrame({
        "Temperature (C)": df[TEMP].mean(axis=1), "Light (lux)": df[LIGHT].mean(axis=1),
        "Sound (V)": df[SOUND].mean(axis=1), "CO2 (ppm)": df["S5_CO2"],
        "PIR active": df["pir_any"],
    }).groupby(y).mean()
    by_class.round(3).to_csv(out / "mean_by_class.csv")

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    counts = y.value_counts().sort_index()
    ax[0].bar(counts.index.astype(str), counts.values, color=CLASS_COLORS)
    for i, v in enumerate(counts.values):
        ax[0].text(i, v + 80, f"{100 * v / len(y):.0f}%", ha="center", fontsize=8)
    ax[0].set(xlabel="Occupants", ylabel="Samples", title="Class balance")
    bottom = 0
    labels = [pd.Timestamp(d.replace("/", "-")).strftime("%d %b") for d in days.index]
    for k in days.columns:
        ax[1].bar(labels, days[k], bottom=bottom, color=CLASS_COLORS[k], label=str(k))
        bottom = bottom + days[k]
    ax[1].set(title="Samples per day")
    ax[1].tick_params(axis="x", rotation=45)
    ax[1].legend(title="People", frameon=False, fontsize=8)
    save(fig, "class_balance")

    day = df[df["Date"] == "2017/12/22"]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.plot(day.timestamp, day.S5_CO2, color="#333")
    ax.set_ylabel("CO2 (ppm)")
    twin = ax.twinx()
    twin.fill_between(day.timestamp, day[TARGET], step="post", color="#f58518", alpha=0.35)
    twin.set_yticks([0, 1, 2, 3])
    twin.set_ylabel("Occupants (shaded)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_title("22 December: CO2 reacts to people with a delay")
    save(fig, "co2_timeline")

    fig, axes = plt.subplots(2, 2, figsize=(5.6, 5.0))
    shown = [("light_mean", "Mean light (lux)"), ("sound_mean", "Mean sound (V)"),
             ("S5_CO2", "CO2 (ppm)"), ("temp_mean", "Mean temperature (C)")]
    for ax, (column, title) in zip(axes.flat, shown):
        boxes = ax.boxplot([df.loc[y == k, column] for k in range(4)], patch_artist=True,
                           flierprops={"markersize": 1.5})
        for box, color in zip(boxes["boxes"], CLASS_COLORS):
            box.set_facecolor(color)
        ax.set_xticks([1, 2, 3, 4], ["0", "1", "2", "3"])
        ax.set(title=title, xlabel="Occupants")
    save(fig, "sensors_by_class")

    corr = df[sensors + [TARGET]].corr(method="spearman")
    names = [c.replace(TARGET, "Occupancy") for c in corr.columns]
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Spearman correlation")
    save(fig, "correlation")
    ranked = corr[TARGET].drop(TARGET).sort_values(ascending=False)
    save_table(ranked.rename("spearman").rename_axis("sensor").reset_index(),
               "eda", "target_correlation.csv")
    print("eda done", summary)


if __name__ == "__main__":
    main()
