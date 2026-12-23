"""Live demo: load sensor readings -> preprocess -> predict -> show.

    python demo/demo.py                      # 22 December sample
    python demo/demo.py --day 10jan          # the difficult day
    python demo/demo.py --day 23dec --stream # print readings one by one
    python demo/demo.py --csv my_data.csv    # new data with the same columns

For the sample days the model used is the one that was NOT trained on that day.
Run run_all.py once first so that the saved model exists.
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import joblib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from data_processing import CLASSES, SENSOR_GROUPS, TARGET, add_features, load_data
from evaluation import FOLD_OF_DAY, present_macro_f1
from tuning import MODEL_DIR

SAMPLES = {"22dec": "2017-12-22.csv", "23dec": "2017-12-23.csv", "10jan": "2018-01-10.csv"}


def choose_model(bundle, df):
    """Fold model if the day was held out in that fold, otherwise the final model."""
    days = df["Date"].unique()
    folds = {FOLD_OF_DAY.get(d) for d in days}
    if len(folds) == 1 and None not in folds:
        k = folds.pop()
        return bundle["fold_models"][k], f"fold {k} model (never trained on {', '.join(days)})"
    if folds == {None}:
        return bundle["final_model"], "final model (trained on all 7 recorded days; this day is new)"
    raise SystemExit("The file mixes days from different folds; give one day at a time.")


def stream(df, pred, delay):
    print(f"\n{'time':>8}  {'light':>6} {'CO2':>5} {'PIR':>3}  {'predicted':>9}  {'true':>4}")
    previous = None
    for i, (row, p) in enumerate(zip(df.itertuples(), pred)):
        truth = getattr(row, TARGET, None)
        # show a line when the prediction changes, and every 20th reading
        if p != previous or i % 20 == 0:
            print(f"{row.Time:>8}  {row.light_mean:6.0f} {row.S5_CO2:5.0f} {int(row.pir_any):3d}"
                  f"  {p:9d}  {'' if truth is None else truth:>4}", flush=True)
            time.sleep(delay)
        previous = p


def picture(df, pred, title, out):
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    t = df["timestamp"]
    if TARGET in df:
        ax[0].step(t, df[TARGET], where="post", color="#333", label="true")
    ax[0].plot(t, pred, ".", color="#f58518", label="predicted")
    ax[0].set(yticks=CLASSES, ylabel="People", title=title)
    ax[0].legend(frameon=False)
    ax[1].plot(t, df["light_mean"], color="#4c78a8")
    ax[1].set_ylabel("Mean light (lux)")
    ax[2].plot(t, df["S5_CO2"], color="#54a24b")
    ax[2].set_ylabel("CO2 (ppm)")
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--day", choices=SAMPLES, default="22dec")
    parser.add_argument("--csv", help="another CSV with the same columns")
    parser.add_argument("--stream", action="store_true", help="print the readings over time")
    parser.add_argument("--delay", type=float, default=0.05, help="pause per printed line (s)")
    parser.add_argument("--no-show", action="store_true", help="save the picture only")
    args = parser.parse_args()

    model_file = MODEL_DIR / "occupancy_model.joblib"
    if not model_file.exists():
        raise SystemExit("No saved model. Run:  python run_all.py")
    bundle = joblib.load(model_file)

    path = Path(args.csv) if args.csv else HERE / "samples" / SAMPLES[args.day]
    print(f"1. Loading      {path.name}")
    raw = load_data(path)
    print(f"   {len(raw)} readings, {raw['Time'].iloc[0]} to {raw['Time'].iloc[-1]}")
    print("2. Preprocessing: timestamp, segments at gaps > 2 min, causal features")
    df = add_features(raw)
    model, which = choose_model(bundle, df)
    print(f"3. Predicting with {bundle['name']} ({bundle['setting']}), {which}")
    pred = model.predict(df[bundle["features"]].to_numpy())
    if args.stream:
        stream(df, pred, args.delay)

    print("\n4. Result")
    print("   predicted samples per class:", {c: int((pred == c).sum()) for c in CLASSES})
    if TARGET in df:
        y = df[TARGET].to_numpy()
        print(f"   accuracy {np.mean(pred == y):.3f}, macro-F1 {present_macro_f1(y, pred):.3f}")
        print(f"   people present but predicted empty: {int(((y > 0) & (pred == 0)).sum())}")

    importance = getattr(model, "feature_importances_", None)
    if importance is not None:
        share = {g: sum(v for f, v in zip(bundle["features"], importance) if belongs(f))
                 for g, belongs in SENSOR_GROUPS.items()}
        print("5. What the model relies on (share of impurity importance):")
        for group, value in sorted(share.items(), key=lambda kv: -kv[1]):
            print(f"   {group:12s} {100 * value:5.1f}%  {'#' * int(40 * value)}")

    out = HERE / "demo_output.png"
    picture(df, pred, f"{path.stem}: {bundle['name']}", out)
    print("\nPicture saved to demo/demo_output.png")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
