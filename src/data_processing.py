"""Data loading, preprocessing and causal feature engineering for OccuSense."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "Occupancy_Estimation.csv"
PROCESSED_CSV = ROOT / "data" / "processed" / "occupancy_features.csv"
TARGET = "Room_Occupancy_Count"
CLASSES = [0, 1, 2, 3]
GAP_SECONDS = 120  # a longer pause starts a new recording segment

TEMP = [f"S{i}_Temp" for i in range(1, 5)]
LIGHT = [f"S{i}_Light" for i in range(1, 5)]
SOUND = [f"S{i}_Sound" for i in range(1, 5)]

ENGINEERED = [
    "temp_mean", "temp_range", "light_mean", "light_max", "light_std", "lights_on",
    "sound_mean", "sound_max", "pir_any", "sound_mean_roll5", "pir_roll5",
    "sound_mean_roll10", "pir_roll10", "light_mean_roll5", "co2_diff1", "co2_diff10",
    "temp_diff10", "light_lag1", "sound_lag1",
]

# sensor group -> test on a column name (raw and engineered)
SENSOR_GROUPS = {
    "light": lambda c: "ight" in c,
    "sound": lambda c: "ound" in c,
    "PIR": lambda c: "PIR" in c or "pir" in c,
    "CO2": lambda c: "CO2" in c or "co2" in c,
    "temperature": lambda c: "emp" in c,
}


def load_data(path=RAW_CSV):
    """Read the raw CSV, build a timestamp and sort by time."""
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%Y/%m/%d %H:%M:%S")
    return df.sort_values("timestamp").reset_index(drop=True)


def sensor_columns(df):
    """The 16 raw sensor columns."""
    return [c for c in df.columns if c.startswith("S") and c[1].isdigit()]


def segment_ids(df):
    """Label continuous recording segments."""
    return (df["timestamp"].diff().dt.total_seconds() > GAP_SECONDS).cumsum()


def add_features(df):
    """Add engineered features.

    Only current and past readings are used, and every rolling / lag window is
    computed inside one continuous segment, so nothing crosses a time gap.
    """
    d = df.copy()
    seg = segment_ids(d)
    d["temp_mean"] = d[TEMP].mean(axis=1)
    d["temp_range"] = d[TEMP].max(axis=1) - d[TEMP].min(axis=1)
    d["light_mean"] = d[LIGHT].mean(axis=1)
    d["light_max"] = d[LIGHT].max(axis=1)
    d["light_std"] = d[LIGHT].std(axis=1)
    d["lights_on"] = (d[LIGHT] > 100).sum(axis=1)  # desk lamps switched on
    d["sound_mean"] = d[SOUND].mean(axis=1)
    d["sound_max"] = d[SOUND].max(axis=1)
    d["pir_any"] = d[["S6_PIR", "S7_PIR"]].max(axis=1)
    g = d.groupby(seg)
    for w in (5, 10):  # about 2.5 and 5 minutes
        d[f"sound_mean_roll{w}"] = g["sound_mean"].transform(lambda s: s.rolling(w, 1).mean())
        d[f"pir_roll{w}"] = g["pir_any"].transform(lambda s: s.rolling(w, 1).mean())
    d["light_mean_roll5"] = g["light_mean"].transform(lambda s: s.rolling(5, 1).mean())
    d["co2_diff1"] = g["S5_CO2"].diff(1).fillna(0)
    d["co2_diff10"] = g["S5_CO2"].diff(10).fillna(0)
    d["temp_diff10"] = g["temp_mean"].diff(10).fillna(0)
    # first row of a segment has no past: fall back to its own current value
    d["light_lag1"] = g["light_mean"].shift(1).fillna(d["light_mean"])
    d["sound_lag1"] = g["sound_mean"].shift(1).fillna(d["sound_mean"])
    return d


def feature_sets(df):
    raw = sensor_columns(df)
    return {"raw16": raw, "raw+eng": raw + ENGINEERED}


def prepare(save=False):
    """Load the data and add all features. Returns (frame, feature sets)."""
    df = add_features(load_data())
    if save:
        PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(PROCESSED_CSV, index=False)
    return df, feature_sets(df)


if __name__ == "__main__":
    frame, sets = prepare(save=True)
    print(f"saved {PROCESSED_CSV.name}: {frame.shape}, "
          + ", ".join(f"{k}={len(v)}" for k, v in sets.items()))
