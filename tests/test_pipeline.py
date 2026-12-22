"""Checks for the two things that would silently inflate results: leakage."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_processing import ENGINEERED, add_features, load_data, segment_ids
from evaluation import FOLD_OF_DAY, day_splits


def test_features_use_only_past_readings():
    """Features of the first n rows must not change when later rows are added."""
    raw = load_data()
    full = add_features(raw)
    for n in (1, 50, 1500, 5000):
        part = add_features(raw.iloc[:n])
        pd.testing.assert_frame_equal(part[ENGINEERED], full[ENGINEERED].iloc[:n], check_dtype=False)


def test_windows_do_not_cross_time_gaps():
    df = add_features(load_data())
    first = df.groupby(segment_ids(df)).head(1)
    assert np.allclose(first["light_lag1"], first["light_mean"])
    assert np.allclose(first["co2_diff10"], 0)


def test_no_day_is_in_train_and_test():
    df = load_data()
    assert set(df["Date"]) == set(FOLD_OF_DAY)
    for train, test in day_splits(df):
        assert not set(df["Date"].iloc[train]) & set(df["Date"].iloc[test])
    assert sum(len(test) for _, test in day_splits(df)) == len(df)
