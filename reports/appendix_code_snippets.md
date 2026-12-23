# Appendix – Key code snippets

Short extracts of the most important parts of the OccuSense code. The full code is in `src/`; every number in the report is rebuilt from the raw file by `run_all.py`.

## A. Causal features inside continuous segments (`src/data_processing.py`)

A new segment starts wherever two readings are more than 2 minutes apart, so rolling and lag features never mix different days. Only current and past readings are used, so the same code can run on a live sensor stream (checked by `tests/test_pipeline.py`).

```python
def segment_ids(df):
    return (df["timestamp"].diff().dt.total_seconds() > GAP_SECONDS).cumsum()

def add_features(df):
    d = df.copy()
    seg = segment_ids(d)
    d["light_mean"] = d[LIGHT].mean(axis=1)
    d["lights_on"] = (d[LIGHT] > 100).sum(axis=1)      # desk lamps switched on
    d["pir_any"] = d[["S6_PIR", "S7_PIR"]].max(axis=1)
    g = d.groupby(seg)                                  # features stay inside a segment
    d["pir_roll10"] = g["pir_any"].transform(lambda s: s.rolling(10, 1).mean())
    d["co2_diff10"] = g["S5_CO2"].diff(10).fillna(0)    # CO2 change over 5 minutes
    d["light_lag1"] = g["light_mean"].shift(1).fillna(d["light_mean"])
    return d
```

## B. Day-based folds (`src/evaluation.py`)

Only 3 of the 7 days contain people, so each fold holds out one occupied day plus one or two empty days. Predictions of the three folds are pooled before the metrics are computed.

```python
FOLD_OF_DAY = {"2017/12/22": 0, "2017/12/24": 0, "2018/01/11": 0,
               "2017/12/23": 1, "2017/12/25": 1,
               "2018/01/10": 2, "2017/12/26": 2}

def day_splits(df):
    fold = df["Date"].map(FOLD_OF_DAY).to_numpy()
    return [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(3)]
```

## C. Error cost (`src/evaluation.py`)

A missed person (occupied room predicted empty, comfort loss) costs more than a false alarm (empty room predicted occupied, wasted energy). The cost is given per 1,000 readings.

```python
def error_cost(y_true, y_pred, missed=2.0, false_alarm=1.0):
    n_missed = ((y_true > 0) & (y_pred == 0)).sum()
    n_false = ((y_true == 0) & (y_pred > 0)).sum()
    return 1000.0 * (missed * n_missed + false_alarm * n_false) / len(y_true)
```

## D. Nested hyperparameter search (`src/tuning.py`)

The outer loop is the three day folds, used only for testing. Inside each outer training set, `GridSearchCV` leaves one remaining day group out at a time, so the test day is never seen during tuning.

```python
gs = GridSearchCV(model, PARAM_GRIDS[name], scoring=MACRO_F1_SCORER,
                  cv=LeaveOneGroupOut(), refit=True)
for k, (train, test) in enumerate(splits):          # outer folds
    gs.fit(X[train], y[train], groups=fold[train])  # inner search on training days only
    yp[test] = gs.predict(X[test])
```

## E. Leakage tests (`tests/test_pipeline.py`)

```python
def test_features_use_only_past_readings():
    raw = load_data()
    full = add_features(raw)
    for n in (1, 50, 1500, 5000):
        part = add_features(raw.iloc[:n])
        pd.testing.assert_frame_equal(part[ENGINEERED], full[ENGINEERED].iloc[:n], check_dtype=False)
```
