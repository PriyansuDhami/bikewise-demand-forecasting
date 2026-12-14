import numpy as np
import pandas as pd
import pytest
from bikewise.data import load_hourly
from bikewise.features import build_features, temporal_split
from bikewise.evaluation import metrics, weekly_bootstrap


def fixture_frame():
    idx = pd.date_range("2012-01-01", periods=24 * 30, freq="h")
    return pd.DataFrame({"cnt": np.arange(len(idx)), "holiday": 0, "workingday": 1}, index=idx)


def test_no_future_target_leakage():
    raw = fixture_frame()
    target = raw.index[500]
    before = build_features(raw).loc[target].drop("target")
    changed = raw.copy()
    changed.loc[changed.index > target - pd.Timedelta(hours=24), "cnt"] = 999999
    after = build_features(changed).loc[target].drop("target")
    pd.testing.assert_series_equal(before, after)


def test_lag_uses_clock_time_and_does_not_fill_missing_as_zero():
    raw = fixture_frame()
    target = raw.index[500]
    source = target - pd.Timedelta(hours=24)
    raw = raw.drop(source)
    features = build_features(raw)
    assert pd.isna(features.loc[target, "lag_24"])
    assert source not in features.index


def test_split_respects_label_availability():
    frame = build_features(fixture_frame())
    train, val, test = temporal_split(frame, "2012-01-15", "2012-01-23")
    assert train.index.max() < val.index.min() - pd.Timedelta(hours=24)
    assert val.index.max() < test.index.min() - pd.Timedelta(hours=24)
    assert not set(train.index) & set(test.index)


@pytest.mark.parametrize("bad_field,value", [("hr", 25), ("cnt", -1), ("holiday", 2)])
def test_invalid_source_data_is_rejected(tmp_path, bad_field, value):
    row = {"dteday": "2012-01-01", "hr": 0, "holiday": 0, "workingday": 1, "cnt": 1}
    row[bad_field] = value
    p = tmp_path / "bad.csv"
    pd.DataFrame([row]).to_csv(p, index=False)
    with pytest.raises(ValueError):
        load_hourly(p)


def test_duplicate_timestamp_rejected(tmp_path):
    row = {"dteday": "2012-01-01", "hr": 0, "holiday": 0, "workingday": 1, "cnt": 1}
    p = tmp_path / "duplicates.csv"
    pd.DataFrame([row, row]).to_csv(p, index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        load_hourly(p)


def test_metric_and_bootstrap_contract():
    assert metrics([0, 2], [0, 0])["mae"] == 1
    p = pd.DataFrame({"actual": [10.] * 336, "model": [10.] * 336,
        "seasonal_naive": [15.] * 336}, index=pd.date_range("2012-01-01", periods=336, freq="h"))
    result = weekly_bootstrap(p, repeats=50)
    assert result["ci95_low"] == result["ci95_high"] == 5
