"""Calendar covariates and exact clock-time lags available at target minus 24h."""
import numpy as np
import pandas as pd

HORIZON_HOURS = 24


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    grid = pd.date_range(raw.index.min(), raw.index.max(), freq="h")
    # Reindex BEFORE shifting: 24 rows in an irregular file need not mean 24 hours.
    demand = raw.cnt.reindex(grid)
    x = pd.DataFrame(index=grid)
    for name, values, period in [("hour", grid.hour, 24), ("weekday", grid.day_of_week, 7),
                                  ("month", grid.month - 1, 12)]:
        x[f"{name}_sin"] = np.sin(2 * np.pi * values / period)
        x[f"{name}_cos"] = np.cos(2 * np.pi * values / period)
    x["hour"] = grid.hour
    x["weekday"] = grid.day_of_week
    x["month"] = grid.month
    x["trend_days"] = (grid - grid.min()).total_seconds() / 86400
    x["holiday"] = raw.holiday.reindex(grid)
    x["workingday"] = raw.workingday.reindex(grid)
    for lag in [24, 48, 168]:
        x[f"lag_{lag}"] = demand.shift(lag)
    past = demand.shift(HORIZON_HOURS)
    x["past_24h_mean"] = past.rolling(24, min_periods=12).mean()
    x["past_week_mean"] = past.rolling(168, min_periods=84).mean()
    x["past_week_std"] = past.rolling(168, min_periods=84).std()
    # Observed weather is deliberately excluded: future weather is unknown at origin.
    x["target"] = demand
    # Missing observations are not silently relabelled zero-demand hours.
    return x.loc[x.target.notna() & (x.index >= grid.min() + pd.Timedelta(days=7))]


def temporal_split(frame, validation_start="2012-07-01", test_start="2012-10-01"):
    val = pd.Timestamp(validation_start)
    test = pd.Timestamp(test_start)
    if val >= test:
        raise ValueError("Validation must start before test")
    gap = pd.Timedelta(hours=HORIZON_HOURS)
    train = frame.loc[frame.index < val - gap]
    validation = frame.loc[(frame.index >= val) & (frame.index < test - gap)]
    holdout = frame.loc[frame.index >= test]
    if any(len(part) < 24 for part in (train, validation, holdout)):
        raise ValueError("Each chronological partition must have at least 24 observed hours")
    return train, validation, holdout
