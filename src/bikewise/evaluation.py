import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def metrics(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    return {"mae": float(mean_absolute_error(actual, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
            "wape": float(np.abs(actual - predicted).sum() / max(np.abs(actual).sum(), 1)),
            "r2": float(r2_score(actual, predicted))}


def weekly_bootstrap(predictions, repeats=1000, seed=42):
    """Paired week-block resampling of baseline minus model absolute error.

    This preserves within-block dependence. It does not capture all nonstationarity
    or training uncertainty and is descriptive for this single holdout period.
    """
    p = predictions.copy()
    p["gain"] = abs(p.actual - p.seasonal_naive) - abs(p.actual - p.model)
    p["block"] = ((p.index - p.index.min()).total_seconds() // (7 * 86400)).astype(int)
    sums = p.groupby("block").gain.agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(repeats, len(sums)))
    samples = sums["sum"].to_numpy()[idx].sum(axis=1) / sums["count"].to_numpy()[idx].sum(axis=1)
    return {"mean_mae_gain": float(p.gain.mean()), "ci95_low": float(np.quantile(samples, .025)),
            "ci95_high": float(np.quantile(samples, .975)), "blocks": len(sums), "resamples": repeats}
