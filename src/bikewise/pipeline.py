"""Validation-only selection followed by one held-out chronological evaluation."""
from pathlib import Path
import html
import json
import platform
import sqlite3

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import load_hourly
from .features import build_features, temporal_split
from .evaluation import metrics, weekly_bootstrap


def candidates():
    return {
        "median": DummyRegressor(strategy="median"),
        "ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10)),
        "hist_gradient_15": HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=15,
            l2_regularization=5, early_stopping=False, random_state=42),
        "hist_gradient_31": HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=31,
            l2_regularization=5, early_stopping=False, random_state=42),
    }


def clipped(model, x):
    return np.maximum(model.predict(x), 0)


def run(data: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    raw, quality = load_hourly(data)
    frame = build_features(raw)
    train, val, test = temporal_split(frame)
    columns = [c for c in frame.columns if c != "target"]
    validation_scores = {}
    for name, model in candidates().items():
        model.fit(train[columns], train.target)
        validation_scores[name] = metrics(val.target, clipped(model, val[columns]))
    seasonal_val = val.lag_168.fillna(train.target.median()).to_numpy()
    validation_scores["seasonal_naive"] = metrics(val.target, seasonal_val)
    # Include the naive baseline in selection; never force a complex model to win.
    selected = min(validation_scores, key=lambda k: validation_scores[k]["mae"])
    cutoff = test.index.min() - pd.Timedelta(hours=24)
    development = frame.loc[frame.index < cutoff]
    fallback = float(development.target.median())
    seasonal = test.lag_168.fillna(fallback).to_numpy()
    if selected == "seasonal_naive":
        model = None
        predicted = seasonal
    else:
        model = candidates()[selected]
        model.fit(development[columns], development.target)
        predicted = clipped(model, test[columns])
    predictions = pd.DataFrame({"actual": test.target, "model": predicted,
        "seasonal_naive": seasonal, "median_baseline": fallback}, index=test.index)
    scores = {name: metrics(predictions.actual, predictions[name])
              for name in ["model", "seasonal_naive", "median_baseline"]}
    gain = 100 * (1 - scores["model"]["mae"] / scores["seasonal_naive"]["mae"])
    summary = {"dataset": quality, "task": "rolling fixed 24-hour-ahead demand prediction",
        "selected_on_validation_mae": selected, "validation": validation_scores,
        "test": scores, "test_mae_reduction_vs_seasonal_pct": gain,
        "paired_week_bootstrap": weekly_bootstrap(predictions), "features": columns,
        "splits": {name: {"rows": len(part), "start": str(part.index.min()), "end": str(part.index.max())}
                   for name, part in [("train", train), ("validation", val), ("test", test), ("final_fit", development)]},
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "pandas": pd.__version__, "numpy": np.__version__},
        "limitations": ["Historical 2011-2012 single-system benchmark, not current operations.",
            "Rolling forecasts can observe earlier holdout outcomes once older than 24h; not a frozen-origin multi-day forecast.",
            "Missing clock hours remain missing; they are not zero demand.",
            "Calendar-only covariates and lagged counts; future observed weather excluded.",
            "Calendar inputs assume holiday and working-day schedules known at origin.",
            "Bootstrap describes this test period; it is not a guarantee of future performance."]}
    (output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    predictions.to_csv(output / "predictions.csv", index_label="timestamp")
    joblib.dump({"estimator": model, "features": columns, "fallback": fallback,
                 "selected": selected, "horizon_hours": 24}, output / "model.joblib")

    # SQL-based error slices on held-out data; no claims of causal effects.
    slices = predictions.copy()
    slices["hour"] = slices.index.hour
    slices["weekday"] = slices.index.day_of_week
    slices["abs_error"] = abs(slices.actual - slices.model)
    with sqlite3.connect(output / "analysis.sqlite") as conn:
        slices.reset_index(names="timestamp").to_sql("predictions", conn, if_exists="replace", index=False)
        by_hour = pd.read_sql_query("SELECT hour, COUNT(*) AS observations, AVG(abs_error) AS mae, "
            "AVG(actual) AS mean_demand FROM predictions GROUP BY hour ORDER BY hour", conn)
        by_day = pd.read_sql_query("SELECT weekday, COUNT(*) AS observations, AVG(abs_error) AS mae "
            "FROM predictions GROUP BY weekday ORDER BY weekday", conn)
    by_hour.to_csv(output / "error_by_hour.csv", index=False)
    by_day.to_csv(output / "error_by_weekday.csv", index=False)

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(11, 4))
    predictions.iloc[:168][["actual", "model"]].plot(ax=ax, color=["#20334d", "#0b8b8b"])
    ax.set(title="First held-out week: fixed 24-hour-ahead predictions", ylabel="Hourly rentals", xlabel="Target hour")
    fig.tight_layout(); fig.savefig(output / "forecast.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(by_hour.hour, by_hour.mae, color="#0b8b8b")
    ax.set(title="Held-out error by target hour", xlabel="Hour", ylabel="Mean absolute error")
    fig.tight_layout(); fig.savefig(output / "error_by_hour.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4))
    eda = train.groupby(["hour", "workingday"]).target.mean().unstack()
    eda.plot(ax=ax)
    ax.set(title="Training-only demand profiles", xlabel="Hour", ylabel="Mean rentals")
    fig.tight_layout(); fig.savefig(output / "training_profiles.png", dpi=160); plt.close(fig)

    report = f"""# BikeWise evaluation report

Selected model: **{selected}**, chosen using validation MAE only.

| Test comparison | MAE | RMSE | WAPE |
| --- | ---: | ---: | ---: |
"""
    for name, values in scores.items():
        report += f"| {name} | {values['mae']:.2f} | {values['rmse']:.2f} | {values['wape']:.2%} |\n"
    report += f"\nTest MAE reduction against weekly seasonal naive: **{gain:.2f}%**.\n\n"
    report += "## Evaluation contract\n\nTraining ends before July 2012; validation covers July-September; test covers October-December. "
    report += "A 24-hour label-availability gap is applied at each boundary. Selection never uses test scores. "
    report += "The final selected estimator is refit on eligible pre-test observations.\n\n"
    report += "## Limitations\n\n" + "\n".join("- " + x for x in summary["limitations"])
    report += "\n\n![Forecast](forecast.png)\n\n![Hourly error](error_by_hour.png)\n\n![Training demand](training_profiles.png)\n"
    (output / "REPORT.md").write_text(report, encoding="utf-8")
    html_report = "<!doctype html><html lang='en'><meta charset='utf-8'><title>BikeWise evaluation</title>"
    html_report += "<style>body{font:16px system-ui;max-width:1000px;margin:40px auto;padding:0 20px;color:#20334d}img{width:100%}pre{white-space:pre-wrap;background:#eef4f8;padding:20px}</style>"
    html_report += "<h1>BikeWise evaluation</h1><pre>" + html.escape(report.split("![Forecast]")[0]) + "</pre>"
    html_report += "".join(f"<img alt='{name}' src='{name}.png'>" for name in ["forecast", "error_by_hour", "training_profiles"])
    (output / "report.html").write_text(html_report, encoding="utf-8")
    return summary
