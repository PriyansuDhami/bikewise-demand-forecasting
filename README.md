# BikeWise: 24-hour-ahead bike demand forecasting

A data science portfolio project that predicts hourly rental demand using only calendar inputs and observations available at least 24 hours before the target. It includes data validation, clock-aligned lag features, chronological evaluation, baseline comparisons, SQL error slices, uncertainty analysis and a generated report.

## Verified local result

The 14 December 2026 run selected a histogram gradient boosting regressor on validation MAE. On the untouched October-December 2012 holdout (2,168 observed hours):

| Predictor | MAE | RMSE | WAPE |
| --- | ---: | ---: | ---: |
| Selected gradient boosting | 60.75 | 93.18 | 27.71% |
| Previous week's same clock hour | 72.04 | 119.59 | 32.86% |
| Development-set median | 158.55 | 216.58 | 72.33% |

MAE improved **15.67% versus the weekly seasonal baseline** on this historical holdout. This is not a claim about current city operations, production impact or a causal intervention. Exact scores, date ranges, dataset hash and environment versions are in [metrics.json](reports/metrics.json).

![First held-out week](reports/forecast.png)

## Quick start

Requires Python 3.11+; Python 3.12 was used locally.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -e '.[dev]'
.\.venv\Scripts\python -m bikewise download
.\.venv\Scripts\python -m bikewise run
.\.venv\Scripts\python -m pytest -q
```

On Linux/macOS, use `.venv/bin/python` instead. The public dataset download requires internet access; tests use synthetic fixtures and do not. For the exact tested package versions, install `requirements.txt` before `pip install -e . --no-deps`. `pyproject.toml` expresses broader compatibility ranges, which are not all separately verified.

Open `reports/report.html` locally or read [the evaluation report](reports/REPORT.md). Reports include held-out predictions, hourly/weekday error summaries and training-only demand profiles. Regeneration also creates a local model artifact and SQLite analysis database, which are intentionally excluded from Git.

## Evaluation contract

- **Horizon:** rolling fixed 24 hours ahead, with the observation at target minus 24h available at forecast origin.
- **Features:** known calendar values, hour/weekday/month cycles, 24/48/168-hour demand lags and rolling summaries ending 24h before target.
- **Leakage exclusions:** no `casual`/`registered` target components, no current demand, no future observed weather.
- **Chronology:** training before July 2012, validation July-September, test October-December. Labels within 24h before validation/test boundaries are excluded from fitting/selection partitions.
- **Selection:** compare median, Ridge, two gradient-boosting configurations and weekly seasonal naive on validation MAE only. The baseline can win.
- **Final fit:** refit the selected estimator on eligible pre-test observations; evaluate the holdout once.
- **Missing hours:** reindex the clock before lagging; do not turn absent observations into zero demand. The actual CSV has 17,379 observed rows and 165 absent clock hours.
- **Uncertainty:** paired week-block bootstrap of baseline-minus-model absolute errors; see the model card for limitations.

Earlier held-out outcomes may become historical inputs after 24h, as they would in a rolling forecast. This is **not** a single frozen-origin forecast of an entire three-month period.

## Structure

```text
src/bikewise/data.py        Acquisition, hashes and schema checks
src/bikewise/features.py    Clock-aligned feature engineering and temporal splits
src/bikewise/evaluation.py  Metrics and paired block bootstrap
src/bikewise/pipeline.py    Selection, refit, reports and SQL analysis
src/bikewise/__main__.py    Download/run CLI
tests/test_contracts.py     Leakage, lag, split and input-validation contracts
reports/                   Reproducible evaluation outputs and charts
docs/                      Model card, interview notes and build plan
```

## Data source and attribution

Fanaee-T, H. (2013). **Bike Sharing [Dataset]**. UCI Machine Learning Repository. [DOI: 10.24432/C5W894](https://doi.org/10.24432/C5W894). [Dataset page](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset). Licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Only `hour.csv` is used. The downloader preserves the original CSV and records SHA-256 provenance. No raw dataset or user résumé/contact information is committed. Refer to UCI's dataset documentation for original collection details; the file is a historical benchmark.

## Validation and limits

Eight local tests passed. The full real-data training/report pipeline was executed locally. The included GitHub Actions workflow runs offline contract tests; a workflow file alone is not proof that a remote run succeeded. No public API or hosted inference deployment is claimed. Pickled joblib artifacts must only be loaded from trusted sources.

See [model card](docs/MODEL_CARD.md), [interview walkthrough](docs/INTERVIEW.md) and [three-day learning/build plan](docs/BUILD_PLAN.md).
