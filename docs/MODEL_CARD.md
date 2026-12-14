# Model card

## Intended use

Educational forecasting benchmark and demonstration of temporal evaluation. Predict hourly aggregate bike rentals 24h ahead with a rolling origin. Not certified for fleet operations or transfer to another city.

## Data and availability

UCI Bike Sharing hourly file, 2011-2012. Target is `cnt`. Component counts `casual` and `registered` are excluded because they directly reveal the target. Observed target-time weather is excluded because no actual forecast feed exists here. Calendar fields are assumed known ahead. Lags use a complete hourly clock with missing observations kept missing.

The data has no explicit timezone/DST resolution in this pipeline. Timestamps are treated as the dataset's supplied naive clock. Missing-hour effects and the old collection period limit operational transfer.

## Training and evaluation

Candidate preprocessing is fitted on training data only. Ridge imputes medians and scales features in its pipeline. Histogram gradient boosting handles missing lag values natively. Early stopping is disabled to avoid implicit random validation. Model choice uses a separate chronological validation partition, with a label-availability gap; the test is not used for tuning.

The final fit uses all eligible pre-test development observations, including earlier boundary-gap observations once they are old enough to be available. Demand predictions are clipped to nonnegative values; this is a documented output rule, not rounded integer forecasting.

Metrics are MAE, RMSE, WAPE and R-squared, not classification accuracy. WAPE aggregates absolute error over total actual demand; it does not measure per-hour percentage error. The selected model may miss sharp peaks or disruptions. Hourly and weekday slices are diagnostic summaries, not causal effects or fairness certification.

## Uncertainty

The paired block bootstrap resamples contiguous seven-day blocks of holdout errors. The 14 blocks include a partial final block. It estimates descriptive variability in the average error difference for this period. It does not cover model-fitting uncertainty, all cross-block dependence, future regime shifts or uncertainty of an individual prediction. There are no prediction intervals in version 0.1.

## Reproducibility

`reports/metrics.json` contains split dates, file hash, candidate scores and environment versions. `requirements.txt` records the tested package snapshot. Small numerical differences may occur on other platforms. Raw data and binary artifacts are downloaded/generated rather than committed. Only load joblib artifacts created by a trusted local run.

## Extensions not yet implemented

Multiple rolling backtests, weather forecast feeds, station-level inventory constraints, calibration of prediction intervals, deployment monitoring and a public serving API.
