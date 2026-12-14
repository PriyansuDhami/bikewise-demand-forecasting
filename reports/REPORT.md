# BikeWise evaluation report

Selected model: **hist_gradient_15**, chosen using validation MAE only.

| Test comparison | MAE | RMSE | WAPE |
| --- | ---: | ---: | ---: |
| model | 60.75 | 93.18 | 27.71% |
| seasonal_naive | 72.04 | 119.59 | 32.86% |
| median_baseline | 158.55 | 216.58 | 72.33% |

Test MAE reduction against weekly seasonal naive: **15.67%**.

## Evaluation contract

Training ends before July 2012; validation covers July-September; test covers October-December. A 24-hour label-availability gap is applied at each boundary. Selection never uses test scores. The final selected estimator is refit on eligible pre-test observations.

## Limitations

- Historical 2011-2012 single-system benchmark, not current operations.
- Rolling forecasts can observe earlier holdout outcomes once older than 24h; not a frozen-origin multi-day forecast.
- Missing clock hours remain missing; they are not zero demand.
- Calendar-only covariates and lagged counts; future observed weather excluded.
- Calendar inputs assume holiday and working-day schedules known at origin.
- Bootstrap describes this test period; it is not a guarantee of future performance.

![Forecast](forecast.png)

![Hourly error](error_by_hour.png)

![Training demand](training_profiles.png)
