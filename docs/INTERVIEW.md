# Interview walkthrough

**Pitch:** BikeWise compares simple and nonlinear approaches to predicting bike rentals one day ahead, emphasizing honest temporal validation over a random-split headline score.

**Why this is a forecasting task:** Each target has an explicit future timestamp and an origin 24h earlier. Features must respect information available at that origin.

**Why no random split:** Neighboring hours share patterns and historical inputs. A random split can mix future regimes into training and overstate generalization to later periods.

**Why not include registered/casual counts:** They sum to the target for that same hour. This is direct leakage.

**Why no observed weather:** At prediction time, next-day actual weather is unknown. A future version can include archived forecasts matched to issuance times.

**Why reindex time:** The data omits hours. Shifting 24 rows in an irregular series could access a different clock time. Reindexing aligns exact 24/48/168-hour offsets.

**Can holdout counts appear in later features:** Yes, only once they are at least 24h old, under the stated rolling evaluation. A frozen-origin multi-day prediction would require a different recursive/direct strategy.

**Why the median baseline:** It establishes a no-feature reference under absolute error. Weekly seasonal naive is a stronger reference for repeated calendar patterns.

**How selection works:** Validation MAE determines the candidate. The selected model is refitted on eligible pre-test data and the historical holdout is evaluated once.

**Explain the result:** MAE was 60.75 versus 72.04 for weekly seasonal naive: 15.67% lower on 2,168 observed test hours. This is a benchmark comparison, not a business revenue improvement.

**What next:** Add rolling-origin backtests across multiple seasons, test performance under missing lag patterns and incorporate forecast-time weather. Avoid selecting improvements based repeatedly on this same holdout.

**Your contribution:** Review and learn the generated code, reproduce the experiment and make changes you can explain. Do not claim unperformed independent experimentation or production deployment.
