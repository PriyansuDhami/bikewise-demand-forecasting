# Three-day learning and build plan

The initial implementation and local evaluation were generated on 14 December 2026. The three days below are a realistic hands-on study and refinement plan, not fabricated past work or a promise to delay commits.

## Day 1: data contract and baseline

Download attributed data; inspect hashes, missing hours and target components. Explain target-time versus origin-time data. Reproduce data checks and tests. Implement a weekly seasonal naive predictor yourself.

Acceptance: explain why missing rows are not zeros and why `casual`/`registered` are excluded.

## Day 2: modeling and evaluation

Reproduce cyclic calendar features, lag alignment, validation selection and test metrics. Compare Ridge and gradient boosting without tuning against the test. Explain the 24h boundary gap and rolling horizon.

Acceptance: reproduce the report and defend every feature's availability.

## Day 3: analysis, documentation and publication

Inspect the largest errors, SQL slices, bootstrap limitations and model card. Run the test suite and clean installation checks. Review the Git diff for raw data, binary artifacts, local paths and secrets before pushing.

Acceptance: a reproducible repository with source, tests, attributed data acquisition, generated metrics/charts and an accurate résumé bullet. Optional enhancements require a new validation design rather than repeated test-set tuning.
