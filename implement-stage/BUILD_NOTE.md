# Build Note — Unified Dataset Analysis

| Rung | Feature | Acceptance check | Tier | Status |
|---|---|---|---|---|
| F0 | Summary CSV from the real seven-file loader | `python src/data_analysis/analyze_datasets.py --stage summary` | MUST | ✅ |
| F1 | Basic reports, quality checks, overview/distribution/correlation plots, ADF summary | `python src/data_analysis/analyze_datasets.py --stage basic` | MUST | ✅ |
| F2 | Deeper ETTh1, ETTm1, and Weather stationarity, STL, ACF, rolling, and spectrum analysis | `python src/data_analysis/analyze_datasets.py --stage all` | MUST | ✅ |

## Run record

- F0 — `python src/data_analysis/analyze_datasets.py --stage summary`; exit 0. Wrote `results/data_analysis/dataset_summary.csv` with seven rows. Commit: `9ca7ad9`.
- F1 — `python src/data_analysis/analyze_datasets.py --stage basic`; exit 0. Wrote seven reports, 14 overview/rolling plots, seven distribution plots, seven correlation matrices/plots, seven ADF results, and statistics for all 1,232 variables.
- F2 — `python src/data_analysis/analyze_datasets.py`; exit 0. Wrote three deep reports, nine deep plots, three paired ADF/KPSS results, and deep periodicity metrics. Weather deep series is `T (degC)` because raw `OT` contains 50 -9999 values in two runs. KPSS emitted expected lookup-table boundary warnings; the reports note that p-values at 0.01/0.10 are bounds.

## Deferred

- Forecast-model evaluation and state-dependent prediction error analysis; these require trained models.

## Blockers

## Assumption sweep

- Round 1 returned `gaps` with 3 semantic findings. Added them as A-010 through A-012.
- Round 2 returned `clean` with 0 undeclared decisions and 0 stale rows.
- Review independence: `same-family`; acceptance status: `provisional`.
- Raw round 1 response: `implement-stage/SILENT_ASSUMPTION_SWEEP_R1.json`; latest response: `implement-stage/SILENT_ASSUMPTION_SWEEP.json`.
