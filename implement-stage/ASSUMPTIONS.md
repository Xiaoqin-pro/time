# Assumption Ledger — Unified Dataset Analysis

ASK mode: never

| ID | Under-determined by the request | Chosen | Class | Source |
|---|---|---|---|---|
| A-001 | Which portion of each series to describe? | Use each complete CSV for descriptive analysis; do not use these results for model fitting or hyperparameter selection. | semantic | default |
| A-002 | Representative series for univariate plots/tests | Use `OT` for the cross-dataset overview and ADF summaries. Use `OT` for ETTh1/ETTm1 deep analysis and `T (degC)` for Weather deep analysis; the Weather `OT` series contains 50 values of -9999 in two runs, so it remains visible in raw summaries but would dominate the deeper seasonal diagnostics. | semantic | default |
| A-003 | Meaning of an outlier | Report values outside per-column 1.5×IQR bounds as potential outliers; never remove or change them. | semantic | default |
| A-004 | Correlations for wide datasets | Compute exact correlations for up to 30 variables; otherwise use 30 variables sampled evenly across variance ranks and label results as representative. | semantic | default |
| A-005 | Sampling cadence and seasonal periods | Infer cadence from the median timestamp difference; derive daily and weekly sample periods from that cadence. Use one week for rolling means and one day for rolling standard deviations. | semantic | default |
| A-006 | Stationarity tests and lags | Run ADF on `OT` for all datasets with max lag 20 and AIC selection. For deep stationarity results, run ADF and level KPSS on the same representative series: ETTh1/ETTm1 `OT`, Weather `T (degC)`; KPSS uses automatic lags. | semantic | default |
| A-007 | Output location | Write generated artifacts under `results/data_analysis/`. | interface | default |
| A-008 | Variables shown in distribution plots | Show all variables for datasets with up to 25 variables; otherwise show 8 variables spread evenly across variance ranks. Keep per-variable statistics for every variable. | semantic | default |
| A-009 | Deep seasonal diagnostics | Use additive STL with a daily period and ACF through the weekly lag. For the periodogram, linearly detrend the series and report the five strongest local peaks between two sample intervals and 30 days. | semantic | default |
| A-010 | Plot point density | Time-series, rolling-statistic, and STL plots use every `max(1, n // 5000)`-th observation for large files; numerical summaries and tests use the full series. | semantic | sweep |
| A-011 | ADF regression and decision threshold | Use a constant-only ADF regression (`regression='c'`) and report rejection at the 5% threshold. | semantic | sweep |
| A-012 | Correlation definition | Use contemporaneous Pearson correlations on the original, unscaled values. | semantic | sweep |
