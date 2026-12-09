# ETTm1 deeper time-series analysis

## Representative series

- Variable: `OT`; median sampling interval: 15 minute(s).
- Daily / weekly periods: 96 / 672 samples.
- STL uses a daily seasonal period (96 samples).

## Stationarity tests

- ADF (unit-root null): statistic -6.8655, p-value 1.5633e-09, selected lag 19.
- KPSS (level-stationarity null): statistic 19.056, p-value 0.01, lags 150.
- The tests use different null hypotheses; interpret them together with the plots and model residuals.
- KPSS table p-values are bounded; values at 0.01 or 0.10 are limits, not exact probabilities.

## Periodicity and variation

- ACF at daily / weekly lags: 0.9396 / 0.8558.
- Strongest periodogram peaks (hours): 23.99 h, 497.71 h, 272.19 h, 348.40 h, 155.54 h.
- Rolling mean and standard deviation plots are in `../overview/`.

