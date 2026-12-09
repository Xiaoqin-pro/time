# ETTh1 deeper time-series analysis

## Representative series

- Variable: `OT`; median sampling interval: 1 hour(s).
- Daily / weekly periods: 24 / 168 samples.
- STL uses a daily seasonal period (24 samples).

## Stationarity tests

- ADF (unit-root null): statistic -3.455, p-value 0.0092206, selected lag 20.
- KPSS (level-stationarity null): statistic 9.4621, p-value 0.01, lags 77.
- The tests use different null hypotheses; interpret them together with the plots and model residuals.
- KPSS table p-values are bounded; values at 0.01 or 0.10 are limits, not exact probabilities.

## Periodicity and variation

- ACF at daily / weekly lags: 0.9399 / 0.8563.
- Strongest periodogram peaks (hours): 23.99 h, 497.71 h, 272.19 h, 155.54 h, 348.40 h.
- Rolling mean and standard deviation plots are in `../overview/`.

