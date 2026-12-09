# weather deeper time-series analysis

## Representative series

- Variable: `T (degC)`; median sampling interval: 10 minute(s).
- Daily / weekly periods: 144 / 1008 samples.
- STL uses a daily seasonal period (144 samples).

## Stationarity tests

- ADF (unit-root null): statistic -15.409, p-value 3.1449e-28, selected lag 20.
- KPSS (level-stationarity null): statistic 8.1786, p-value 0.01, lags 137.
- The tests use different null hypotheses; interpret them together with the plots and model residuals.
- KPSS table p-values are bounded; values at 0.01 or 0.10 are limits, not exact probabilities.

## Periodicity and variation

- ACF at daily / weekly lags: 0.8853 / 0.7237.
- Strongest periodogram peaks (hours): 24.00 h, 548.92 h, 487.93 h, 186.87 h, 250.93 h.
- Rolling mean and standard deviation plots are in `../overview/`.

