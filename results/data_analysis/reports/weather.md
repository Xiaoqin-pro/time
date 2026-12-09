# weather data profile

## Size and time

- Rows: 52,696; numeric variables: 21
- Time range: 2020-01-01 00:10:00 to 2021-01-01 00:00:00
- Median sampling interval: 10 minute(s); intervals differing from the median: 2

## Data quality

- Missing numeric values: 0
- Duplicate timestamps / rows: 1 / 1
- Potential outliers by 1.5×IQR: 38,562 (3.4847% of observed values); values are not removed.

## OT summary

- Mean / standard deviation: 417.8 / 321.57
- Min / 25th percentile / median / 75th percentile / max: -9999 / 415.5 / 423.2 / 437.1 / 524.2
- OT minimum value -9999 occurs 50 time(s) in 2 separate run(s); first / last occurrence: 2020-02-20 07:30:00 / 2020-08-08 17:00:00. OT values outside its 1.5×IQR range: 1,826.
- Skewness / excess kurtosis: -32.254 / 1041.9
- ADF statistic / p-value / selected lag: -31.886 / 0 (underflow) / 20; reject unit-root null at 5%: True

## Multivariate structure

- Correlation scope: all variables (21 variables).
- Mean absolute pairwise correlation: 0.2956; 95th percentile: 0.9706.
- Variables shown in distribution plots: p (mbar), T (degC), Tpot (K), Tdew (degC), rh (%), VPmax (mbar), VPact (mbar), VPdef (mbar), sh (g/kg), H2OC (mmol/mol), rho (g/m**3), wv (m/s), max. wv (m/s), wd (deg), rain (mm), raining (s), SWDR (W/m�), PAR (�mol/m�/s), max. PAR (�mol/m�/s), Tlog (degC), OT.

The 1.5×IQR count is a descriptive flag, not a claim that those observations are erroneous.
