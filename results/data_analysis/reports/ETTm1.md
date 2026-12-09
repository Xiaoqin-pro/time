# ETTm1 data profile

## Size and time

- Rows: 69,680; numeric variables: 7
- Time range: 2016-07-01 00:00:00 to 2018-06-26 19:45:00
- Median sampling interval: 15 minute(s); intervals differing from the median: 0

## Data quality

- Missing numeric values: 0
- Duplicate timestamps / rows: 0 / 0
- Potential outliers by 1.5×IQR: 26,755 (5.4853% of observed values); values are not removed.

## OT summary

- Mean / standard deviation: 13.321 / 8.5648
- Min / 25th percentile / median / 75th percentile / max: -4.221 / 6.964 / 11.396 / 18.079 / 46.007
- OT minimum value -4.221 occurs 1 time(s) in 1 separate run(s); first / last occurrence: 2016-12-07 06:15:00 / 2016-12-07 06:15:00. OT values outside its 1.5×IQR range: 1,894.
- Skewness / excess kurtosis: 0.96681 / 0.77105
- ADF statistic / p-value / selected lag: -6.8655 / 1.5633e-09 / 19; reject unit-root null at 5%: True

## Multivariate structure

- Correlation scope: all variables (7 variables).
- Mean absolute pairwise correlation: 0.2243; 95th percentile: 0.9307.
- Variables shown in distribution plots: HUFL, HULL, MUFL, MULL, LUFL, LULL, OT.

The 1.5×IQR count is a descriptive flag, not a claim that those observations are erroneous.
