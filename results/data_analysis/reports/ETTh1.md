# ETTh1 data profile

## Size and time

- Rows: 17,420; numeric variables: 7
- Time range: 2016-07-01 00:00:00 to 2018-06-26 19:00:00
- Median sampling interval: 1 hour(s); intervals differing from the median: 0

## Data quality

- Missing numeric values: 0
- Duplicate timestamps / rows: 0 / 0
- Potential outliers by 1.5×IQR: 6,704 (5.4978% of observed values); values are not removed.

## OT summary

- Mean / standard deviation: 13.325 / 8.5669
- Min / 25th percentile / median / 75th percentile / max: -4.08 / 6.964 / 11.396 / 18.079 / 46.007
- OT minimum value -4.08 occurs 1 time(s) in 1 separate run(s); first / last occurrence: 2016-12-07 05:00:00 / 2016-12-07 05:00:00. OT values outside its 1.5×IQR range: 471.
- Skewness / excess kurtosis: 0.96828 / 0.77832
- ADF statistic / p-value / selected lag: -3.455 / 0.0092206 / 20; reject unit-root null at 5%: True

## Multivariate structure

- Correlation scope: all variables (7 variables).
- Mean absolute pairwise correlation: 0.2221; 95th percentile: 0.9305.
- Variables shown in distribution plots: HUFL, HULL, MUFL, MULL, LUFL, LULL, OT.

The 1.5×IQR count is a descriptive flag, not a claim that those observations are erroneous.
