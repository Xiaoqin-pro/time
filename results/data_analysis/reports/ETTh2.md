# ETTh2 data profile

## Size and time

- Rows: 17,420; numeric variables: 7
- Time range: 2016-07-01 00:00:00 to 2018-06-26 19:00:00
- Median sampling interval: 1 hour(s); intervals differing from the median: 0

## Data quality

- Missing numeric values: 0
- Duplicate timestamps / rows: 0 / 0
- Potential outliers by 1.5×IQR: 2,581 (2.1166% of observed values); values are not removed.

## OT summary

- Mean / standard deviation: 26.609 / 11.888
- Min / 25th percentile / median / 75th percentile / max: -2.6465 / 16.469 / 26.577 / 35.586 / 58.877
- OT minimum value -2.6465 occurs 2 time(s) in 1 separate run(s); first / last occurrence: 2018-01-30 07:00:00 / 2018-01-30 08:00:00. OT values outside its 1.5×IQR range: 0.
- Skewness / excess kurtosis: 0.098932 / -0.81148
- ADF statistic / p-value / selected lag: -3.0142 / 0.03359 / 20; reject unit-root null at 5%: True

## Multivariate structure

- Correlation scope: all variables (7 variables).
- Mean absolute pairwise correlation: 0.3246; 95th percentile: 0.6704.
- Variables shown in distribution plots: HUFL, HULL, MUFL, MULL, LUFL, LULL, OT.

The 1.5×IQR count is a descriptive flag, not a claim that those observations are erroneous.
