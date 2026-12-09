# electricity data profile

## Size and time

- Rows: 26,304; numeric variables: 321
- Time range: 2016-07-01 02:00:00 to 2019-07-02 01:00:00
- Median sampling interval: 1 hour(s); intervals differing from the median: 0

## Data quality

- Missing numeric values: 0
- Duplicate timestamps / rows: 0 / 0
- Potential outliers by 1.5×IQR: 112,288 (1.3299% of observed values); values are not removed.

## OT summary

- Mean / standard deviation: 3335.9 / 552.75
- Min / 25th percentile / median / 75th percentile / max: 0 / 2920 / 3271 / 3632 / 6035
- OT minimum value 0 occurs 3 time(s) in 3 separate run(s); first / last occurrence: 2016-09-23 03:00:00 / 2018-09-28 03:00:00. OT values outside its 1.5×IQR range: 647.
- Skewness / excess kurtosis: 0.76758 / 0.76948
- ADF statistic / p-value / selected lag: -9.4742 / 4.03e-16 / 20; reject unit-root null at 5%: True

## Multivariate structure

- Correlation scope: representative variance-ranked subset (30 variables).
- Mean absolute pairwise correlation: 0.4844; 95th percentile: 0.8898.
- Variables shown in distribution plots: 121, 42, 238, 104, 58, 148, 159, 313.

The 1.5×IQR count is a descriptive flag, not a claim that those observations are erroneous.
