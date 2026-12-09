# Six-Expert Forecasting Analysis

All results use seeds 42/43/44. Test MSE/MAE are averaged across seeds. Oracle gains are computed from per-horizon and per-variable test errors, not from element-level prediction arrays.

## Key findings

1. **iTransformer is the strongest general expert.** It has the best average within-dataset rank (1.71) and wins 5 of 7 datasets. Its strongest gains over DLinear are Traffic (+32.09%), Weather (+28.86%), and Electricity (+4.32%).
2. **Dataset-specific specialization matters.** DLinear remains best on ETTh2, while PatchTST is best on ETTm2. Both should stay in the candidate pool because they cover regimes where the general winner is not optimal.
3. **Complementarity is real but granular.** Mean horizon-oracle gain is 0.58% and mean variable-oracle gain is 1.37%. The strongest variable-level opportunity is ETTm2 (4.00%), and the strongest horizon-level opportunity is Electricity (1.10%).
4. **TimeMixer and SegRNN are optional specialists.** Neither wins an entire dataset, but TimeMixer owns 37.5% of ETTm1 horizons and SegRNN owns 17.7% of Weather horizons and 19.0% of Weather variables. Keep them only if the fusion framework can exploit horizon/variable-specific routing.
5. **TCN should leave the active pool.** It wins zero horizons and zero variables, is 176%-706% worse than DLinear on six datasets, and has mean seed CV 0.123. Its negative error-profile correlation reflects pathological errors rather than useful complementary signal.

## Suggested next experiments

- Run the admission analysis on prediction residuals: pairwise residual correlation, calibration/validation incremental R², and element-level oracle gain.
- Test a four-expert pool `{iTransformer, PatchTST, DLinear, TimeMixer}` against the six-expert pool under the same MOPSO search budget.
- Add a Weather-only SegRNN candidate experiment before globally retaining SegRNN.

## Model ranking

| model        |   average_rank |   wins |   mean_mse_cv |
|:-------------|---------------:|-------:|--------------:|
| iTransformer |         1.7143 |      5 |        0.0077 |
| PatchTST     |         2.4286 |      1 |        0.0080 |
| DLinear      |         3.2857 |      1 |        0.0002 |
| TimeMixer    |         3.5714 |      0 |        0.0055 |
| SegRNN       |         4.2857 |      0 |        0.0059 |
| TCN          |         5.7143 |      0 |        0.1230 |

## Best model per dataset

| dataset     | best_model   |   test_mse_mean |    test_mse_std |   test_mae_mean |
|:------------|:-------------|----------------:|----------------:|----------------:|
| ETTh1       | iTransformer |     8.19801     |     0.0167375   |       1.47462   |
| ETTh2       | DLinear      |    18.5624      |     0.000935908 |       2.74748   |
| ETTm1       | iTransformer |     6.53585     |     0.152282    |       1.28308   |
| ETTm2       | PatchTST     |    12.3019      |     0.0439849   |       2.08547   |
| Electricity | iTransformer |     5.34426e+06 | 61893.2         |     234.282     |
| Traffic     | iTransformer |     0.000895187 |     1.63279e-06 |       0.0147191 |
| Weather     | iTransformer |  2766.81        |    30.9926      |      15.194     |

## Horizon oracle

| dataset     | best_single_model   |   best_single_mse |   horizon_oracle_mse |   oracle_gain_pct |
|:------------|:--------------------|------------------:|---------------------:|------------------:|
| ETTh1       | iTransformer        |            8.1980 |               8.1756 |            0.2731 |
| ETTh2       | DLinear             |           18.5624 |              18.4850 |            0.4172 |
| ETTm1       | iTransformer        |            6.5359 |               6.4912 |            0.6827 |
| ETTm2       | PatchTST            |           12.3019 |              12.2785 |            0.1909 |
| Electricity | iTransformer        |      5344271.4501 |         5285240.6749 |            1.1046 |
| Traffic     | iTransformer        |            0.0009 |               0.0009 |            0.3090 |
| Weather     | iTransformer        |         2766.8056 |            2736.4634 |            1.0967 |

## Variable oracle

| dataset     | best_single_model   |   best_single_mse |   variable_oracle_mse |   oracle_gain_pct |
|:------------|:--------------------|------------------:|----------------------:|------------------:|
| ETTh1       | iTransformer        |            8.1980 |                8.1802 |            0.2174 |
| ETTh2       | DLinear             |           18.5624 |               18.0625 |            2.6932 |
| ETTm1       | iTransformer        |            6.5359 |                6.5110 |            0.3800 |
| ETTm2       | PatchTST            |           12.3019 |               11.8098 |            4.0003 |
| Electricity | iTransformer        |      5344270.8910 |          5340403.0891 |            0.0724 |
| Traffic     | iTransformer        |            0.0009 |                0.0009 |            1.8598 |
| Weather     | iTransformer        |         2766.8054 |             2757.3447 |            0.3419 |

## Horizon win share

| dataset     |   DLinear |   PatchTST |   TCN |   iTransformer |   TimeMixer |   SegRNN |
|:------------|----------:|-----------:|------:|---------------:|------------:|---------:|
| ETTh1       |       3.1 |        5.2 |   0.0 |           89.6 |         0.0 |      2.1 |
| ETTh2       |      65.6 |       27.1 |   0.0 |            7.3 |         0.0 |      0.0 |
| ETTm1       |       7.3 |        0.0 |   0.0 |           55.2 |        37.5 |      0.0 |
| ETTm2       |      19.8 |       76.0 |   0.0 |            3.1 |         1.0 |      0.0 |
| Electricity |      17.7 |       25.0 |   0.0 |           57.3 |         0.0 |      0.0 |
| Traffic     |       0.0 |       27.1 |   0.0 |           72.9 |         0.0 |      0.0 |
| Weather     |       1.0 |       31.2 |   0.0 |           45.8 |         4.2 |     17.7 |

## Variable win share

| dataset     |   DLinear |   PatchTST |   TCN |   iTransformer |   TimeMixer |   SegRNN |
|:------------|----------:|-----------:|------:|---------------:|------------:|---------:|
| ETTh1       |      57.1 |        0.0 |   0.0 |           28.6 |         0.0 |     14.3 |
| ETTh2       |      42.9 |       42.9 |   0.0 |            0.0 |        14.3 |      0.0 |
| ETTm1       |      28.6 |       14.3 |   0.0 |           42.9 |        14.3 |      0.0 |
| ETTm2       |      42.9 |       42.9 |   0.0 |           14.3 |         0.0 |      0.0 |
| Electricity |      11.5 |       21.5 |   0.6 |           65.1 |         0.6 |      0.6 |
| Traffic     |       0.1 |       33.1 |   5.6 |           56.4 |         0.3 |      4.5 |
| Weather     |       0.0 |        9.5 |   4.8 |           61.9 |         4.8 |     19.0 |

## Figures

![Normalized test MSE](normalized_test_mse.png)

![Average rank](average_rank.png)

![Oracle gains](oracle_gain_by_granularity.png)

![Horizon error-profile correlation](horizon_error_profile_correlation.png)
