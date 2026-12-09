# ETTh1 Experiment A+ — validation analysis

## Protocol

- Seeds: 42, 43, 44. Archived seed-2026 results remain unchanged and are not included in these aggregates.
- Data: ETTh1 official chronological split, multivariate 96→96. This analyzer reads rows through the validation endpoint only; it does not read test rows or test metrics.
- Each model selects its checkpoint by validation MSE. Model-specific max epochs and patience are preserved in each run config.
- Static fusion weights are fit on the first half of validation windows, with a 96-window purge before second-half evaluation so calibration labels are already revealed.
- Selective compensation uses only completed historical validation windows. A 96-step window becomes eligible after all 96 labels have been observed; until then DLinear is used.
- Block bootstrap uses 96-window moving blocks and 500 resamples.

## Multiseed baseline

| Model | Mean MSE | Mean MAE | Mean NMSE | Mean NMAE | Mean best epoch |
|---|---:|---:|---:|---:|---:|
| DLinear | 8.1518 ± 0.0002 | 1.7133 ± 0.0000 | 0.6644 ± 0.0000 | 0.5386 ± 0.0000 | 100.0 ± 0.0 |
| PatchTST | 8.3999 ± 0.0164 | 1.7804 ± 0.0078 | 0.7073 ± 0.0031 | 0.5583 ± 0.0020 | 10.0 ± 2.6 |
| TCN | 12.4816 ± 0.4012 | 2.3130 ± 0.0266 | 1.0183 ± 0.0140 | 0.7096 ± 0.0088 | 18.3 ± 8.5 |

## Expert win rates

| Metric | Model | Mean rate |
|---|---|---:|
| nmse | DLinear | 0.531 |
| nmse | PatchTST | 0.254 |
| nmse | TCN | 0.215 |
| raw_mse | DLinear | 0.501 |
| raw_mse | PatchTST | 0.296 |
| raw_mse | TCN | 0.203 |

## Oracle compensation space

Mean all-expert oracle NMSE gain over DLinear: **12.42%**. This is an optimistic non-deployable bound because it selects using each window's labels.

## Best model by variable (mean validation NMSE)

| Variable | Model | NMSE |
|---|---|---:|
| HUFL | DLinear | 0.6382 |
| HULL | DLinear | 0.7817 |
| LUFL | DLinear | 0.9135 |
| LULL | DLinear | 0.8238 |
| MUFL | PatchTST | 0.6392 |
| MULL | DLinear | 0.7504 |
| OT | DLinear | 0.1000 |

## Expert error correlation

| Model pair | Normalized residual correlation | Window-NMSE correlation |
|---|---:|---:|
| DLinear–PatchTST | 0.971 | 0.989 |
| DLinear–TCN | 0.671 | 0.533 |
| PatchTST–TCN | 0.637 | 0.543 |

## Fusion and causal compensation

| Method | Evaluation subset | Mean NMSE | Mean NMAE | Mean P95 window NMSE | Mean helper call rate | Mean switches |
|---|---|---:|---:|---:|---:|---:|
| DLinear | full_validation | 0.6644 | 0.5386 | 1.8098 | 0.000 | 0.0 |
| equal_weight | full_validation | 0.6513 | 0.5437 | 1.8366 | 1.000 | 0.0 |
| causal_selective_compensation | full_validation | 0.6687 | 0.5451 | 1.8300 | 0.435 | 25.3 |
| DLinear_second_half | second_half | 0.6031 | 0.4899 | 1.6952 | 0.000 | 0.0 |
| static_weighted_first_half | second_half | 0.5724 | 0.4813 | 1.6139 | 1.000 | 0.0 |

The equal-weight mean NMSE is 0.6513; the causal selective strategy mean NMSE is 0.6687. Best single-model mean NMSE is 0.6644.
Static weights (0.78, 0.12, 0.10) scored NMSE 0.5724 on the second half, versus DLinear 0.6031 and equal weight 0.5366 on the same windows.

## Block-bootstrap uncertainty

| Comparison | Mean relative NMSE change | Per-seed 95% intervals |
|---|---:|---|
| equal_weight | 1.93% | 42: 2.01% [-6.60, 9.66]%; 43: 2.02% [-7.35, 10.28]%; 44: 1.75% [-7.03, 9.69]% |
| DLinear_plus_PatchTST_equal | -1.54% | 42: -1.28% [-2.93, 0.28]%; 43: -1.53% [-3.22, 0.02]%; 44: -1.81% [-3.43, -0.19]% |
| DLinear_plus_TCN_equal | -4.59% | 42: -4.87% [-20.94, 8.85]%; 43: -4.04% [-20.92, 9.88]%; 44: -4.86% [-21.76, 8.99]% |
| causal_selective_compensation | -0.64% | 42: -0.91% [-2.50, 0.48]%; 43: -0.46% [-1.99, 0.98]%; 44: -0.55% [-1.96, 0.60]% |
| equal_weight_second_half | 10.48% | 42: 9.97% [2.37, 14.94]%; 43: 10.69% [3.12, 15.92]%; 44: 10.77% [3.70, 15.58]% |
| static_weighted_first_half | 5.05% | 42: 4.97% [2.96, 6.55]%; 43: 5.11% [3.10, 6.57]%; 44: 5.07% [3.13, 6.61]% |
| static_vs_equal_second_half | -6.12% | 42: -5.61% [-10.40, 0.58]%; 43: -6.27% [-11.43, -0.07]%; 44: -6.47% [-11.17, -0.83]% |

## DLinear training budget

DLinear reached the 100-epoch cap in all seeds. Mean validation NMSE fell only 0.0000554 (0.0083%) over the final 10 epochs; the mean last-epoch change was -0.00000517. This is still a budget-capped run, but the remaining improvement is small enough to treat as a practical plateau for this exploratory comparison.

## Interpretation boundary

All model selection and compensation estimates here use validation data only. Test metrics saved by the training runner were not read by this analysis. Oracle is a reference bound, not a deployable method. This phase evaluates ETTh1 only; any claimed mechanism still needs more datasets and seeds.
