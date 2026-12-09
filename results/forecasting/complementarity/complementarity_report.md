# ETTh1 Expert Complementarity — Validation Only

## Scope

- Archived checkpoint seed: 2026 (kept as historical metadata). New configs use seed 42, with planned replicate seeds 43 and 44.
- Dataset rows loaded: 0–11519. The test segment was not loaded or used.
- Validation windows: 2785; each forecast has 96 steps and 7 variables.
- State thresholds are medians computed from training input windows only and then applied to validation windows.
- Trend strength is the mean absolute OLS slope scaled by window length and within-window standard deviation; volatility is mean channel standard deviation; periodicity is mean absolute lag-24 ACF; drift is the mean absolute difference between first-24 and last-24 input means.
- Model checkpoints and prior test results were not modified.

## Validation performance

| Model | Best epoch | MSE | MAE | NMSE | NMAE |
|---|---:|---:|---:|---:|---:|
| DLinear | 30 | 8.1878 | 1.7198 | 0.6671 | 0.5407 |
| PatchTST | 7 | 8.3930 | 1.7733 | 0.7065 | 0.5565 |
| TCN | 13 | 12.4661 | 2.3057 | 1.0409 | 0.7142 |

## Window-level wins

| model | normalized_mse | raw_mse |
| --- | --- | --- |
| DLinear | 0.516 | 0.473 |
| PatchTST | 0.269 | 0.329 |
| TCN | 0.215 | 0.198 |

DLinear reached its 30-epoch limit with validation MSE still falling; the last-epoch change was -0.000160. Its current run is budget-limited, so a longer validation-only run should be considered before final model comparison.

## Best model by horizon band (validation NMSE)

| horizon_band | model | nmse |
| --- | --- | --- |
| 1-24 | DLinear | 0.3949 |
| 25-48 | DLinear | 0.6133 |
| 49-72 | DLinear | 0.7725 |
| 73-96 | DLinear | 0.8878 |

## Best model by variable (validation NMSE)

| variable | model | nmse |
| --- | --- | --- |
| HUFL | DLinear | 0.6415 |
| HULL | TCN | 0.7766 |
| LUFL | DLinear | 0.9174 |
| LULL | DLinear | 0.8251 |
| MUFL | PatchTST | 0.6396 |
| MULL | DLinear | 0.7540 |
| OT | DLinear | 0.1002 |

## Wins by individual horizon (validation NMSE)

| model | horizons_won |
| --- | --- |
| DLinear | 93 |
| PatchTST | 3 |
| TCN | 0 |

## Best model by training-defined state (validation NMSE)

| state_feature | regime | model | nmse | windows |
| --- | --- | --- | --- | --- |
| drift | high | DLinear | 0.6780 | 1851 |
| drift | low | DLinear | 0.6456 | 934 |
| periodicity_acf24 | high | DLinear | 0.6670 | 2023 |
| periodicity_acf24 | low | DLinear | 0.6673 | 762 |
| trend_strength | high | DLinear | 0.6426 | 1857 |
| trend_strength | low | DLinear | 0.7162 | 928 |
| volatility | high | DLinear | 0.7178 | 2348 |
| volatility | low | PatchTST | 0.3879 | 437 |

Mean pairwise normalized residual correlation: 0.7530.

Equal-weight fusion NMSE: 0.6541, a 1.95% reduction from best single expert DLinear (0.6671); equal-weight MAE is 1.7371 versus 1.7198.

The oracle rows in `fusion_comparison.csv` select a model using each validation window's labels. They are non-deployable reference bounds, not routing results.

This is exploratory evidence from one archived seed on one dataset. It does not establish stable expert complementarity; the seed-42/43/44 reruns remain future work. No DPRA or MOPSO mechanism was evaluated.
