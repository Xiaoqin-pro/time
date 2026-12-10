# Research Proposal: HARC-HPS

## Problem Anchor

Multi-step forecasting receives labels progressively.  Current HARC-Horizon
already uses this feedback, but it fixes the 96-step horizon into four equal
groups.  The next problem is to choose a reliable, regularized feedback
partition that balances accuracy, tail risk, and policy complexity.

## Technical Gap

The four-group partition assumes expert reliability changes at the same
boundaries for every dataset.  Experiments show a weak but systematic gain
from changing the partition, while fixed statistical penalties and learned
expert masks do not transfer consistently.

## Method Thesis

Make the horizon partition itself a validation-frozen mixed variable:

```text
boundaries b_1 < ... < b_{K-1},
ridge strength alpha,
feedback forgetting factor rho.
```

For each group, HARC fits and updates only from targets whose full horizon is
already revealed.  A partition is admissible only if it is selected without
test feedback.

## Dominant Contribution

HARC-HPS: a horizon-partition search that reuses HARC-Horizon and exposes the
partition, ridge strength, and forgetting rate as a mixed optimization policy.

## Supporting Contribution

Use multi-objective search (MOPSO/NSGA-II/MOEA-D) over `(NMSE, CVaR90,
complexity)`, while retaining HARC-Horizon fixed-four as the fidelity anchor.

## Evidence So Far

- HARC-Horizon beats Equal Average on 6/7 datasets and Best Single on 7/7.
- Validation-selected horizon partitions improve fixed-four NMSE by
  0.153%-0.172% on average across five datasets, with 4/5 wins.
- The result is small, so nonuniform boundary search must be evaluated before
  claiming a major gain.
- OHEC and fixed HAC reliability weighting are rejected as main methods.

## Validation

1. Fixed-four HARC-Horizon.
2. Uniform partition search (completed).
3. Nonuniform boundary search on validation.
4. Pareto front over NMSE, CVaR90, and group complexity.
5. Test evaluation after validation selection only.
6. Ablate cross-horizon regularization and complexity penalty.

## Non-goals

- No new large trainable predictor.
- No Guarded Pruning revival.
- No CSCG-R or drift-memory stack.
- No test-set parameter tuning.

