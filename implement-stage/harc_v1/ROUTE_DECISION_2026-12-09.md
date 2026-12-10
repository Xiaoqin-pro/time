# HARC route decision

## Decision

The main method remains **HARC-Horizon**. Guarded Pruning and CSCG-R are no
longer main contributions.

The next method direction is **HARC-HPS** (Horizon-Partition Search):
optimize how the 96 forecast steps are partitioned for delayed feedback.  This
is a real mixed-variable policy problem and can be extended by MOPSO.

## Confirmed experiments

All runs use three seeds (`42/43/44`).  Test data is not used to select model
parameters.

### HARC-Horizon, seven datasets

Relative NMSE gain over Equal Average:

| Dataset | Gain |
|---|---:|
| ETTh1 | +0.95% |
| ETTh2 | +1.42% |
| ETTm1 | -2.30% |
| ETTm2 | +5.54% |
| Electricity | +8.11% |
| Traffic | +8.58% |
| Weather | +0.86% |

HARC-Horizon wins six of seven datasets and all seven against Best Single.

### Horizon-partition search, five datasets

Gain relative to the fixed four-group HARC-Horizon, selected only on
validation:

| Method | Mean gain | Wins |
|---|---:|---:|
| HARC-Accuracy | +0.153% | 4/5 |
| HARC-Balanced | +0.172% | 4/5 |
| HARC-Risk | +0.164% | 3/5 |

The gain is small but systematic.  ETTm2 is neutral to slightly negative.
The result establishes that the feedback partition itself is a meaningful
policy variable, but uniform group-count search is not sufficient as the main
novelty.

### OHEC

OHEC-NoHAC and OHEC-HAC were evaluated on five datasets.  OHEC-Gated beats
HARC-Horizon on ETTh1 and ETTh2, but loses on ETTm1, ETTm2, and Weather.
The fixed HAC penalty is consistently harmful.  OHEC is therefore not a main
route; it remains a negative result and a reliability diagnostic.

## HARC-HPS formulation

For horizon group `g = [a_g, b_g)`, HARC uses only labels with

```text
target_end(tau, b_g) <= forecast_origin(t).
```

The partition is a mixed policy variable

```text
x = (boundaries, ridge_alpha, forgetting_factor).
```

Candidate partitions are frozen before test evaluation and selected on
validation by Pareto criteria over

```text
f1 = NMSE,
f2 = CVaR90,
f3 = group count / strategy complexity.
```

The next MOPSO stage should search nonuniform boundaries over a coarse horizon
grid, not merely repeat the already-computed uniform group-count sweep.

## Explicitly rejected

- Original Guarded Pruning: target leakage.
- Safe Guarded Pruning: only conditional and not stable enough.
- CSCG-R: failed to transfer to test.
- HARC-Full: reliability/drift branch regressed most datasets.
- Fixed OHEC-HAC: no consistent gain.

