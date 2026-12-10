# Time Series MOPSO

Workspace for time-series forecasting models and MOPSO experiments.

## Project layout

- `dataset/`: downloaded benchmark CSVs; kept locally and excluded from Git because of their size.
- `src/`: shared data loading, preprocessing, training, and evaluation utilities.
- `src/forecasting_models/`: model implementations.
- `configs/`: dataset and training configurations.
- `experiments/`: experiment-specific run definitions.
- `scripts/`: reusable command-line helpers.
- `results/`: evaluation metrics and prediction outputs.
- `checkpoints/`: saved model weights (ignored by Git).
- `logs/`: training logs (ignored by Git).

See `dataset/README.md` for the local benchmark files and their sources.

## Dataset analysis

Install the analysis dependencies with `python -m pip install -r requirements.txt`, then run:

```powershell
python src/data_analysis/analyze_datasets.py
```

The default run analyzes all seven datasets and performs deeper analysis on ETTh1, ETTm1, and Weather. For Weather, deep temporal diagnostics use `T (degC)` because the raw `OT` series contains 50 `-9999` values in two separate runs; the raw values remain in the reports. Use `--stage summary` for the summary table or `--stage basic` for the seven-dataset overview, quality, distribution, correlation, and ADF outputs. Results are written to `results/data_analysis/`.

## ETTh1 DLinear baseline

Run the first forecasting baseline with:

```powershell
python -m experiments.forecasting.train_dlinear
```

Settings are in `configs/etth1_dlinear.json`. The run uses the official 12/4/4-month chronological split, fits normalization on the training period only, selects the checkpoint by validation MSE, then evaluates the test split once. Metrics, logs, and timestamped predictions are written to `results/forecasting/`; the best checkpoint is saved under `checkpoints/`.

Run the matching PatchTST and TCN baselines with:

```powershell
python -m experiments.forecasting.train_forecast --config configs/etth1_patchtst.json
python -m experiments.forecasting.train_forecast --config configs/etth1_tcn.json
```

The archived baseline outputs include seeds 42–46, while the current final analysis
uses seeds 42–44 from `configs/random_seeds.json`. Experiment A+ budgets are
DLinear 100 epochs/patience 10, PatchTST 30/8, and TCN 40/10. Existing results
retain the seed actually used in those completed runs. A+ separately uses seeds
42–44.

Run the validation-only complementarity analysis with:

```powershell
python -m experiments.forecasting.analyze_complementarity
```

It writes validation predictions and complementary-error analyses under `results/forecasting/complementarity/`; it does not load test rows.

Run the multi-seed Experiment A+ workflow with:

```powershell
python -m experiments.forecasting.run_a_plus_analysis
```

It trains seeds 42/43/44 using the per-model epoch budgets above, then writes validation-only robustness, Oracle-gap, fusion, causal-compensation, and block-bootstrap results to `results/forecasting/experiment_A_plus/`.

Run or resume the full seven-dataset baseline matrix with:

```powershell
python -m experiments.forecasting.run_all_baselines
```

The runner executes one GPU job at a time, reuses complete matching ETTh1 runs, records failures, and writes aggregate tables under `results/forecasting/summary/`. Weather is deduplicated by timestamp (keep first); `OT=-9999` is forward-filled only for historical inputs, and forecast windows containing those sentinel targets are excluded. Remaining irregular intervals are kept in timestamp order without resampling.

## Expert-pool expansion

The forecasting pool now includes compact in-repo implementations of two
additional experts:

- `iTransformer`: variables are embedded as tokens and attend to one another.
- `TimeMixer`: depthwise temporal convolutions over multiple pooled scales with
  learnable scale mixing.
- `SegRNN`: channel-shared segment GRU encoder with a recurrent segment decoder.

Both use the existing dataset loading, chronological splits, normalization,
metrics, prediction caches, and checkpoint format. The expansion stage covers
all seven datasets with seeds 42/43/44:

```powershell
python scripts/smoke_extension_models.py
python -m experiments.forecasting.run_expert_expansion --dry-run
python -m experiments.forecasting.run_expert_expansion --num-workers 4
```

Configurations are under `configs/baselines/{dataset}_{itransformer,timemixer}.json`.
The runner resumes completed runs and writes its manifest and planned job list
under `results/forecasting/extension_v1/`. Existing DLinear, PatchTST, and TCN
artifacts are not overwritten.

Run the six-expert comparison analysis with:

```powershell
python -m experiments.forecasting.analyze_six_experts
```

It writes mean/std rankings, horizon/variable oracle analysis, model-correlation
plots, and a readable report under `results/forecasting/six_expert_analysis/`.

## HARC-Horizon and horizon-partition search

`src/forecasting_framework/harc.py` implements HARC-Horizon and the delayed
feedback bank.  HARC uses validation windows for calibration and evaluates the
official test split once.  Raw prediction caches are excluded from Git because
they are several gigabytes; regenerate them from the saved checkpoints with
the two scripts under `scripts/` before running an evaluation.

Run the independent HARC evaluation with:

```powershell
python -m experiments.forecasting.run_harc_test --datasets ETTh1 ETTh2 ETTm1 ETTm2 Weather
```

The current five-dataset horizon-partition study is in
`results/forecasting/harc_partition/`.  It searches feedback partitions using
validation NMSE and CVaR only, then applies the selected policy to test:

```powershell
python -m experiments.forecasting.run_harc_partition `
  --datasets ETTh1 ETTh2 ETTm1 ETTm2 Weather --seeds 42 43 44
python -m experiments.forecasting.summarize_harc_partition
```

`OHEC` and the overlap-aware HAC experiment are available under
`src/forecasting_framework/ohec.py` and
`experiments/forecasting/run_ohec.py`.  The current experiments did not support
HAC as a main method; the negative-result summary is retained under
`results/forecasting/ohec/`.

The route decision and next HARC-HPS proposal are documented in
`implement-stage/harc_v1/ROUTE_DECISION_2026-12-09.md` and
`refine-logs/FINAL_PROPOSAL.md`.
