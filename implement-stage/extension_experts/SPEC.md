# Spec — Five-Expert Forecasting Pool Extension

- **Target:** Add compact in-repo `iTransformer` and `TimeMixer` experts to the existing forecasting pipeline.
- **Inputs:** Existing dataset loaders, chronological splits, scaling, training loop, and config schema.
- **Outputs:** Two model modules, eight baseline configs for `ETTh1`, `ETTm1`, `Weather`, and `Traffic`, a resumable 24-run experiment runner, and a smoke artifact at `results/forecasting/extension_smoke/smoke.json`.
- **Success command:** `python scripts/smoke_extension_models.py`; then `python -m experiments.forecasting.run_expert_expansion --dry-run` lists 24 jobs.
- **Base commit:** `62a9f3a5d13657215dbaee58fbedb46d5300af0a`.
- **Scope cuts:** Do not retrain or overwrite DLinear/PatchTST/TCN artifacts. Do not implement FEDformer, TimesNet, NLinear, MOPSO, expert admission scoring, or final paper analysis in this build.
