# Assumption Ledger — Five-Expert Forecasting Pool Extension
<!-- ASK mode: never -->

| ID | Under-determined by the request | Chosen | Class | Source |
|----|--------------------------------|--------|-------|--------|
| A-001 | Exact official-code depth for the two new experts | Implement compact, architecture-faithful PyTorch modules in `src/forecasting_models/`; do not vendor the upstream repositories. | interface | default |
| A-002 | Data source, split, scaling, and leakage policy | Reuse `load_dataset`, `split_rows`, and the shared training/evaluation path. Model-specific RevIN is declared separately in A-010. | semantic | user |
| A-003 | Initial datasets and seeds | All seven datasets: `ETTh1`, `ETTh2`, `ETTm1`, `ETTm2`, `Weather`, `Electricity`, `Traffic`; seeds `42,43,44`. | semantic | user |
| A-004 | Output naming | Write new runs as `<dataset>_<model>_seed<seed>` alongside existing results; existing model names cannot collide. | interface | default |
| A-005 | Hyperparameters for new experts | iTransformer: 128-d variable tokens, 4 heads, 2 encoder layers. TimeMixer: scales 1/2/4, depthwise temporal convolution, multi-scale linear heads. | interface | default |
| A-006 | Batch sizes before hardware probing | RTX 3090 defaults: iTransformer 64 for ETT/Weather and 32 for Traffic; TimeMixer 128 for ETT/Weather and 64 for Traffic. The runner allows overrides. | interface | user |
| A-007 | Epoch budgets | 30 epochs and patience 8 for both new experts, matching PatchTST. | interface | default |
| A-008 | Mixed precision default | Disabled by default; runner exposes `--amp` for hardware-specific acceleration. The 3090 expansion queues explicitly enable AMP. | interface | user |
| A-009 | Meaning of “add model” | Model is integrated when it trains through the existing `train_forecast` pipeline and emits the same artifacts; predictive value is decided later by the admission analysis. | semantic | default |
| A-010 | Whether new experts apply instance normalization after the shared scaler | Both experts use per-window RevIN (`revin=true`), following their architecture families; the shared train-fitted scaler remains in the data pipeline. | semantic | sweep |
| A-011 | Precision behavior when AMP is false | CUDA runs enable and record `allow_tf32=true`, `cudnn_benchmark=true`, and float32 matmul precision `high` unless a config overrides them. | semantic | sweep |
| A-012 | What counts as a completed/reusable extension run | Require both prediction caches, all core metric artifacts, the checkpoint, and an exact match of model, split, batch size, AMP, and model config. | interface | sweep |
| A-013 | What code revision a result records | Record git HEAD plus `source_code_dirty` and `source_code_revision=<head>-dirty` when tracked files are modified, so an uncommitted implementation is not attributed to a clean commit. | semantic | sweep |
| A-014 | Scope of the shared 42/43/44 seed change | The current final analysis uses 42/43/44 globally; archived 45/46 results remain on disk but are excluded from the three-seed summary. | semantic | user |
| A-015 | Traffic PatchTST batch size in the source baseline config | Restore `16` to match the completed baseline run; constrained hardware may override at runtime, and the actual batch is stored in each run config. | semantic | user |
| A-016 | What determines reuse equivalence | Compare model, split, batch, effective AMP, model config, device, TF32/cuDNN settings, and source revision metadata. | interface | sweep |
| A-017 | What the matrix-level artifacts expose | Planned and executed manifests record batch/AMP overrides plus effective batch, effective AMP, precision settings, and source revision. | interface | sweep |
| A-018 | Whether a third new expert is in scope | Add `SegRNN` and run it on all seven datasets with seeds 42/43/44. | semantic | user |
| A-019 | SegRNN architecture depth | Implement channel-shared segment GRU encoder plus recurrent segment decoder with `seg_len=12`, `hidden_dim=64`, and RevIN. | interface | default |
| A-020 | Test prediction cache for new experts | New experts do not save the large test `predictions.npz` by default; test metrics and validation predictions remain. | interface | user |

## Notes

- **A-001** — The upstream iTransformer/TimeMixer implementations contain task-specific scripts and advanced variants. The compact modules preserve the essential inductive biases while fitting the repository's shared training interface.
- **A-006** — These are starting points, not tuned optima. The runner supports `--batch-size` so hardware probes can override them without editing configs.
- **A-010** — Reversing RevIN means setting `model_config.revin=false` in the new configs.
- **A-013** — This records observable source state without adding a hash or reproducibility framework.
- **A-016** — `source_code_revision` is `unknown` on exported hosts without `.git`; the manifest records that limitation.
- **A-019** — Weights are shared across variables so Electricity/Traffic remain tractable; this is a compact SegRNN implementation, not a vendored upstream file.
