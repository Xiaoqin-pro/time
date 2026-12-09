# Build Note — Five-Expert Forecasting Pool Extension

| Rung | Feature | Acceptance check | Tier | Status |
|---|---|---|---|---|
| F0 | Model modules build and complete forward/backward smoke checks | `python scripts/smoke_extension_models.py` | MUST | ✅ |
| F1 | New experts are selectable through the shared model builder and configs | `python -m experiments.forecasting.run_expert_expansion --dry-run` | MUST | ✅ |
| F2 | One real ETTh1 run per new expert completes through the existing trainer | `python -m experiments.forecasting.run_expert_expansion --datasets ETTh1 --models iTransformer TimeMixer --seeds 42` | SHOULD | ✅ |

## Run record

- F0 — `python scripts/smoke_extension_models.py`; exit 0. Wrote `results/forecasting/extension_smoke/smoke.json`; both experts produced `[B,96,C]` outputs for 7/21/862 channels, with finite loss/gradient checks on the trainable small-channel cases.
- F1 — `python -m experiments.forecasting.run_expert_expansion --dry-run`; exit 0. Wrote `results/forecasting/extension_v1/planned_runs.csv` with 24 jobs.
- F2 — `python -m experiments.forecasting.run_expert_expansion --datasets ETTh1 --models iTransformer TimeMixer --seeds 42 --num-workers 4`; exit 0. Both runs completed and emitted the shared metrics/checkpoint artifacts. Test MSE: iTransformer `8.151546`; TimeMixer `8.584921`.
- Remote expansion — uploaded the four planned datasets and code to `/root/rivermind-data/expert_expansion` on the RTX 3090 host; smoke passed. Two independent queues are running with AMP: iTransformer (`extension_v1_itransformer`) and TimeMixer (`extension_v1_timemixer`).
- Full-pool expansion — added configurations for all seven datasets, added SegRNN, and split SegRNN into `extension_v1_segrnn_ett` and `extension_v1_segrnn_wide`. New experts save validation predictions but skip large test prediction caches by default.
- Final completion — 63/63 new-expert runs completed across iTransformer, TimeMixer, and SegRNN. Core files were copied to the local `results/forecasting/<run>/` directories; no prediction arrays or checkpoints were downloaded.

## Deferred

- Full 24-run execution after hardware/batch-size checks.
- Expert admission metrics: incremental R², residual correlation, and oracle gain.

## Blockers

## Assumption sweep

- Fresh reviewer returned `gaps`: four semantic undeclared decisions and one interface decision, plus two stale ledger rows.
- Fixed completion checking to require prediction caches and exact config/batch/AMP matching; source revisions now record dirty state; README and the Traffic PatchTST source config were reconciled.
- Added A-010 through A-015 and updated A-002/A-008.
- Review independence: `same-family`; acceptance status: `provisional`.
- Round 2 returned `gaps` with two semantic and two interface findings plus two stale rows. Reuse matching now includes source/device/precision metadata; manifests expose requested and effective batch/AMP; metrics and summaries carry source revision details; TF32=false no longer gets overwritten by the matmul precision call.
- Added A-016/A-017 and updated A-006/A-011. The round budget was exhausted after round 2; the final fixes are executor-verified.
