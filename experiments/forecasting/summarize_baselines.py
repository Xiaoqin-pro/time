"""Aggregate completed runs in the 7 × 3 × 5 forecasting baseline matrix."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "forecasting"
SUMMARY = RESULTS / "summary"
DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Traffic"]
MODELS = ["DLinear", "PatchTST", "TCN"]
SEEDS = json.loads((ROOT / "configs" / "random_seeds.json").read_text(encoding="utf-8"))["replicate_seeds"]


def add_mean_std(frame, group_columns, metric_columns):
    rows = []
    for keys, group in frame.groupby(group_columns, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_values = dict(zip(group_columns, keys))
        for summary_name, reducer in [("mean", "mean"), ("std", "std")]:
            row = {**key_values, "seed_summary": summary_name}
            for metric in metric_columns:
                row[metric] = getattr(group[metric], reducer)(ddof=1) if reducer == "std" else group[metric].mean()
            rows.append(row)
    return pd.concat([frame.assign(seed_summary="seed"), pd.DataFrame(rows)], ignore_index=True)


def main():
    SUMMARY.mkdir(parents=True, exist_ok=True)
    run_rows, variable_frames, horizon_frames, window_frames, inference_rows = [], [], [], [], []
    completed = set()

    for dataset in DATASETS:
        for model in MODELS:
            for seed in SEEDS:
                run_dir = RESULTS / f"{dataset}_{model}_seed{seed}"
                metrics_path = run_dir / "metrics.json"
                if not metrics_path.is_file():
                    continue
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                variables = pd.read_csv(run_dir / "per_variable_metrics.csv")
                validation_variables = variables[variables.split == "validation"]
                test_variables = variables[variables.split == "test"]
                validation_metrics = json.loads((run_dir / "validation_metrics.json").read_text(encoding="utf-8"))
                run_rows.append({
                    "dataset": dataset,
                    "model": model,
                    "seed": seed,
                    "best_epoch": metrics["best_epoch"],
                    "epochs_trained": metrics["epochs_trained"],
                    "parameter_count": metrics["parameter_count"],
                    "val_mse": metrics["validation_mse_original_scale"],
                    "val_mae": metrics["validation_mae_original_scale"],
                    "val_nmse": metrics["validation_nmse"],
                    "val_nmae": metrics["validation_nmae"],
                    "test_mse": metrics["test_mse_original_scale"],
                    "test_mae": metrics["test_mae_original_scale"],
                    "test_nmse": test_variables.nmse.mean(),
                    "test_nmae": test_variables.nmae.mean(),
                    "val_inference_ms_per_window": validation_metrics.get("inference_ms_per_window"),
                    "test_inference_ms_per_window": metrics.get("test_inference_ms_per_window"),
                    "source_code_commit": metrics.get("source_code_commit", "historical"),
                    "source_code_dirty": metrics.get("source_code_dirty"),
                    "source_code_revision": metrics.get("source_code_revision", "historical"),
                    "batch_size": metrics.get("batch_size"),
                    "amp": metrics.get("amp"),
                    "allow_tf32": metrics.get("allow_tf32"),
                })
                variables.insert(0, "seed", seed)
                variables.insert(0, "model", model)
                variables.insert(0, "dataset", dataset)
                variable_frames.append(variables)
                horizons = pd.read_csv(run_dir / "per_horizon_metrics.csv")
                horizons.insert(0, "seed", seed)
                horizons.insert(0, "model", model)
                horizons.insert(0, "dataset", dataset)
                horizon_frames.append(horizons)
                windows = pd.read_csv(run_dir / "window_metrics.csv")
                windows.insert(0, "seed", seed)
                windows.insert(0, "model", model)
                windows.insert(0, "dataset", dataset)
                window_frames.append(windows)
                inference_rows.append({
                    "dataset": dataset,
                    "model": model,
                    "seed": seed,
                    "parameter_count": metrics["parameter_count"],
                    "val_inference_ms_per_window": validation_metrics.get("inference_ms_per_window"),
                    "test_inference_ms_per_window": metrics.get("test_inference_ms_per_window"),
                })
                completed.add((dataset, model, seed))

    all_baselines = pd.DataFrame(run_rows)
    all_baselines.to_csv(SUMMARY / "all_baselines.csv", index=False)
    metric_columns = [
        "best_epoch", "epochs_trained", "parameter_count", "val_mse", "val_mae", "val_nmse", "val_nmae",
        "test_mse", "test_mae", "test_nmse", "test_nmae", "val_inference_ms_per_window", "test_inference_ms_per_window",
    ]
    mean_std = add_mean_std(all_baselines, ["dataset", "model"], metric_columns)
    mean_std.to_csv(SUMMARY / "mean_std.csv", index=False)

    variable_metrics = pd.concat(variable_frames, ignore_index=True)
    variable_columns = ["count", "missing_values", "mean", "std", "min", "q25", "median", "q75", "max",
                        "skewness", "kurtosis", "potential_outliers_iqr", "potential_outlier_percent",
                        "mse", "mae", "rmse", "nmse", "nmae"]
    variable_summary = add_mean_std(variable_metrics, ["dataset", "model", "split", "variable"],
                                    [column for column in variable_columns if column in variable_metrics.columns])
    variable_summary.to_csv(SUMMARY / "variable_metrics.csv", index=False)

    horizon_metrics = pd.concat(horizon_frames, ignore_index=True)
    horizon_summary = add_mean_std(horizon_metrics, ["dataset", "model", "split", "horizon"],
                                   [column for column in ["mse", "mae", "rmse", "nmse", "nmae"] if column in horizon_metrics.columns])
    horizon_summary.to_csv(SUMMARY / "horizon_metrics.csv", index=False)
    pd.concat(window_frames, ignore_index=True).to_csv(SUMMARY / "window_metrics.csv", index=False)

    inference_cost = pd.concat([pd.DataFrame(inference_rows), add_mean_std(
        pd.DataFrame(inference_rows), ["dataset", "model"],
        ["parameter_count", "val_inference_ms_per_window", "test_inference_ms_per_window"]
    )], ignore_index=True)
    inference_cost.to_csv(SUMMARY / "inference_cost.csv", index=False)

    expected = len(DATASETS) * len(MODELS) * len(SEEDS)
    missing = [(d, m, s) for d in DATASETS for m in MODELS for s in SEEDS if (d, m, s) not in completed]
    lines = [
        "# Baseline experiment summary",
        "",
        f"Completed runs: {len(completed)}/{expected}.",
        "Test metrics below are final evaluations only; model and fusion choices use validation data.",
        "",
        "| Dataset | Model | Validation NMSE (mean ± std) | Test NMSE (mean ± std) | Test MSE (mean ± std) | Test MAE (mean ± std) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        for model in MODELS:
            group = all_baselines[(all_baselines.dataset == dataset) & (all_baselines.model == model)]
            if group.empty:
                lines.append(f"| {dataset} | {model} | pending | pending | pending | pending |")
                continue
            lines.append(
                f"| {dataset} | {model} | {group.val_nmse.mean():.4f} ± {group.val_nmse.std(ddof=1):.4f} | "
                f"{group.test_nmse.mean():.4f} ± {group.test_nmse.std(ddof=1):.4f} | "
                f"{group.test_mse.mean():.4f} ± {group.test_mse.std(ddof=1):.4f} | "
                f"{group.test_mae.mean():.4f} ± {group.test_mae.std(ddof=1):.4f} |"
            )
    if missing:
        lines.extend(["", "## Missing runs", ""])
        lines.extend(f"- {d} / {m} / seed {s}" for d, m, s in missing)
    (SUMMARY / "baseline_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Summarized {len(completed)}/{expected} baseline runs to {SUMMARY}")


if __name__ == "__main__":
    main()
