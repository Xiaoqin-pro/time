"""Run the complete dataset/model/seed matrix sequentially and resume completed runs."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.evaluation.metrics import mse_mae
from experiments.forecasting.train_forecast import build_model


ROOT = Path(__file__).resolve().parents[2]
DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Traffic"]
MODELS = ["DLinear", "PatchTST", "TCN"]
LEGACY_ETTH1_CODE = "d7f5056"
CORE_FILES = [
    "config.json", "metrics.json", "validation_metrics.json", "training_log.csv",
    "validation_predictions.npz", "predictions.npz", "per_variable_metrics.csv", "per_horizon_metrics.csv",
]


def artifact_config_matches(expected, actual, seed):
    expected = {**expected, "seed": seed}
    keys = [
        "dataset", "model", "features", "target", "seq_len", "pred_len", "batch_size",
        "epochs", "patience", "learning_rate", "loss", "optimizer", "seed", "split",
        "shuffle_train_windows", "model_config", "moving_avg", "individual",
    ]
    return all(actual.get(key) == expected.get(key) for key in keys if key in expected)


def add_legacy_metrics(run_dir, expected_config, seed):
    val_path, test_path = run_dir / "validation_predictions.npz", run_dir / "predictions.npz"
    variables, horizons, records = [], [], []
    with np.load(val_path) as val, np.load(test_path) as test:
        train_std = val["train_std"]
        for split, data in [("validation", val), ("test", test)]:
            pred, true, times = data["y_pred"], data["y_true"], data["timestamps"]
            error = pred - true
            normalized = error / train_std[None, None, :]
            for i in range(len(pred)):
                records.append({
                    "split": split,
                    "window": i,
                    "forecast_start": times[i, 0],
                    "forecast_end": times[i, -1],
                    "mse": float(np.mean(error[i] ** 2)),
                    "mae": float(np.mean(np.abs(error[i]))),
                    "nmse": float(np.mean(normalized[i] ** 2)),
                    "nmae": float(np.mean(np.abs(normalized[i]))),
                })

            for channel, variable in enumerate(data["variables"].tolist()):
                mse, mae = mse_mae(pred[:, :, channel], true[:, :, channel])
                records_variable = {
                    "split": split,
                    "variable": variable,
                    "mse": mse,
                    "mae": mae,
                    "rmse": float(np.sqrt(mse)),
                    "nmse": mse / float(train_std[channel] ** 2),
                    "nmae": mae / float(train_std[channel]),
                }
                variables.append(records_variable)
            for horizon in range(pred.shape[1]):
                mse, mae = mse_mae(pred[:, horizon, :], true[:, horizon, :])
                horizons.append({
                    "split": split,
                    "horizon": horizon + 1,
                    "mse": mse,
                    "mae": mae,
                    "rmse": float(np.sqrt(mse)),
                    "nmse": float(np.mean(((pred[:, horizon, :] - true[:, horizon, :]) / train_std) ** 2)),
                    "nmae": float(np.mean(np.abs((pred[:, horizon, :] - true[:, horizon, :]) / train_std))),
                })

    pd.DataFrame(records).to_csv(run_dir / "window_metrics.csv", index=False)
    pd.DataFrame(variables).to_csv(run_dir / "per_variable_metrics.csv", index=False)
    pd.DataFrame(horizons).to_csv(run_dir / "per_horizon_metrics.csv", index=False)

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    model = build_model(config, 7)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    config["parameter_count"] = parameter_count
    config["source_code_commit"] = LEGACY_ETTH1_CODE
    config["source_config"] = str((ROOT / "configs" / "baselines" / f"etth1_{config['model'].lower()}.json").relative_to(ROOT))
    config["preprocessing"] = {"rule": "no dataset-specific correction"}
    config["reused_historical_run"] = True
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["parameter_count"] = parameter_count
    metrics["source_code_commit"] = LEGACY_ETTH1_CODE
    val_metrics_path = run_dir / "validation_metrics.json"
    val_metrics = json.loads(val_metrics_path.read_text(encoding="utf-8"))
    metrics["validation_inference_ms_per_window"] = val_metrics.get("inference_ms_per_window")
    metrics["test_inference_ms_per_window"] = None
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def complete_run(dataset, model, seed, config_path):
    run_name = f"{dataset}_{model}_seed{seed}"
    run_dir = ROOT / "results" / "forecasting" / run_name
    checkpoint = ROOT / "checkpoints" / f"{run_name}.pt"
    if not run_dir.is_dir() or not checkpoint.is_file():
        return False, run_dir
    if not all((run_dir / name).is_file() for name in CORE_FILES):
        return False, run_dir

    expected = json.loads(config_path.read_text(encoding="utf-8"))
    actual = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if not artifact_config_matches(expected, actual, seed):
        return False, run_dir

    with np.load(run_dir / "validation_predictions.npz") as z:
        if z["y_pred"].shape[1:] != (expected["pred_len"], z["variables"].size):
            return False, run_dir
    return True, run_dir


def main():
    seeds = json.loads((ROOT / "configs" / "random_seeds.json").read_text(encoding="utf-8"))["replicate_seeds"]
    config_dir = ROOT / "configs" / "baselines"
    summary_dir = ROOT / "results" / "forecasting" / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = summary_dir / "run_manifest.csv"
    failure_path = summary_dir / "run_failures.csv"
    rows, failures = [], []
    total = len(DATASETS) * len(MODELS) * len(seeds)
    job = 0
    print(f"Baseline matrix: {len(DATASETS)} datasets × {len(MODELS)} models × {len(seeds)} seeds = {total} runs")

    for dataset in DATASETS:
        for model in MODELS:
            config_path = config_dir / f"{dataset.lower()}_{model.lower()}.json"
            for seed in seeds:
                job += 1
                run_name = f"{dataset}_{model}_seed{seed}"
                complete, run_dir = complete_run(dataset, model, seed, config_path)
                if complete:
                    legacy = dataset == "ETTh1" and seed in [42, 43, 44]
                    if legacy:
                        add_legacy_metrics(run_dir, json.loads(config_path.read_text(encoding="utf-8")), seed)
                    row = {"dataset": dataset, "model": model, "seed": seed, "status": "reused",
                           "run_name": run_name, "config": str(config_path.relative_to(ROOT)),
                           "code_revision": LEGACY_ETTH1_CODE if legacy else "recorded-in-run-config",
                           "reuse_note": "settings and ETTh1 training path match the archived run" if legacy else "complete matching run"}
                    print(f"[{job}/{total}] Reused verified run: {run_name}", flush=True)
                else:
                    command = [sys.executable, "-u", "-m", "experiments.forecasting.train_forecast",
                               "--config", str(config_path.relative_to(ROOT)), "--seed", str(seed)]
                    log_path = ROOT / "logs" / f"{run_name}_console.log"
                    print(f"[{job}/{total}] Training {run_name}", flush=True)
                    try:
                        with log_path.open("w", encoding="utf-8") as log:
                            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                                       stderr=subprocess.STDOUT, text=True, bufsize=1)
                            for line in process.stdout:
                                print(line, end="", flush=True)
                                log.write(line)
                            return_code = process.wait()
                        if return_code == 0 and (run_dir / "metrics.json").is_file():
                            run_config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
                            row = {"dataset": dataset, "model": model, "seed": seed, "status": "trained",
                                   "run_name": run_name, "config": str(config_path.relative_to(ROOT)),
                                   "code_revision": run_config.get(
                                       "source_code_revision",
                                       run_config.get("source_code_commit", "unknown"),
                                   ),
                                   "reuse_note": ""}
                        else:
                            message = f"exit_code={return_code}; see {log_path.relative_to(ROOT)}"
                            failures.append({"dataset": dataset, "model": model, "seed": seed, "error": message})
                            row = {"dataset": dataset, "model": model, "seed": seed, "status": "failed",
                                   "run_name": run_name, "config": str(config_path.relative_to(ROOT)),
                                   "code_revision": "current", "reuse_note": ""}
                    except Exception as error:
                        failures.append({"dataset": dataset, "model": model, "seed": seed, "error": str(error)})
                        row = {"dataset": dataset, "model": model, "seed": seed, "status": "failed",
                               "run_name": run_name, "config": str(config_path.relative_to(ROOT)),
                               "code_revision": "current", "reuse_note": ""}
                rows.append(row)
                pd.DataFrame(rows).to_csv(manifest_path, index=False)
                pd.DataFrame(failures, columns=["dataset", "model", "seed", "error"]).to_csv(failure_path, index=False)

    failed = [row for row in rows if row["status"] == "failed"]
    print(f"Matrix finished: {len(rows) - len(failed)}/{total} completed, {len(failed)} failed.")
    from experiments.forecasting.summarize_baselines import main as summarize
    summarize()
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
