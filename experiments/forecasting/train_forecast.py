import argparse
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data_provider.ett import TimeSeriesWindowDataset
from src.evaluation.metrics import mse_mae
from src.forecasting_models.dlinear import DLinear
from src.forecasting_models.itransformer import iTransformer
from src.forecasting_models.patchtst import PatchTST
from src.forecasting_models.segrnn import SegRNN
from src.forecasting_models.tcn import TCN
from src.forecasting_models.timemixer import TimeMixer


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "etth1_dlinear.json"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_loss(model, loader, criterion, device):
    model.eval()
    loss_sum = 0.0
    sample_count = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            loss_sum += loss.item() * len(x)
            sample_count += len(x)
    return loss_sum / sample_count


def collect_predictions(model, loader, device):
    predictions, targets = [], []
    model.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for x, y in loader:
            predictions.append(model(x.to(device)).cpu().numpy())
            targets.append(y.numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return np.concatenate(predictions), np.concatenate(targets), elapsed


def window_metrics(prediction, target, train_std, timestamps, split):
    error = prediction - target
    normalized = error / train_std[None, None, :]
    rows = []
    for i in range(len(prediction)):
        rows.append({
            "split": split,
            "window": i,
            "forecast_start": timestamps[i, 0],
            "forecast_end": timestamps[i, -1],
            "mse": float(np.mean(error[i] ** 2)),
            "mae": float(np.mean(np.abs(error[i]))),
            "nmse": float(np.mean(normalized[i] ** 2)),
            "nmae": float(np.mean(np.abs(normalized[i]))),
        })
    return rows


def build_model(config, channels):
    if config["model"] == "DLinear":
        return DLinear(config["seq_len"], config["pred_len"], config["moving_avg"])
    if config["model"] == "PatchTST":
        return PatchTST(
            config["seq_len"], config["pred_len"], channels,
            **config["model_config"],
        )
    if config["model"] == "TCN":
        return TCN(
            channels, config["pred_len"],
            **config["model_config"],
        )
    if config["model"] == "iTransformer":
        return iTransformer(
            config["seq_len"], config["pred_len"], channels,
            **config["model_config"],
        )
    if config["model"] == "TimeMixer":
        return TimeMixer(
            config["seq_len"], config["pred_len"], channels,
            **config["model_config"],
        )
    if config["model"] == "SegRNN":
        return SegRNN(
            config["seq_len"], config["pred_len"], channels,
            **config["model_config"],
        )
    raise ValueError(f"Unknown model: {config['model']}")


def load_dataset(config):
    filename = config["dataset"].lower() if config["dataset"] in ["Weather", "Electricity", "Traffic"] else config["dataset"]
    path = ROOT / "dataset" / f"{filename}.csv"
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"])
    preprocessing = {"rule": "no dataset-specific correction"}
    target_valid = None

    if config["dataset"] == "Weather":
        duplicate_count = int(frame["date"].duplicated().sum())
        frame = frame.sort_values("date").drop_duplicates("date", keep="first").reset_index(drop=True)
        columns = frame.columns[1:].tolist()
        values = frame.iloc[:, 1:].to_numpy(dtype=np.float32, copy=True)
        scaler_values = values.copy()
        ot_index = columns.index("OT")
        sentinel = values[:, ot_index] == -9999
        target_valid = np.isfinite(values).all(axis=1) & ~sentinel
        scaler_values[sentinel, ot_index] = np.nan
        values[:, ot_index] = pd.Series(values[:, ot_index]).mask(sentinel).ffill().to_numpy()
        intervals = frame["date"].diff().dropna().dt.total_seconds()
        preprocessing = {
            "duplicate_timestamps_removed": duplicate_count,
            "OT_sentinel_rows": int(sentinel.sum()),
            "OT_input_fill": "causal forward-fill from previous valid observation",
            "forecast_targets": "exclude any window whose target horizon contains an OT sentinel",
            "timestamp_alignment": "sort by timestamp, keep first duplicate, retain remaining row order without resampling",
            "irregular_intervals_after_deduplication": int((intervals != intervals.median()).sum()),
        }
    else:
        columns = frame.columns[1:].tolist()
        values = frame.iloc[:, 1:].to_numpy(dtype=np.float32, copy=True)
        scaler_values = values.copy()

    assert values.shape == (len(frame), len(columns))
    assert np.isfinite(values).all()
    return frame, values, scaler_values, columns, target_valid, preprocessing


def split_rows(dataset, row_count, split_config):
    if dataset in ["ETTh1", "ETTh2"]:
        samples_per_month = split_config.get("hours_per_month", 30 * 24)
        train_end = split_config["train_months"] * samples_per_month
        val_end = (split_config["train_months"] + split_config["validation_months"]) * samples_per_month
        test_end = val_end + split_config["test_months"] * samples_per_month
    elif dataset in ["ETTm1", "ETTm2"]:
        samples_per_month = split_config.get("samples_per_month", 30 * 24 * 4)
        train_end = split_config["train_months"] * samples_per_month
        val_end = (split_config["train_months"] + split_config["validation_months"]) * samples_per_month
        test_end = val_end + split_config["test_months"] * samples_per_month
    else:
        train_end = int(row_count * split_config["train_ratio"])
        test_rows = int(row_count * split_config["test_ratio"])
        val_end = row_count - test_rows
        test_end = row_count
    assert 0 < train_end < val_end < test_end <= row_count
    return train_end, val_end, test_end


def run(config_path=DEFAULT_CONFIG, seed=None, batch_size=None, num_workers=None, amp=False):
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if seed is not None:
        config["seed"] = seed
    if batch_size is not None:
        config["batch_size"] = int(batch_size)
    if num_workers is not None:
        config["num_workers"] = int(num_workers)
    set_seed(config["seed"])

    device = torch.device(
        "cuda" if config["device"] == "auto" and torch.cuda.is_available()
        else "cpu" if config["device"] == "auto"
        else config["device"]
    )
    config["allow_tf32"] = bool(config.get("allow_tf32", True))
    config["cudnn_benchmark"] = bool(config.get("cudnn_benchmark", True))
    config["float32_matmul_precision"] = (
        "high" if config["allow_tf32"] else "highest"
    )
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = config["cudnn_benchmark"]
        torch.backends.cuda.matmul.allow_tf32 = config["allow_tf32"]
        torch.backends.cudnn.allow_tf32 = config["allow_tf32"]
        torch.set_float32_matmul_precision(config["float32_matmul_precision"])
    frame, values, scaler_values, columns, target_valid, preprocessing = load_dataset(config)
    timestamps = frame["date"].to_numpy(dtype="datetime64[ns]")
    train_end, val_end, test_end = split_rows(config["dataset"], len(values), config["split"])
    seq_len, pred_len = config["seq_len"], config["pred_len"]

    train_values = scaler_values[:train_end]
    scaler_mean = np.nanmean(train_values, axis=0)
    scaler_std = np.nanstd(train_values, axis=0)
    scaler_std[scaler_std == 0] = 1.0
    scaled = (values - scaler_mean) / scaler_std

    train_set = TimeSeriesWindowDataset(scaled, 0, train_end, seq_len, pred_len, target_valid)
    val_set = TimeSeriesWindowDataset(scaled, train_end - seq_len, val_end, seq_len, pred_len, target_valid)
    test_set = TimeSeriesWindowDataset(scaled, val_end - seq_len, test_end, seq_len, pred_len, target_valid)
    worker_count = int(config.get("num_workers", 0))
    loader_args = {"batch_size": config["batch_size"], "num_workers": worker_count,
                   "pin_memory": device.type == "cuda"}
    if worker_count > 0:
        loader_args["persistent_workers"] = True
    train_loader = DataLoader(train_set, shuffle=config["shuffle_train_windows"], **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    test_loader = DataLoader(test_set, shuffle=False, **loader_args)

    run_name = f"{config['dataset']}_{config['model']}_seed{config['seed']}"
    result_dir = ROOT / "results" / "forecasting" / run_name
    result_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = ROOT / "checkpoints" / f"{run_name}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    config["device_used"] = str(device)
    config["config_path"] = str(config_path.relative_to(ROOT))
    config["row_boundaries"] = {"train_end": train_end, "validation_end": val_end, "test_end": test_end}
    config["unused_rows_after_official_test_split"] = len(values) - test_end
    config["scaler_fit_rows"] = train_end
    config["preprocessing"] = preprocessing
    config["window_counts"] = {"train": len(train_set), "validation": len(val_set), "test": len(test_set)}
    if "save_test_predictions" not in config:
        config["save_test_predictions"] = config["model"] not in {
            "iTransformer",
            "TimeMixer",
            "SegRNN",
        }
    (result_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    model = build_model(config, len(columns)).to(device)
    config["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        config["source_code_commit"] = head
        config["source_code_dirty"] = bool(status)
        config["source_code_revision"] = head + ("-dirty" if status else "")
    except Exception:
        config["source_code_commit"] = "unknown"
        config["source_code_dirty"] = None
        config["source_code_revision"] = "unknown"
    config["source_config"] = str(config_path.relative_to(ROOT))
    (result_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    amp = bool(amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    config["amp"] = amp
    (result_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    history = []
    best_val = float("inf")
    best_epoch = 0
    stale_epochs = 0

    print(f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else device}")
    print(f"Windows: train={len(train_set)}, val={len(val_set)}, test={len(test_set)}")
    print("Epoch | train_mse | val_mse | seconds")

    for epoch in range(1, config["epochs"] + 1):
        start_time = time.time()
        model.train()
        train_loss_sum = 0.0
        train_samples = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                prediction = model(x)
                loss = criterion(prediction, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum += loss.item() * len(x)
            train_samples += len(x)

        train_loss = train_loss_sum / train_samples
        val_loss = evaluate_loss(model, val_loader, criterion, device)
        epoch_seconds = time.time() - start_time
        history.append({"epoch": epoch, "train_mse_scaled": train_loss, "val_mse_scaled": val_loss, "seconds": epoch_seconds})
        pd.DataFrame(history).to_csv(result_dir / "training_log.csv", index=False)
        print(f"{epoch:02d} | {train_loss:.6f} | {val_loss:.6f} | {epoch_seconds:.1f}", flush=True)

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            stale_epochs = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "scaler_mean": scaler_mean.tolist(),
                "scaler_std": scaler_std.tolist(),
                "config": config,
            }, checkpoint_path)
        else:
            stale_epochs += 1
            if stale_epochs >= config["patience"]:
                print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.")
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    parameter_count = config["parameter_count"]
    val_prediction_scaled, val_truth_scaled, val_seconds = collect_predictions(model, val_loader, device)
    val_prediction = val_prediction_scaled * scaler_std[None, None, :] + scaler_mean[None, None, :]
    val_truth = val_truth_scaled * scaler_std[None, None, :] + scaler_mean[None, None, :]
    val_mse, val_mae = mse_mae(val_prediction, val_truth)
    val_nmse = float(np.mean(((val_prediction - val_truth) / scaler_std[None, None, :]) ** 2))
    val_nmae = float(np.mean(np.abs((val_prediction - val_truth) / scaler_std[None, None, :])))
    val_start = train_end - seq_len
    val_target_starts = val_start + val_set.window_starts + seq_len
    val_target_times = timestamps[val_target_starts[:, None] + np.arange(pred_len)[None, :]]
    np.savez_compressed(
        result_dir / "validation_predictions.npz",
        y_true=val_truth,
        y_pred=val_prediction,
        timestamps=val_target_times,
        variables=np.asarray(columns),
        train_mean=scaler_mean,
        train_std=scaler_std,
        seed=np.asarray(config["seed"]),
    )
    validation_metrics = {
        "dataset": config["dataset"],
        "model": config["model"],
        "seed": config["seed"],
        "best_epoch": best_epoch,
        "validation_windows": len(val_set),
        "mse_original_scale": val_mse,
        "mae_original_scale": val_mae,
        "nmse": val_nmse,
        "nmae": val_nmae,
        "mse_scaled": float(np.mean((val_prediction_scaled - val_truth_scaled) ** 2)),
        "inference_ms_per_window": 1000 * val_seconds / len(val_set),
    }
    (result_dir / "validation_metrics.json").write_text(json.dumps(validation_metrics, indent=2), encoding="utf-8")

    prediction_scaled, truth_scaled, test_seconds = collect_predictions(model, test_loader, device)
    prediction = prediction_scaled * scaler_std[None, None, :] + scaler_mean[None, None, :]
    truth = truth_scaled * scaler_std[None, None, :] + scaler_mean[None, None, :]
    test_mse, test_mae = mse_mae(prediction, truth)

    test_start = val_end - seq_len
    test_target_starts = test_start + test_set.window_starts + seq_len
    test_target_times = timestamps[test_target_starts[:, None] + np.arange(pred_len)[None, :]]
    if config["save_test_predictions"]:
        np.savez_compressed(
            result_dir / "predictions.npz",
            y_true=truth,
            y_pred=prediction,
            timestamps=test_target_times,
            variables=np.asarray(columns),
            train_mean=scaler_mean,
            train_std=scaler_std,
            seed=np.asarray(config["seed"]),
        )

    window_rows = window_metrics(val_prediction, val_truth, scaler_std, val_target_times, "validation")
    window_rows += window_metrics(prediction, truth, scaler_std, test_target_times, "test")
    pd.DataFrame(window_rows).to_csv(result_dir / "window_metrics.csv", index=False)

    per_variable, per_horizon = [], []
    for split_name, pred, true in [("validation", val_prediction, val_truth), ("test", prediction, truth)]:
        for i, column in enumerate(columns):
            mse, mae = mse_mae(pred[:, :, i], true[:, :, i])
            per_variable.append({"split": split_name, "variable": column, "mse": mse, "mae": mae,
                                 "rmse": float(np.sqrt(mse)), "nmse": mse / float(scaler_std[i] ** 2),
                                 "nmae": mae / float(scaler_std[i])})
        for horizon in range(pred_len):
            mse, mae = mse_mae(pred[:, horizon, :], true[:, horizon, :])
            per_horizon.append({"split": split_name, "horizon": horizon + 1, "mse": mse, "mae": mae,
                                "rmse": float(np.sqrt(mse)),
                                "nmse": float(np.mean(((pred[:, horizon, :] - true[:, horizon, :]) / scaler_std) ** 2)),
                                "nmae": float(np.mean(np.abs((pred[:, horizon, :] - true[:, horizon, :]) / scaler_std)))})
    pd.DataFrame(per_variable).to_csv(result_dir / "per_variable_metrics.csv", index=False)
    pd.DataFrame(per_horizon).to_csv(result_dir / "per_horizon_metrics.csv", index=False)

    metrics = {
        "dataset": config["dataset"],
        "model": config["model"],
        "seed": config["seed"],
        "device": str(device),
        "device_used": config.get("device_used", str(device)),
        "batch_size": config["batch_size"],
        "amp": config.get("amp", False),
        "allow_tf32": config.get("allow_tf32"),
        "cudnn_benchmark": config.get("cudnn_benchmark"),
        "float32_matmul_precision": config.get("float32_matmul_precision"),
        "parameter_count": parameter_count,
        "source_code_commit": config["source_code_commit"],
        "source_code_dirty": config.get("source_code_dirty"),
        "source_code_revision": config.get("source_code_revision", "unknown"),
        "best_epoch": best_epoch,
        "epochs_trained": len(history),
        "best_validation_mse_scaled": best_val,
        "validation_mse_original_scale": val_mse,
        "validation_mae_original_scale": val_mae,
        "validation_nmse": val_nmse,
        "validation_nmae": val_nmae,
        "validation_inference_ms_per_window": 1000 * val_seconds / len(val_set),
        "test_mse_original_scale": test_mse,
        "test_mae_original_scale": test_mae,
        "test_inference_ms_per_window": 1000 * test_seconds / len(test_set),
        "test_windows": len(test_set),
        "test_targets": int(truth.shape[0] * truth.shape[1]),
        "test_predictions_saved": config["save_test_predictions"],
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
    }
    (result_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Test MSE: {test_mse:.6f} | Test MAE: {test_mae:.6f}")
    print(f"Saved results to {result_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train one forecasting model on ETTh1.")
    parser.add_argument("--config", default="configs/etth1_dlinear.json")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()
    run(args.config, args.seed, args.batch_size, args.num_workers, args.amp)


if __name__ == "__main__":
    main()
