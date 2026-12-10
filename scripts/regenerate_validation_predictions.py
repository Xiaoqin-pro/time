"""Regenerate validation prediction caches from saved checkpoints without training."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.forecasting.train_forecast import (
    build_model,
    collect_predictions,
    load_dataset,
    split_rows,
)
from src.data_provider.ett import TimeSeriesWindowDataset


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Traffic"]
MODELS = ["DLinear", "PatchTST", "TCN"]
SEEDS = [42, 43, 44]


def regenerate(dataset, model, seed, skip_existing=False):
    run_name = f"{dataset}_{model}_seed{seed}"
    checkpoint_path = ROOT / "checkpoints" / f"{run_name}.pt"
    output_path = (
        ROOT / "results" / "forecasting" / run_name / "validation_predictions.npz"
    )
    if skip_existing and output_path.is_file() and output_path.stat().st_size > 0:
        print(f"Skipping existing {run_name}", flush=True)
        return
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    config["seed"] = seed
    frame, values, _, columns, target_valid, _ = load_dataset(config)
    timestamps = frame["date"].to_numpy(dtype="datetime64[ns]")
    train_end, val_end, _ = split_rows(
        config["dataset"], len(values), config["split"]
    )
    scaler_mean = np.asarray(checkpoint["scaler_mean"], dtype=np.float32)
    scaler_std = np.asarray(checkpoint["scaler_std"], dtype=np.float32)
    scaled = (values - scaler_mean) / scaler_std
    val_set = TimeSeriesWindowDataset(
        scaled,
        train_end - config["seq_len"],
        val_end,
        config["seq_len"],
        config["pred_len"],
        target_valid,
    )
    loader = DataLoader(
        val_set,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_instance = build_model(config, len(columns)).to(device)
    model_instance.load_state_dict(checkpoint["model_state_dict"])
    prediction_scaled, truth_scaled, _ = collect_predictions(
        model_instance, loader, device
    )
    prediction = prediction_scaled * scaler_std[None, None, :] + scaler_mean[None, None, :]
    truth = truth_scaled * scaler_std[None, None, :] + scaler_mean[None, None, :]
    target_starts = (
        train_end
        - config["seq_len"]
        + val_set.window_starts
        + config["seq_len"]
    )
    target_times = timestamps[
        target_starts[:, None] + np.arange(config["pred_len"])[None, :]
    ]
    output_dir = ROOT / "results" / "forecasting" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        y_true=truth,
        y_pred=prediction,
        timestamps=target_times,
        variables=np.asarray(columns),
        train_mean=scaler_mean,
        train_std=scaler_std,
        seed=np.asarray(seed),
    )
    print(
        f"Regenerated {run_name}: windows={len(val_set)} "
        f"shape={prediction.shape}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    for dataset in args.datasets:
        for model in args.models:
            for seed in args.seeds:
                regenerate(
                    dataset, model, seed, skip_existing=args.skip_existing
                )


if __name__ == "__main__":
    main()
