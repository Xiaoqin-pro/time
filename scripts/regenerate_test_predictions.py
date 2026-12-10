"""Generate independent test prediction caches from saved checkpoints."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.forecasting.train_forecast import (  # noqa: E402
    build_model,
    collect_predictions,
    load_dataset,
    split_rows,
)
from src.data_provider.ett import TimeSeriesWindowDataset  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather", "Electricity", "Traffic"]
MODELS = ["DLinear", "PatchTST", "TCN", "iTransformer", "TimeMixer", "SegRNN"]
SEEDS = [42, 43, 44]


def regenerate(dataset, model, seed, batch_size=None, skip_existing=False):
    run_name = f"{dataset}_{model}_seed{seed}"
    checkpoint_path = ROOT / "checkpoints" / f"{run_name}.pt"
    output_path = (
        ROOT / "results" / "forecasting" / run_name / "test_predictions.npz"
    )
    if skip_existing and output_path.is_file() and output_path.stat().st_size > 0:
        print(f"Skipping existing {run_name}", flush=True)
        return
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    frame, values, _, columns, target_valid, _ = load_dataset(config)
    timestamps = frame["date"].to_numpy(dtype="datetime64[ns]")
    _, val_end, test_end = split_rows(
        config["dataset"], len(values), config["split"]
    )
    scaler_mean = np.asarray(checkpoint["scaler_mean"], dtype=np.float32)
    scaler_std = np.asarray(checkpoint["scaler_std"], dtype=np.float32)
    scaled = (values - scaler_mean) / scaler_std
    test_set = TimeSeriesWindowDataset(
        scaled,
        val_end - config["seq_len"],
        test_end,
        config["seq_len"],
        config["pred_len"],
        target_valid,
    )
    loader = DataLoader(
        test_set,
        batch_size=int(batch_size or config["batch_size"]),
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
    prediction = (
        prediction_scaled * scaler_std[None, None, :]
        + scaler_mean[None, None, :]
    )
    truth = truth_scaled * scaler_std[None, None, :] + scaler_mean[None, None, :]
    target_starts = (
        val_end
        - config["seq_len"]
        + test_set.window_starts
        + config["seq_len"]
    )
    target_times = timestamps[
        target_starts[:, None] + np.arange(config["pred_len"])[None, :]
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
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
        f"Regenerated test cache {run_name}: windows={len(test_set)} "
        f"shape={prediction.shape}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    for dataset in args.datasets:
        for model in args.models:
            for seed in args.seeds:
                regenerate(
                    dataset,
                    model,
                    seed,
                    batch_size=args.batch_size,
                    skip_existing=args.skip_existing,
                )


if __name__ == "__main__":
    main()
