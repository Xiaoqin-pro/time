"""Run leakage-free delayed-feedback ensemble baselines.

The regular Online Error Weighting baseline in HARC V1 updates immediately
from the full 96-step target window.  That information is unavailable at the
next forecast origin.  This script uses the same delayed-feedback timing as
HARC-Horizon so the method comparison is fair.
"""

import argparse
from collections import deque
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.forecasting_framework.harc import (
    compute_metrics,
    detailed_metrics,
    select_base_model,
)
from src.forecasting_framework.prediction_cache import (
    audit_expert_caches,
    chronological_split,
    load_expert_caches,
)


ROOT = Path(__file__).resolve().parents[2]
METHODS = [
    "Best Single",
    "Equal Average",
    "Static Horizon Weighting",
    "Delayed Horizon Weighting",
    "Delayed Global Weighting",
]


def normalized_group_mse(cache, windows, start, end):
    prediction = cache.y_pred[windows, start:end]
    target = cache.y_true[windows, start:end]
    normalized_error = (
        prediction - target
    ) / cache.train_std[None, None, :]
    return float(np.mean(normalized_error ** 2))


def normalized_window_group_mse(cache, window, groups):
    prediction = cache.y_pred[window]
    target = cache.y_true[window]
    normalized_error = (
        prediction - target
    ) / cache.train_std[None, :]
    return np.array([
        np.mean(normalized_error[start:end] ** 2)
        for start, end in groups
    ])


def calibration_weights(caches, calibration_windows, groups):
    scores = np.empty((len(groups), len(caches)), dtype=np.float64)
    for group, (start, end) in enumerate(groups):
        scores[group] = [
            normalized_group_mse(cache, calibration_windows, start, end)
            for cache in caches.values()
        ]
    weights = 1.0 / (scores + 1e-12)
    weights /= weights.sum(axis=1, keepdims=True)
    return scores, weights


def combine_group(caches, window, start, end, weights):
    prediction = np.zeros_like(
        next(iter(caches.values())).y_pred[window, start:end]
    )
    for weight, cache in zip(weights, caches.values()):
        prediction += weight * cache.y_pred[window, start:end]
    return prediction


def delayed_weighting(
    caches,
    evaluation_start,
    groups,
    initial_scores,
    horizon_specific,
    forgetting,
):
    reference = next(iter(caches.values()))
    window_count, horizon, channels = reference.y_pred.shape
    prediction = np.empty(
        (window_count - evaluation_start, horizon, channels),
        dtype=np.float32,
    )
    model_count = len(caches)

    if horizon_specific:
        scores = initial_scores.copy()
        queues = [deque() for _ in groups]
    else:
        scores = np.mean(initial_scores, axis=0, keepdims=True)
        queues = [deque()]

    for out_index, window in enumerate(range(evaluation_start, window_count)):
        current_time = reference.timestamps[window, 0]

        # Only reveal outcomes whose complete horizon block is now observed.
        for bank_index in range(len(queues)):
            due = []
            while queues[bank_index] and queues[bank_index][0][0] < current_time:
                due.append(queues[bank_index].popleft()[1])
            if due:
                observed = np.mean(np.stack(due, axis=0), axis=0)
                scores[bank_index] = (
                    forgetting * scores[bank_index]
                    + (1.0 - forgetting) * observed
                )

        if horizon_specific:
            weights = 1.0 / (scores + 1e-12)
            weights /= weights.sum(axis=1, keepdims=True)
            for group, (start, end) in enumerate(groups):
                prediction[out_index, start:end] = combine_group(
                    caches, window, start, end, weights[group]
                )
        else:
            weights = 1.0 / (scores[0] + 1e-12)
            weights /= weights.sum()
            prediction[out_index] = combine_group(
                caches, window, 0, horizon, weights
            )

        # Schedule each observed block for use only after it is fully known.
        observed_by_group = np.stack([
            normalized_window_group_mse(cache, window, groups)
            for cache in caches.values()
        ])
        for group, (_, end) in enumerate(groups):
            observed_mse = observed_by_group[:, group]
            available_at = reference.timestamps[window, end - 1]
            bank_index = group if horizon_specific else 0
            queues[bank_index].append((available_at, observed_mse))

    return prediction


def run_dataset_seed(caches, config, dataset, seed):
    reference = next(iter(caches.values()))
    if config.get("calibration_window_count") is not None:
        calibration_end = int(config["calibration_window_count"])
        evaluation_start = int(
            config.get("evaluation_start", calibration_end)
        )
    else:
        calibration_end, evaluation_start = chronological_split(
            reference.timestamps, config["calibration_fraction"]
        )
    base_model, _ = select_base_model(caches, calibration_end)
    groups = [
        (int(start - 1), int(end))
        for start, end in config["horizon_groups"]
    ]
    calibration_windows = np.arange(calibration_end)
    calibration_scores, static_weights = calibration_weights(
        caches, calibration_windows, groups
    )
    target = reference.y_true[evaluation_start:]
    timestamps = reference.timestamps[evaluation_start:]
    horizon = reference.y_pred.shape[1]

    predictions = {}
    costs = {}
    started = time.perf_counter()
    predictions["Best Single"] = caches[base_model].y_pred[evaluation_start:].copy()
    costs["Best Single"] = (1, time.perf_counter() - started)

    started = time.perf_counter()
    predictions["Equal Average"] = np.mean(
        np.stack([cache.y_pred[evaluation_start:] for cache in caches.values()]),
        axis=0,
    )
    costs["Equal Average"] = (len(caches), time.perf_counter() - started)

    started = time.perf_counter()
    static_prediction = np.empty_like(target)
    for window_index, window in enumerate(range(evaluation_start, len(reference.y_true))):
        for group, (start, end) in enumerate(groups):
            static_prediction[window_index, start:end] = combine_group(
                caches, window, start, end, static_weights[group]
            )
    predictions["Static Horizon Weighting"] = static_prediction
    costs["Static Horizon Weighting"] = (len(caches), time.perf_counter() - started)

    started = time.perf_counter()
    predictions["Delayed Horizon Weighting"] = delayed_weighting(
        caches,
        evaluation_start,
        groups,
        calibration_scores,
        horizon_specific=True,
        forgetting=config.get("delayed_forgetting", 0.95),
    )
    costs["Delayed Horizon Weighting"] = (
        len(caches),
        time.perf_counter() - started,
    )

    started = time.perf_counter()
    predictions["Delayed Global Weighting"] = delayed_weighting(
        caches,
        evaluation_start,
        groups,
        calibration_scores,
        horizon_specific=False,
        forgetting=config.get("delayed_forgetting", 0.95),
    )
    costs["Delayed Global Weighting"] = (
        len(caches),
        time.perf_counter() - started,
    )

    method_rows = []
    horizon_rows = []
    temporal_rows = []
    for method in METHODS:
        metrics = compute_metrics(predictions[method], target, reference.train_std)
        method_rows.append({
            "dataset": dataset,
            "seed": seed,
            "method": method,
            "base_model": base_model,
            "calibration_windows": int(calibration_end),
            "evaluation_windows": int(len(target)),
            **{key: value for key, value in metrics.items() if key != "window_mse"},
            "expert_calls": costs[method][0],
            "runtime_seconds": costs[method][1],
        })
        horizon, temporal = detailed_metrics(
            predictions[method], target, timestamps
        )
        horizon_rows.extend(
            {"dataset": dataset, "seed": seed, "method": method, **row}
            for row in horizon
        )
        temporal_rows.extend(
            {"dataset": dataset, "seed": seed, "method": method, **row}
            for row in temporal
        )

    return method_rows, horizon_rows, temporal_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/harc/default.json")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--models", nargs="+")
    parser.add_argument(
        "--output-dir",
        default="results/forecasting/harc_v1_fair_baselines",
    )
    args = parser.parse_args()

    config = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    datasets = args.datasets or config["datasets"]
    seeds = args.seeds or config["seeds"]
    models = args.models or config["models"]
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    audit_rows = []
    method_rows = []
    horizon_rows = []
    temporal_rows = []
    for dataset in datasets:
        for seed in seeds:
            print(f"Loading {dataset} seed={seed}", flush=True)
            caches = load_expert_caches(ROOT, dataset, seed, models=models)
            audit = audit_expert_caches(caches)
            audit_rows.append(audit)
            if not audit["aligned"]:
                raise RuntimeError(f"Cache alignment failed: {audit['errors']}")
            print(f"Running delayed baselines: {dataset} seed={seed}", flush=True)
            result = run_dataset_seed(caches, config, dataset, seed)
            method_rows.extend(result[0])
            horizon_rows.extend(result[1])
            temporal_rows.extend(result[2])

            pd.DataFrame(audit_rows).to_csv(
                output_dir / "cache_audit.csv", index=False
            )
            pd.DataFrame(method_rows).to_csv(
                output_dir / "method_comparison.csv", index=False
            )
            pd.DataFrame(horizon_rows).to_csv(
                output_dir / "horizon_metrics.csv", index=False
            )
            pd.DataFrame(temporal_rows).to_csv(
                output_dir / "temporal_block_metrics.csv", index=False
            )
            del caches

    method_frame = pd.DataFrame(method_rows)
    method_frame[[
        "dataset",
        "seed",
        "method",
        "base_model",
        "expert_calls",
        "runtime_seconds",
    ]].to_csv(output_dir / "inference_cost.csv", index=False)
    print(f"Wrote delayed baseline artifacts to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
