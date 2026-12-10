"""Load and audit frozen validation prediction caches."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


MODELS = ["DLinear", "PatchTST", "TCN", "iTransformer", "TimeMixer", "SegRNN"]


@dataclass
class PredictionCache:
    dataset: str
    model: str
    seed: int
    y_true: np.ndarray
    y_pred: np.ndarray
    timestamps: np.ndarray
    variables: np.ndarray
    train_mean: np.ndarray
    train_std: np.ndarray
    path: Path


def cache_path(
    root,
    dataset,
    model,
    seed,
    filename="validation_predictions.npz",
):
    return (
        Path(root)
        / "results"
        / "forecasting"
        / f"{dataset}_{model}_seed{seed}"
        / filename
    )


def load_prediction_cache(path, dataset, model, seed):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path) as data:
        return PredictionCache(
            dataset=dataset,
            model=model,
            seed=int(seed),
            y_true=data["y_true"].astype(np.float32, copy=False),
            y_pred=data["y_pred"].astype(np.float32, copy=False),
            timestamps=data["timestamps"],
            variables=data["variables"],
            train_mean=data["train_mean"].astype(np.float32, copy=False),
            train_std=data["train_std"].astype(np.float32, copy=False),
            path=path,
        )


def load_expert_caches(
    root,
    dataset,
    seed,
    models=MODELS,
    filename="validation_predictions.npz",
):
    return {
        model: load_prediction_cache(
            cache_path(root, dataset, model, seed, filename=filename),
            dataset,
            model,
            seed,
        )
        for model in models
    }


def concatenate_expert_caches(first, second):
    """Join two aligned cache sets, typically validation followed by test."""
    models = list(first)
    if set(models) != set(second):
        raise ValueError("Cache sets contain different experts")
    combined = {}
    for model in models:
        left = first[model]
        right = second[model]
        if left.dataset != right.dataset or left.seed != right.seed:
            raise ValueError(f"{model}: dataset/seed mismatch")
        if left.y_true.shape[1:] != right.y_true.shape[1:]:
            raise ValueError(f"{model}: horizon/channel mismatch")
        if not np.array_equal(left.variables, right.variables):
            raise ValueError(f"{model}: variable order mismatch")
        if not np.allclose(left.train_mean, right.train_mean, atol=1e-5):
            raise ValueError(f"{model}: train_mean mismatch")
        if not np.allclose(left.train_std, right.train_std, atol=1e-5):
            raise ValueError(f"{model}: train_std mismatch")
        combined[model] = PredictionCache(
            dataset=left.dataset,
            model=model,
            seed=left.seed,
            y_true=np.concatenate([left.y_true, right.y_true], axis=0),
            y_pred=np.concatenate([left.y_pred, right.y_pred], axis=0),
            timestamps=np.concatenate([left.timestamps, right.timestamps], axis=0),
            variables=left.variables,
            train_mean=left.train_mean,
            train_std=left.train_std,
            path=left.path,
        )
    return combined


def audit_expert_caches(caches, atol=1e-4):
    models = sorted(caches)
    reference = caches[models[0]]
    errors = []
    for model in models[1:]:
        current = caches[model]
        if current.y_pred.shape != reference.y_pred.shape:
            errors.append(f"{model}: y_pred shape {current.y_pred.shape} != {reference.y_pred.shape}")
        if current.y_true.shape != reference.y_true.shape:
            errors.append(f"{model}: y_true shape {current.y_true.shape} != {reference.y_true.shape}")
        if not np.array_equal(current.timestamps, reference.timestamps):
            errors.append(f"{model}: timestamps differ")
        if not np.array_equal(current.variables, reference.variables):
            errors.append(f"{model}: variable order differs")
        if not np.allclose(current.y_true, reference.y_true, atol=atol, rtol=1e-5):
            errors.append(f"{model}: y_true differs")
        if not np.allclose(current.train_mean, reference.train_mean, atol=atol, rtol=1e-5):
            errors.append(f"{model}: train_mean differs")
        if not np.allclose(current.train_std, reference.train_std, atol=atol, rtol=1e-5):
            errors.append(f"{model}: train_std differs")
    return {
        "dataset": reference.dataset,
        "seed": reference.seed,
        "models": models,
        "windows": int(reference.y_true.shape[0]),
        "horizon": int(reference.y_true.shape[1]),
        "variables": int(reference.y_true.shape[2]),
        "aligned": not errors,
        "errors": "; ".join(errors),
    }


def chronological_split(timestamps, calibration_fraction=0.5):
    """Use only calibration windows whose full horizon is revealed before evaluation."""
    window_count = len(timestamps)
    target = int(window_count * calibration_fraction)
    eval_start_time = timestamps[target, 0]
    revealed = np.flatnonzero(timestamps[:, -1] < eval_start_time)
    calibration_end = int(revealed[-1] + 1) if revealed.size else max(1, target)
    calibration_end = min(calibration_end, target)
    return calibration_end, target
