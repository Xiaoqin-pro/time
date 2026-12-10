"""Overlap-aware horizon-conditioned expert collaboration.

OHEC keeps the HARC-Horizon predictor and adds a reliability-weighted expert
ensemble.  For each horizon group, expert marginal contributions are estimated
only from targets already revealed at the forecast origin.  Newey-West standard
errors account for overlap between adjacent rolling forecast windows.
"""

from pathlib import Path

import numpy as np
from scipy.stats import norm

from src.forecasting_framework.harc import compute_metrics, detailed_metrics


def group_window_losses(caches, groups):
    """Return full-coalition and leave-one-out losses for every horizon group."""
    models = list(caches)
    reference = caches[models[0]]
    predictions = np.stack(
        [caches[model].y_pred for model in models], axis=-1
    ).astype(np.float32, copy=False)
    target = reference.y_true.astype(np.float32, copy=False)
    scale = reference.train_std[None, None, :].astype(np.float32, copy=False)
    windows = len(target)
    full = np.empty((windows, len(groups)), dtype=np.float32)
    loo = np.empty((windows, len(groups), len(models)), dtype=np.float32)
    expert_loss = np.empty(
        (windows, len(groups), len(models)), dtype=np.float32
    )
    for group, (start, end) in enumerate(groups):
        block = predictions[:, start:end]
        truth = target[:, start:end]
        full_prediction = block.mean(axis=-1)
        full_error = (full_prediction - truth) / scale[:, :end - start]
        full[:, group] = np.mean(full_error ** 2, axis=(1, 2))
        for expert in range(len(models)):
            expert_error = (block[..., expert] - truth) / scale[:, :end - start]
            expert_loss[:, group, expert] = np.mean(
                expert_error ** 2, axis=(1, 2)
            )
            loo_prediction = (
                full_prediction * len(models) - block[..., expert]
            ) / (len(models) - 1)
            error = (loo_prediction - truth) / scale[:, :end - start]
            loo[:, group, expert] = np.mean(error ** 2, axis=(1, 2))
    return full, loo, expert_loss


def latest_revealed_by_group(timestamps, groups):
    """Latest row index whose group target is known at each forecast origin."""
    windows = timestamps.shape[0]
    indices = np.arange(windows)[:, None]
    latest = np.empty((windows, len(groups)), dtype=np.int64)
    for group, (_, end) in enumerate(groups):
        finished = timestamps[:, end - 1]
        index = np.searchsorted(
            finished, timestamps[:, 0], side="right"
        ) - 1
        latest[:, group] = np.minimum(index, indices[:, 0])
    return latest


def hac_standard_error(contributions, bandwidth=None):
    values = np.asarray(contributions, dtype=np.float64)
    n = len(values)
    if n < 2:
        return np.zeros(values.shape[1], dtype=np.float64)
    centered = values - values.mean(axis=0, keepdims=True)
    variance = np.mean(centered ** 2, axis=0)
    max_lag = min(n - 1, bandwidth or max(1, n // 4))
    for lag in range(1, max_lag + 1):
        covariance = np.mean(
            centered[lag:] * centered[:-lag], axis=0
        )
        variance += 2.0 * (1.0 - lag / (max_lag + 1.0)) * covariance
    variance = np.maximum(variance, 1e-12)
    return np.sqrt(variance / n)


def hac_lcb(contributions, confidence=0.90, bandwidth=None):
    """Lower confidence bound of mean contribution with a Newey-West variance."""
    values = np.asarray(contributions, dtype=np.float64)
    standard_error = hac_standard_error(values, bandwidth=bandwidth)
    return values.mean(axis=0) - norm.ppf(confidence) * standard_error


def smoothed_log_reliability(log_reliability, strength):
    if strength <= 0 or len(log_reliability) == 1:
        return log_reliability
    neighbor = log_reliability.copy()
    neighbor[1:] += log_reliability[:-1]
    neighbor[:-1] += log_reliability[1:]
    count = np.ones(len(log_reliability))
    count[1:] += 1
    count[:-1] += 1
    return (
        (1.0 - strength) * log_reliability
        + strength * neighbor / count[:, None]
    )


def overlap_aware_ensemble(
    caches,
    groups,
    evaluation_windows,
    window=96,
    confidence=0.90,
    eta=1.0,
    delta=0.0,
    hac_bandwidth=24,
    uncertainty_weight=0.5,
    lambda_horizon=0.0,
    use_hac=True,
):
    models = list(caches)
    reference = caches[models[0]]
    predictions = np.stack(
        [caches[model].y_pred for model in models], axis=-1
    ).astype(np.float32, copy=False)
    full, loo, expert_loss = group_window_losses(caches, groups)
    latest = latest_revealed_by_group(reference.timestamps, groups)
    output = np.empty(
        (len(evaluation_windows), reference.y_pred.shape[1],
         reference.y_pred.shape[2]),
        dtype=np.float32,
    )
    weights = np.zeros(
        (len(evaluation_windows), len(groups), len(models)),
        dtype=np.float32,
    )
    benefits = np.zeros_like(weights)
    for out_index, t in enumerate(evaluation_windows):
        log_reliability = np.zeros((len(groups), len(models)), dtype=np.float64)
        for group, (start, end) in enumerate(groups):
            last = int(latest[t, group])
            first = max(0, last - window + 1)
            history = np.arange(first, last + 1)
            contributions = (
                full[history, group, None] - loo[history, group]
            )
            mean_score = contributions.mean(axis=0)
            expert_mean = expert_loss[history, group].mean(axis=0)
            if use_hac:
                standard_error = hac_standard_error(
                    contributions, bandwidth=hac_bandwidth
                )
                score = mean_score - norm.ppf(confidence) * standard_error
                quality = (
                    expert_mean
                    + norm.ppf(confidence)
                    * hac_standard_error(
                        expert_loss[history, group],
                        bandwidth=hac_bandwidth,
                    )
                )
            else:
                standard_error = None
                score = mean_score
                quality = expert_mean
            benefits[out_index, group] = score
            relative = mean_score - delta
            relative = relative - relative.mean()
            contribution_score = relative / (relative.std() + 1e-12)
            quality_score = (
                quality - quality.mean()
            ) / (quality.std() + 1e-12)
            log_reliability[group] = -eta * (
                (1.0 - uncertainty_weight) * contribution_score
                + uncertainty_weight * quality_score
            )
        log_reliability = smoothed_log_reliability(
            log_reliability, lambda_horizon
        )
        reliability = np.exp(
            log_reliability - log_reliability.max(axis=1, keepdims=True)
        )
        group_weights = reliability / reliability.sum(axis=1, keepdims=True)
        weights[out_index] = group_weights
        for group, (start, end) in enumerate(groups):
            output[out_index, start:end] = np.einsum(
                "chm,m->ch",
                predictions[t, start:end],
                group_weights[group],
            )
    return output, weights, benefits


def select_gate_weights(harc_prediction, ohec_prediction, target, groups, grid):
    weights = []
    for start, end in groups:
        truth = target[:, start:end]
        harc_mse = np.mean((harc_prediction[:, start:end] - truth) ** 2)
        ohec_mse = np.mean((ohec_prediction[:, start:end] - truth) ** 2)
        best = None
        for weight in grid:
            prediction = (
                weight * harc_prediction[:, start:end]
                + (1.0 - weight) * ohec_prediction[:, start:end]
            )
            mse = float(np.mean((prediction - truth) ** 2))
            if best is None or mse < best[0]:
                best = (mse, float(weight))
        weights.append({
            "gate_weight": best[1],
            "harc_mse": float(harc_mse),
            "ohec_mse": float(ohec_mse),
            "selected_mse": best[0],
        })
    return weights


def apply_gate_weights(harc_prediction, ohec_prediction, groups, weights):
    output = ohec_prediction.copy()
    for (start, end), row in zip(groups, weights):
        weight = row["gate_weight"]
        output[:, start:end] = (
            weight * harc_prediction[:, start:end]
            + (1.0 - weight) * ohec_prediction[:, start:end]
        )
    return output


def select_best_candidate(
    harc_prediction,
    no_hac_prediction,
    hac_prediction,
    target,
    groups,
):
    candidates = {
        "HARC-Horizon": harc_prediction,
        "OHEC-NoHAC": no_hac_prediction,
        "OHEC-HAC": hac_prediction,
    }
    output = hac_prediction.copy()
    rows = []
    for start, end in groups:
        truth = target[:, start:end]
        scores = {
            name: float(np.mean((prediction[:, start:end] - truth) ** 2))
            for name, prediction in candidates.items()
        }
        selected = min(scores, key=scores.get)
        output[:, start:end] = candidates[selected][:, start:end]
        rows.append({
            "horizon_start": int(start + 1),
            "horizon_end": int(end),
            "selected": selected,
            **{
                f"{name.lower().replace('-', '_')}_mse": value
                for name, value in scores.items()
            },
        })
    return output, rows


def method_rows(
    dataset,
    seed,
    predictions,
    target,
    timestamps,
    train_std,
    base_model,
):
    rows = []
    horizon_rows = []
    temporal_rows = []
    for method, prediction in predictions.items():
        metrics = compute_metrics(prediction, target, train_std)
        rows.append({
            "dataset": dataset,
            "seed": seed,
            "method": method,
            "base_model": base_model,
            **{key: value for key, value in metrics.items() if key != "window_mse"},
        })
        horizon, temporal = detailed_metrics(prediction, target, timestamps)
        horizon_rows.extend(
            {"dataset": dataset, "seed": seed, "method": method, **row}
            for row in horizon
        )
        temporal_rows.extend(
            {"dataset": dataset, "seed": seed, "method": method, **row}
            for row in temporal
        )
    return rows, horizon_rows, temporal_rows
