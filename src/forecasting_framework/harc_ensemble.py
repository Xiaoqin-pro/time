"""HARC-E: delayed residual calibration anchored on the equal-average ensemble.

Mathematical form
-----------------
For a forecast origin t, horizon group g, and target channel c:

    a(t,h,c) = (1/M) * sum_i p_i(t,h,c)                    # equal-average anchor
    x_i(t,h,c) = (p_i(t,h,c) - a(t,h,c)) / s_c             # expert deviation
    y~(t,h,c) = (y(t,h,c) - a(t,h,c)) / s_c                # normalized residual

HARC-E learns, independently for each horizon group g,

    y~ ≈ theta_g0 + sum_i theta_gi * x_i

with ridge shrinkage, and predicts

    yhat = a + s_c * (theta_g0 + sum_i theta_gi * x_i).

The sufficient statistics are updated only when the full target block of a
window is observed, so no future label enters the decision at forecast origin t.
"""

from collections import deque

import numpy as np

from src.forecasting_framework.delayed_feedback import DelayedFeedbackBank
from src.forecasting_framework.harc import compute_metrics, detailed_metrics
from src.forecasting_framework.prediction_cache import chronological_split
from src.forecasting_framework.residual_calibration import (
    accumulate_stats,
    solve_stats,
)


def ensemble_residual_features(caches, window_index, start, end):
    reference = next(iter(caches.values()))
    predictions = np.stack(
        [cache.y_pred[window_index, start:end] for cache in caches.values()],
        axis=1,
    )
    anchor = predictions.mean(axis=1)
    scale = np.tile(reference.train_std, (end - start, 1))
    anchor_flat = anchor.reshape(-1)
    scale_flat = scale.reshape(-1)
    columns = [np.ones_like(anchor_flat)]
    for model_index in range(predictions.shape[1]):
        deviation = predictions[:, model_index, :] - anchor
        columns.append((deviation / scale).reshape(-1))
    features = np.column_stack(columns)
    target = (
        reference.y_true[window_index, start:end] - anchor
    ) / scale
    return features, target.reshape(-1), anchor_flat, scale_flat


def _sample_rows(features, target, max_rows, rng):
    if max_rows and len(target) > max_rows:
        indices = rng.choice(len(target), size=max_rows, replace=False)
        return features[indices], target[indices]
    return features, target


def calibration_stats(caches, windows, start, end, max_rows, rng):
    xtx = xty = None
    rows_per_window = (
        max(64, int(max_rows / max(1, len(windows)))) if max_rows else 0
    )
    for window in windows:
        features, target, _, _ = ensemble_residual_features(
            caches, window, start, end
        )
        features, target = _sample_rows(
            features, target, rows_per_window, rng
        )
        xtx, xty = accumulate_stats(features, target, xtx, xty)
    return xtx, xty


def fit_group(caches, windows, start, end, alpha, max_rows, rng):
    xtx, xty = calibration_stats(
        caches, windows, start, end, max_rows, rng
    )
    return solve_stats(xtx, xty, alpha), xtx, xty


def predict_window(caches, window, start, end, theta, max_coefficient):
    features, _, anchor, scale = ensemble_residual_features(
        caches, window, start, end
    )
    bounded = np.clip(theta, -max_coefficient, max_coefficient)
    return anchor + (features @ bounded) * scale


def static_ensemble_calibration(
    caches,
    calibration_windows,
    evaluation_windows,
    groups,
    alpha,
    max_rows,
    rng,
    max_coefficient,
    horizon,
    channels,
):
    output = np.empty(
        (len(evaluation_windows), horizon, channels), dtype=np.float32
    )
    for start, end in groups:
        theta, _, _ = fit_group(
            caches, calibration_windows, start, end, alpha, max_rows, rng
        )
        for index, window in enumerate(evaluation_windows):
            output[index, start:end] = predict_window(
                caches, window, start, end, theta, max_coefficient
            ).reshape(end - start, channels)
    return output


def stream_ensemble_calibration(
    caches,
    calibration_end,
    evaluation_start,
    groups,
    alpha,
    max_rows,
    rng,
    forgetting,
    max_coefficient,
    reliability=False,
    rho_max=1.0,
    fast_alpha=0.3,
    slow_alpha=0.05,
    drift_threshold=0.25,
    window_stop=None,
):
    reference = next(iter(caches.values()))
    window_count, horizon, channels = reference.y_pred.shape
    if window_stop is None:
        window_stop = window_count
    prediction = np.empty(
        (window_stop - evaluation_start, horizon, channels), dtype=np.float32
    )
    calibration_windows = np.arange(calibration_end)
    bank = DelayedFeedbackBank(len(groups), len(caches) + 1, alpha)
    benefit_state = [
        {"fast": None, "slow": None, "queue": deque()}
        for _ in groups
    ]
    for group, (start, end) in enumerate(groups):
        theta, xtx, xty = fit_group(
            caches, calibration_windows, start, end, alpha, max_rows, rng
        )
        bank.add_initial(group, xtx, xty)
        if reliability:
            features, target, anchor, scale = ensemble_residual_features(
                caches, calibration_windows[0], start, end
            )
            base_mse = float(np.mean(target ** 2))
            corrected = target - features @ theta
            benefit_state[group]["fast"] = max(
                0.0, (base_mse - float(np.mean(corrected ** 2)))
                / (base_mse + 1e-12)
            )
            benefit_state[group]["slow"] = benefit_state[group]["fast"]

    for out_index, window in enumerate(range(evaluation_start, window_stop)):
        current_time = reference.timestamps[window, 0]
        for group, (start, end) in enumerate(groups):
            bank.reveal(group, current_time, forgetting)
            state = benefit_state[group]
            while reliability and state["queue"] and state["queue"][0][0] <= current_time:
                _, base_mse, corrected_mse = state["queue"].popleft()
                benefit = (base_mse - corrected_mse) / (base_mse + 1e-12)
                state["fast"] = (
                    benefit if state["fast"] is None
                    else (1 - fast_alpha) * state["fast"] + fast_alpha * benefit
                )
                state["slow"] = (
                    benefit if state["slow"] is None
                    else (1 - slow_alpha) * state["slow"] + slow_alpha * benefit
                )
            theta = bank.coefficients(group)
            if reliability:
                drift = abs(state["fast"] - state["slow"]) / (
                    abs(state["slow"]) + 1e-8
                )
                shrink = 1.0 / (1.0 + drift / max(drift_threshold, 1e-8))
                rho = float(np.clip(
                    rho_max * max(state["slow"], 0.0) * shrink, 0.0, rho_max
                ))
            else:
                rho = 1.0
            features, target, anchor, scale = ensemble_residual_features(
                caches, window, start, end
            )
            bounded = np.clip(theta, -max_coefficient, max_coefficient)
            corrected = anchor + rho * (features @ bounded) * scale
            prediction[out_index, start:end] = corrected.reshape(
                end - start, channels
            )
            xtx = features.astype(np.float64).T @ features.astype(np.float64)
            xty = features.astype(np.float64).T @ target.astype(np.float64)
            available_at = reference.timestamps[window, end - 1]
            bank.schedule(group, available_at, xtx, xty)
            if reliability:
                base_mse = float(np.mean(target ** 2))
                corrected_mse = float(np.mean((target - features @ bounded) ** 2))
                state["queue"].append((available_at, base_mse, corrected_mse))
    return prediction


def split_windows(caches, config):
    reference = next(iter(caches.values()))
    if config.get("calibration_window_count") is not None:
        calibration_end = int(config["calibration_window_count"])
        evaluation_start = int(config.get("evaluation_start", calibration_end))
    else:
        calibration_end, evaluation_start = chronological_split(
            reference.timestamps, config["calibration_fraction"]
        )
    return calibration_end, evaluation_start


def run_ensemble_methods(caches, config, dataset, seed):
    reference = next(iter(caches.values()))
    calibration_end, evaluation_start = split_windows(caches, config)
    groups = [
        (int(start - 1), int(end))
        for start, end in config["horizon_groups"]
    ]
    alpha = float(config["ridge_alpha"])
    max_rows = int(config["max_fit_rows"])
    max_coefficient = float(config["max_coefficient"])
    rng = np.random.default_rng(seed)
    target = reference.y_true[evaluation_start:]
    timestamps = reference.timestamps[evaluation_start:]
    evaluation_windows = np.arange(evaluation_start, len(reference.timestamps))
    calibration_windows = np.arange(calibration_end)

    predictions = {
        "Equal Average": np.mean(
            np.stack([
                cache.y_pred[evaluation_start:] for cache in caches.values()
            ]),
            axis=0,
        ),
    }
    predictions["Static HARC-E"] = static_ensemble_calibration(
        caches,
        calibration_windows,
        evaluation_windows,
        groups,
        alpha,
        max_rows,
        rng,
        max_coefficient,
        reference.y_pred.shape[1],
        reference.y_pred.shape[2],
    )
    predictions["HARC-E"] = stream_ensemble_calibration(
        caches,
        calibration_end,
        evaluation_start,
        groups,
        alpha,
        max_rows,
        rng,
        floating_forgetting(config),
        max_coefficient,
    )
    if config.get("ensemble_reliability"):
        predictions["HARC-E-Full"] = stream_ensemble_calibration(
            caches,
            calibration_end,
            evaluation_start,
            groups,
            alpha,
            max_rows,
            rng,
            floating_forgetting(config),
            max_coefficient,
            reliability=True,
            rho_max=float(config.get("rho_max", 1.0)),
            fast_alpha=float(config.get("fast_ewma", 0.3)),
            slow_alpha=float(config.get("slow_ewma", 0.05)),
            drift_threshold=float(config.get("drift_threshold", 0.25)),
        )

    method_rows = []
    horizon_rows = []
    temporal_rows = []
    for method, prediction in predictions.items():
        metrics = compute_metrics(prediction, target, reference.train_std)
        method_rows.append({
            "dataset": dataset,
            "seed": seed,
            "method": method,
            "calibration_windows": int(calibration_end),
            "evaluation_windows": int(len(target)),
            **{k: v for k, v in metrics.items() if k != "window_mse"},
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
    return method_rows, horizon_rows, temporal_rows


def floating_forgetting(config):
    return float(config.get("forgetting_factor", 0.999))
