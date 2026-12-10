"""Horizon-Aware Adaptive Residual Calibration."""

from collections import defaultdict, deque
import time

import numpy as np

from src.forecasting_framework.delayed_feedback import DelayedFeedbackBank
from src.forecasting_framework.prediction_cache import MODELS, chronological_split
from src.forecasting_framework.reliability import (
    drift_score,
    reliability_from_benefit,
    update_ewma,
)
from src.forecasting_framework.residual_calibration import (
    accumulate_stats,
    apply_residual_correction,
    bound_coefficients,
    build_difference_features,
    build_stacking_features,
    ridge_fit,
    solve_stats,
)


METHODS = [
    "Best Single",
    "Equal Average",
    "Static Stacking",
    "Online Error Weighting",
    "Static Residual Calibration",
    "Static Horizon Calibration",
    "HARC-Base",
    "HARC-Horizon",
    "HARC-Gated",
    "HARC-Full",
]


def normalized_mse(prediction, target, train_std):
    error = (prediction - target) / train_std[None, None, :]
    return float(np.mean(error ** 2))


def select_base_model(caches, calibration_end):
    scores = {}
    for model, cache in caches.items():
        scores[model] = normalized_mse(
            cache.y_pred[:calibration_end],
            cache.y_true[:calibration_end],
            cache.train_std,
        )
    return min(scores, key=scores.get), scores


def _sample_rows(features, target, max_rows, rng):
    if max_rows and len(target) > max_rows:
        indices = rng.choice(len(target), size=max_rows, replace=False)
        return features[indices], target[indices]
    return features, target


def calibration_stats(caches, base_model, windows, start, end, max_rows, rng):
    xtx = xty = None
    rows_per_window = max(64, int(max_rows / max(1, len(windows)))) if max_rows else 0
    for window in windows:
        features, target, _, _ = build_difference_features(
            caches, base_model, window, start, end
        )
        features, target = _sample_rows(features, target, rows_per_window, rng)
        xtx, xty = accumulate_stats(features, target, xtx, xty)
    return xtx, xty


def fit_static_residual(caches, base_model, windows, start, end, alpha, max_rows, rng):
    xtx, xty = calibration_stats(
        caches, base_model, windows, start, end, max_rows, rng
    )
    return solve_stats(xtx, xty, alpha)


def select_calibration_gates(
    caches,
    base_model,
    calibration_windows,
    groups,
    alpha,
    max_rows,
    rng,
    forgetting,
    grid=(0.0, 0.25, 0.5, 0.75, 1.0),
):
    """Choose a HARC-to-Equal-Average blend using calibration labels only."""
    split = max(1, min(len(calibration_windows) - 1, len(calibration_windows) // 2))
    reference = next(iter(caches.values()))
    calibrated_prediction = stream_horizon_calibration(
        caches,
        base_model,
        split,
        split,
        groups,
        alpha,
        max_rows,
        rng,
        forgetting=forgetting,
        reliability=False,
        window_stop=calibration_windows[-1] + 1,
    )
    gate_windows = calibration_windows[split:]
    gate_target = reference.y_true[gate_windows]
    scale = reference.train_std[None, None, :]
    weights = []
    rows = []
    for group, (start, end) in enumerate(groups):
        target = gate_target[:, start:end]
        average_prediction = np.mean(
            np.stack([
                cache.y_pred[gate_windows, start:end]
                for cache in caches.values()
            ]),
            axis=0,
        )
        average_error = ((average_prediction - target) / scale).reshape(
            -1, reference.y_pred.shape[2]
        )
        calibrated_error = (
            (calibrated_prediction[:, start:end] - target) / scale
        ).reshape(-1, reference.y_pred.shape[2])
        calibrated_mse = float(np.mean(calibrated_error ** 2))
        average_mse = float(np.mean(average_error ** 2))
        losses = []
        for weight in grid:
            blend_error = (
                weight * calibrated_error + (1.0 - weight) * average_error
            )
            losses.append(float(np.mean(blend_error ** 2)))
        best_index = int(np.argmin(losses))
        best_weight = float(grid[best_index])
        weights.append(best_weight)
        rows.append({
            "horizon_start": int(start + 1),
            "horizon_end": int(end),
            "gate_weight": best_weight,
            "calibration_mse": calibrated_mse,
            "equal_average_mse": average_mse,
            "selected_mse": float(losses[best_index]),
        })
    return weights, rows


def calibration_benefit(caches, base_model, theta, windows, start, end):
    base_squared = []
    corrected_squared = []
    for window in windows:
        features, target, base, scale = build_difference_features(
            caches, base_model, window, start, end
        )
        corrected = base + (features @ theta) * scale
        base_squared.append(np.mean((target) ** 2))
        corrected_squared.append(np.mean((target - features @ theta) ** 2))
    base_loss = float(np.mean(base_squared))
    corrected_loss = float(np.mean(corrected_squared))
    return float((base_loss - corrected_loss) / (base_loss + 1e-12))


def fit_static_stacking(caches, windows, start, end, alpha, max_rows, rng):
    xtx = xty = None
    rows_per_window = max(64, int(max_rows / max(1, len(windows)))) if max_rows else 0
    for window in windows:
        features, target = build_stacking_features(caches, window, start, end)
        features, target = _sample_rows(features, target, rows_per_window, rng)
        xtx, xty = accumulate_stats(features, target, xtx, xty)
    return solve_stats(xtx, xty, alpha)


def predict_linear_windows(caches, window_indices, start, end, features_builder, theta):
    reference = next(iter(caches.values()))
    output = np.empty(
        (len(window_indices), end - start, reference.y_pred.shape[2]),
        dtype=np.float32,
    )
    for out_index, window in enumerate(window_indices):
        features, _, base, scale = features_builder(window, start, end)
        output[out_index] = (base + (features @ theta) * scale).reshape(
            end - start, reference.y_pred.shape[2]
        )
    return output


def static_horizon_calibration(
    caches,
    base_model,
    calibration_windows,
    evaluation_windows,
    groups,
    alpha,
    max_rows,
    rng,
):
    reference = next(iter(caches.values()))
    output = np.empty(
        (
            len(evaluation_windows),
            reference.y_pred.shape[1],
            reference.y_pred.shape[2],
        ),
        dtype=np.float32,
    )
    for start, end in groups:
        theta = fit_static_residual(
            caches,
            base_model,
            calibration_windows,
            start,
            end,
            alpha,
            max_rows,
            rng,
        )
        output[:, start:end] = predict_linear_windows(
            caches,
            evaluation_windows,
            start,
            end,
            lambda window, local_start, local_end: build_difference_features(
                caches, base_model, window, local_start, local_end
            ),
            theta,
        )
    return output


def predict_stacking(caches, window_indices, start, end, theta):
    reference = next(iter(caches.values()))
    output = np.empty(
        (len(window_indices), end - start, reference.y_pred.shape[2]),
        dtype=np.float32,
    )
    for out_index, window in enumerate(window_indices):
        features, _ = build_stacking_features(caches, window, start, end)
        output[out_index] = (features @ theta).reshape(
            end - start, reference.y_pred.shape[2]
        )
    return output


def online_error_weighting(caches, target_start, calibration_end, decay=0.9):
    reference = next(iter(caches.values()))
    prediction = np.empty_like(reference.y_pred[target_start:])
    running = np.array([
        np.mean(
            (cache.y_pred[:calibration_end] - cache.y_true[:calibration_end]) ** 2
        )
        for cache in caches.values()
    ], dtype=np.float64)
    for out_index, window in enumerate(range(target_start, len(reference.y_true))):
        weights = 1.0 / (running + 1e-12)
        weights /= weights.sum()
        prediction[out_index] = sum(
            weight * caches[model].y_pred[window]
            for weight, model in zip(weights, caches)
        )
        window_mse = np.array([
            np.mean((cache.y_pred[window] - cache.y_true[window]) ** 2)
            for cache in caches.values()
        ])
        running = decay * running + (1.0 - decay) * window_mse
    return prediction


def stream_horizon_calibration(
    caches,
    base_model,
    calibration_end,
    evaluation_start,
    groups,
    alpha,
    max_rows,
    rng,
    forgetting,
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
    group_stats = []
    group_theta = []
    initial_benefit = []
    for start, end in groups:
        xtx, xty = calibration_stats(
            caches,
            base_model,
            calibration_windows,
            start,
            end,
            max_rows,
            rng,
        )
        theta = solve_stats(xtx, xty, alpha)
        group_stats.append((xtx, xty))
        group_theta.append(theta)
        initial_benefit.append(
            calibration_benefit(
                caches, base_model, theta, calibration_windows, start, end
            )
        )

    bank = DelayedFeedbackBank(len(groups), len(caches), alpha)
    for group, stats in enumerate(group_stats):
        bank.add_initial(group, *stats)

    fast = [None] * len(groups)
    slow = [None] * len(groups)
    benefit_queues = [deque() for _ in groups]
    if reliability:
        for group, benefit in enumerate(initial_benefit):
            fast[group] = max(0.0, benefit)
            slow[group] = max(0.0, benefit)

    for out_index, window in enumerate(range(evaluation_start, window_stop)):
        current_time = reference.timestamps[window, 0]
        for group, (start, end) in enumerate(groups):
            bank.reveal(group, current_time, forgetting)
            while benefit_queues[group] and benefit_queues[group][0][0] <= current_time:
                _, theta_used, base_squared, corrected_squared = benefit_queues[group].popleft()
                benefit = (base_squared - corrected_squared) / (base_squared + 1e-12)
                fast[group] = update_ewma(fast[group], benefit, fast_alpha)
                slow[group] = update_ewma(slow[group], benefit, slow_alpha)
            theta = bank.coefficients(group)
            if reliability:
                rho = reliability_from_benefit(
                    slow[group],
                    drift_score(fast[group], slow[group]),
                    rho_max,
                    drift_threshold,
                )
            else:
                rho = 1.0
            features, target, base, scale = build_difference_features(
                caches, base_model, window, start, end
            )
            corrected = apply_residual_correction(
                features, theta, base, scale, rho
            )
            prediction[out_index, start:end] = corrected.reshape(
                end - start, channels
            )
            xtx = features.astype(np.float64).T @ features.astype(np.float64)
            xty = features.astype(np.float64).T @ target.astype(np.float64)
            available_at = reference.timestamps[window, end - 1]
            bank.schedule(group, available_at, xtx, xty)
            if reliability:
                base_squared = float(np.mean(target ** 2))
                corrected_squared = float(np.mean((target - features @ theta) ** 2))
                benefit_queues[group].append(
                    (available_at, theta, base_squared, corrected_squared)
                )
    return prediction


def compute_metrics(prediction, target, train_std):
    window_mse = np.mean((prediction - target) ** 2, axis=(1, 2))
    flat_error = prediction - target
    normalized = flat_error / train_std[None, None, :]
    sorted_loss = np.sort(window_mse)
    top_count = max(1, int(np.ceil(0.1 * len(sorted_loss))))
    return {
        "mse": float(np.mean(flat_error ** 2)),
        "mae": float(np.mean(np.abs(flat_error))),
        "nmse": float(np.mean(normalized ** 2)),
        "nmae": float(np.mean(np.abs(normalized))),
        "cvar90": float(np.mean(sorted_loss[-top_count:])),
        "p95_window_mse": float(np.percentile(window_mse, 95)),
        "window_mse": window_mse,
    }


def detailed_metrics(prediction, target, timestamps):
    horizon_mse = np.mean((prediction - target) ** 2, axis=(0, 2))
    window_mse = np.mean((prediction - target) ** 2, axis=(1, 2))
    block_count = 4
    blocks = np.array_split(np.arange(len(window_mse)), block_count)
    temporal = [
        {
            "block": index + 1,
            "start": str(timestamps[block[0], 0]),
            "end": str(timestamps[block[-1], -1]),
            "mse": float(np.mean(window_mse[block])),
        }
        for index, block in enumerate(blocks)
    ]
    return (
        [{"horizon": index + 1, "mse": float(value)} for index, value in enumerate(horizon_mse)],
        temporal,
    )


def run_all_methods(caches, config, dataset, seed):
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
    base_model, base_scores = select_base_model(caches, calibration_end)
    target = reference.y_true[evaluation_start:]
    timestamps = reference.timestamps[evaluation_start:]
    train_std = reference.train_std
    eval_windows = np.arange(evaluation_start, len(reference.timestamps))
    calibration_windows = np.arange(calibration_end)
    groups = [
        (int(start - 1), int(end))
        for start, end in config["horizon_groups"]
    ]
    rng = np.random.default_rng(seed)
    max_rows = int(config["max_fit_rows"])
    alpha = float(config["ridge_alpha"])

    predictions = {}
    cost = {}

    started = time.perf_counter()
    predictions["Best Single"] = caches[base_model].y_pred[evaluation_start:].copy()
    cost["Best Single"] = (1, time.perf_counter() - started)

    started = time.perf_counter()
    predictions["Equal Average"] = np.mean(
        np.stack([cache.y_pred[evaluation_start:] for cache in caches.values()]),
        axis=0,
    )
    cost["Equal Average"] = (len(caches), time.perf_counter() - started)

    started = time.perf_counter()
    stack_theta = fit_static_stacking(
        caches, calibration_windows, 0, reference.y_pred.shape[1],
        alpha, max_rows, rng,
    )
    predictions["Static Stacking"] = predict_stacking(
        caches, eval_windows, 0, reference.y_pred.shape[1], stack_theta
    )
    cost["Static Stacking"] = (len(caches), time.perf_counter() - started)

    started = time.perf_counter()
    predictions["Online Error Weighting"] = online_error_weighting(
        caches, evaluation_start, calibration_end
    )
    cost["Online Error Weighting"] = (len(caches), time.perf_counter() - started)

    started = time.perf_counter()
    full_theta = fit_static_residual(
        caches, base_model, calibration_windows, 0, reference.y_pred.shape[1],
        alpha, max_rows, rng,
    )
    predictions["Static Residual Calibration"] = predict_linear_windows(
        caches, eval_windows, 0, reference.y_pred.shape[1],
        lambda window, start, end: build_difference_features(
            caches, base_model, window, start, end
        ),
        full_theta,
    )
    cost["Static Residual Calibration"] = (len(caches), time.perf_counter() - started)

    started = time.perf_counter()
    predictions["Static Horizon Calibration"] = static_horizon_calibration(
        caches,
        base_model,
        calibration_windows,
        eval_windows,
        groups,
        alpha,
        max_rows,
        rng,
    )
    cost["Static Horizon Calibration"] = (
        len(caches),
        time.perf_counter() - started,
    )

    started = time.perf_counter()
    bounded_theta = bound_coefficients(full_theta, config["max_coefficient"])
    predictions["HARC-Base"] = predict_linear_windows(
        caches, eval_windows, 0, reference.y_pred.shape[1],
        lambda window, start, end: build_difference_features(
            caches, base_model, window, start, end
        ),
        bounded_theta,
    )
    cost["HARC-Base"] = (len(caches), time.perf_counter() - started)

    started = time.perf_counter()
    predictions["HARC-Horizon"] = stream_horizon_calibration(
        caches, base_model, calibration_end, evaluation_start, groups,
        alpha, max_rows, rng,
        forgetting=config["forgetting_factor"],
        reliability=False,
    )
    cost["HARC-Horizon"] = (len(caches), time.perf_counter() - started)

    started = time.perf_counter()
    gate_weights, gate_rows = select_calibration_gates(
        caches,
        base_model,
        calibration_windows,
        groups,
        alpha,
        max_rows,
        rng,
        forgetting=config["forgetting_factor"],
        grid=config.get("gate_grid", [0.0, 0.25, 0.5, 0.75, 1.0]),
    )
    predictions["HARC-Gated"] = predictions["HARC-Horizon"].copy()
    for group, (start, end) in enumerate(groups):
        weight = gate_weights[group]
        predictions["HARC-Gated"][:, start:end] = (
            weight * predictions["HARC-Horizon"][:, start:end]
            + (1.0 - weight) * predictions["Equal Average"][:, start:end]
        )
    cost["HARC-Gated"] = (len(caches), time.perf_counter() - started)

    started = time.perf_counter()
    predictions["HARC-Full"] = stream_horizon_calibration(
        caches, base_model, calibration_end, evaluation_start, groups,
        alpha, max_rows, rng,
        forgetting=config["forgetting_factor"],
        reliability=True,
        rho_max=config["rho_max"],
        fast_alpha=config["fast_ewma"],
        slow_alpha=config["slow_ewma"],
        drift_threshold=config["drift_threshold"],
    )
    cost["HARC-Full"] = (len(caches), time.perf_counter() - started)

    rows = []
    horizon_rows = []
    temporal_rows = []
    for method in METHODS:
        metrics = compute_metrics(predictions[method], target, train_std)
        rows.append({
            "dataset": dataset,
            "seed": seed,
            "method": method,
            "base_model": base_model,
            "calibration_windows": int(calibration_end),
            "evaluation_windows": int(len(target)),
            **{key: value for key, value in metrics.items() if key != "window_mse"},
            "expert_calls": cost[method][0],
            "runtime_seconds": cost[method][1],
        })
        horizon, temporal = detailed_metrics(
            predictions[method], target, timestamps
        )
        for row in horizon:
            horizon_rows.append({"dataset": dataset, "seed": seed, "method": method, **row})
        for row in temporal:
            temporal_rows.append({"dataset": dataset, "seed": seed, "method": method, **row})
    return {
        "rows": rows,
        "horizon": horizon_rows,
        "temporal": temporal_rows,
        "base_model": base_model,
        "base_scores": base_scores,
        "calibration_end": calibration_end,
        "evaluation_start": evaluation_start,
        "gates": gate_rows,
    }
