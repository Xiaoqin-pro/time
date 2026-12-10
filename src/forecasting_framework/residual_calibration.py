"""Ridge residual calibration with bounded signed coefficients."""

import numpy as np


def build_difference_features(caches, base_model, window_index, start, end):
    base = caches[base_model].y_pred[window_index, start:end].reshape(-1)
    scale = np.tile(
        caches[base_model].train_std,
        (end - start, 1),
    ).reshape(-1)
    base_normalized = base / scale
    columns = [np.ones_like(base_normalized)]
    for model, cache in caches.items():
        if model == base_model:
            continue
        columns.append(
            (
                cache.y_pred[window_index, start:end].reshape(-1) - base
            ) / scale
        )
    features = np.column_stack(columns)
    target_normalized = (
        caches[base_model].y_true[window_index, start:end].reshape(-1) - base
    ) / scale
    return features, target_normalized, base, scale


def build_stacking_features(caches, window_index, start, end):
    columns = [
        cache.y_pred[window_index, start:end].reshape(-1)
        for cache in caches.values()
    ]
    target = caches[next(iter(caches))].y_true[window_index, start:end].reshape(-1)
    return np.column_stack(columns), target


def ridge_fit(features, target, alpha, max_samples, rng):
    sample_count = len(target)
    if max_samples and sample_count > max_samples:
        indices = rng.choice(sample_count, size=max_samples, replace=False)
        features = features[indices]
        target = target[indices]
    features64 = features.astype(np.float64, copy=False)
    target64 = target.astype(np.float64, copy=False)
    penalty = np.eye(features64.shape[1], dtype=np.float64) * float(alpha)
    penalty[0, 0] = alpha
    gram = features64.T @ features64 + penalty
    rhs = features64.T @ target64
    return np.linalg.solve(gram, rhs)


def accumulate_stats(features, target, xtx=None, xty=None):
    features64 = features.astype(np.float64, copy=False)
    target64 = target.astype(np.float64, copy=False)
    current_xtx = features64.T @ features64
    current_xty = features64.T @ target64
    if xtx is None:
        return current_xtx, current_xty
    return xtx + current_xtx, xty + current_xty


def solve_stats(xtx, xty, alpha):
    penalty = np.eye(xtx.shape[0], dtype=np.float64) * float(alpha)
    penalty[0, 0] = alpha
    return np.linalg.solve(xtx + penalty, xty)


def bound_coefficients(theta, max_abs):
    return np.clip(theta, -max_abs, max_abs)


def apply_residual_correction(features, theta, base, scale, rho=1.0):
    correction = features @ theta
    return base + float(rho) * correction * scale
