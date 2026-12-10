"""Fast/slow reliability shrinkage for residual calibration."""

import numpy as np


def update_ewma(previous, value, alpha):
    if previous is None:
        return float(value)
    return float((1.0 - alpha) * previous + alpha * value)


def drift_score(fast, slow, epsilon=1e-8):
    if fast is None or slow is None:
        return 0.0
    return float(abs(fast - slow) / (abs(slow) + epsilon))


def reliability_from_benefit(slow_benefit, drift, rho_max, threshold):
    if slow_benefit is None or slow_benefit <= 0:
        return 0.0
    shrink = 1.0 / (1.0 + drift / max(threshold, 1e-8))
    return float(np.clip(rho_max * slow_benefit * shrink, 0.0, rho_max))
