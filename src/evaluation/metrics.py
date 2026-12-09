import numpy as np


def mse_mae(prediction, target):
    error = prediction - target
    return float(np.mean(error ** 2)), float(np.mean(np.abs(error)))
