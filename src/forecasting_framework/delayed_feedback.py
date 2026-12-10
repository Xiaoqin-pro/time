"""Delayed group-feedback bank for horizon-aware online calibration."""

from collections import defaultdict, deque

import numpy as np

from src.forecasting_framework.residual_calibration import solve_stats


class DelayedFeedbackBank:
    def __init__(self, group_count, feature_count, alpha):
        self.alpha = float(alpha)
        self.stats = {
            group: (
                np.zeros((feature_count, feature_count), dtype=np.float64),
                np.zeros(feature_count, dtype=np.float64),
            )
            for group in range(group_count)
        }
        self.queues = defaultdict(deque)

    def add_initial(self, group, xtx, xty):
        old_xtx, old_xty = self.stats[group]
        self.stats[group] = (old_xtx + xtx, old_xty + xty)

    def schedule(self, group, available_at, xtx, xty):
        self.queues[group].append((available_at, xtx, xty))

    def reveal(self, group, current_time, decay):
        queue = self.queues[group]
        xtx, xty = self.stats[group]
        changed = False
        while queue and queue[0][0] <= current_time:
            _, new_xtx, new_xty = queue.popleft()
            xtx = xtx * float(decay) + new_xtx
            xty = xty * float(decay) + new_xty
            changed = True
        if changed:
            self.stats[group] = (xtx, xty)
        return changed

    def coefficients(self, group):
        return solve_stats(*self.stats[group], alpha=self.alpha)
