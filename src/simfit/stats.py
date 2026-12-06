"""Confidence intervals. We resample TASKS, because repeats of one task are not independent."""
import numpy as np


def bootstrap_ci(values_per_task, n_boot=2000, seed=0, alpha=0.05):
    v = np.asarray(values_per_task, float)
    rng = np.random.default_rng(seed)
    means = [rng.choice(v, len(v), replace=True).mean() for _ in range(n_boot)]
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
