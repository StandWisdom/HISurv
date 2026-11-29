"""Harrell C and paired within-fold bootstrap for aligned risk predictions."""

import numpy as np
from lifelines.utils import concordance_index


def score(group, methods):
    return np.array([
        concordance_index(group.time, -group[method], group.event) for method in methods
    ])


def paired_intervals(groups, methods, draws, seed):
    rng = np.random.default_rng(seed)
    replicates = []
    for _ in range(draws):
        try:
            sampled_scores = [
                score(group.iloc[rng.integers(len(group), size=len(group))], methods)
                for group in groups
            ]
        except ZeroDivisionError:
            continue
        replicates.append(np.mean(sampled_scores, axis=0))
    boot = np.asarray(replicates)
    if len(boot) < 0.95 * draws:
        raise ValueError("Too few valid bootstrap samples")
    return (
        np.quantile(boot, [0.025, 0.975], axis=0),
        np.quantile(boot[:, [0]] - boot[:, 1:], [0.025, 0.975], axis=0),
        len(boot),
    )
