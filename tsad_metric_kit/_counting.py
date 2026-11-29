"""
Counting how many scores reach each threshold, for many thresholds at once.

Sorting once and using np.searchsorted avoids recomputing predictions for every
threshold, which matters for series with hundreds of thousands of points.
"""
import numpy as np


def count_at_or_above(values, thresholds):
    """
    For each threshold, how many of `values` are >= it.
    """
    return len(values) - np.searchsorted(np.sort(values), thresholds, side="left")


def sum_at_or_above(values, weights, thresholds):
    """
    For each threshold, the sum of weights[i] over all i with values[i] >= threshold.
    """
    order = np.argsort(values)
    # suffix[j] = total weight of the j-th smallest value and of all larger ones
    suffix = np.append(np.cumsum(weights[order][::-1])[::-1], 0)
    return suffix[np.searchsorted(values[order], thresholds, side="left")]
