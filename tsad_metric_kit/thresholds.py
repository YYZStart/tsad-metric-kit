"""
Thresholding functions: they turn anomaly scores into a threshold.

Predictions are always made as y_pred = (test_score >= threshold).astype(int).
The best-F1 and top-k thresholds use the test labels y_true. They are "oracle"
settings, useful to compare scoring functions, but not thresholds that could be
chosen in a real deployment (Garg et al., TNNLS 2022, Sec. VI-D).
"""
import numpy as np

from ._checks import check_integer, check_labels_and_scores, check_scores
from ._counting import count_at_or_above, sum_at_or_above
from .events import _find_events


def best_point_wise_f1_threshold(y_true, test_score):
    """
    Threshold giving the highest point-wise F1 on the test set (uses test labels).

    Every distinct value of test_score is tried, so with y_pred = test_score >= threshold
    the returned threshold reaches exactly the best F1. If several thresholds tie,
    the highest one is returned.
    """
    y_true, test_score = check_labels_and_scores(y_true, test_score)
    thresholds = np.unique(test_score)
    tp = count_at_or_above(test_score[y_true == 1], thresholds)
    fp = count_at_or_above(test_score[y_true == 0], thresholds)
    # F1 = 2TP / (2TP + FP + FN), and FN = number of anomalies - TP
    f1 = 2 * tp / (tp + fp + y_true.sum())
    return _best(thresholds, f1)


def best_point_adjusted_f1_threshold(y_true, test_score):
    """
    Threshold giving the highest point-adjusted F1 on the test set (uses test labels).

    Same search as best_point_wise_f1_threshold, scored with point_adjusted_f1
    (Xu et al., WWW 2018).
    """
    y_true, test_score = check_labels_and_scores(y_true, test_score)
    events = _find_events(y_true)
    event_max = _event_max_scores(test_score, events)
    event_length = np.array([end - start for start, end in events])
    thresholds = np.unique(test_score)
    # An event is detected once its highest score reaches the threshold, and then
    # all of its points count as true positives.
    tp = sum_at_or_above(event_max, event_length, thresholds)
    fp = count_at_or_above(test_score[y_true == 0], thresholds)
    f1 = 2 * tp / (tp + fp + y_true.sum())
    return _best(thresholds, f1)


def best_composite_f1_threshold(y_true, test_score):
    """
    Threshold giving the highest composite F1 on the test set (uses test labels).

    Same search as best_point_wise_f1_threshold, scored with composite_f1
    (Garg et al., TNNLS 2022, Eq. 5).
    """
    y_true, test_score = check_labels_and_scores(y_true, test_score)
    events = _find_events(y_true)
    event_max = _event_max_scores(test_score, events)
    thresholds = np.unique(test_score)
    tp = count_at_or_above(test_score[y_true == 1], thresholds)
    n_predicted = count_at_or_above(test_score, thresholds)
    n_detected = count_at_or_above(event_max, thresholds)
    # 2PR / (P + R) with P = tp / n_predicted and R = n_detected / n_events,
    # rewritten as one division of integers (see _best).
    numerator = 2 * tp * n_detected
    denominator = tp * len(events) + n_detected * n_predicted
    f1 = np.divide(numerator, denominator, out=np.zeros(len(thresholds)), where=denominator > 0)
    return _best(thresholds, f1)


def top_k_threshold(y_true, test_score, k=None):
    """
    Threshold that flags the k highest scores ("top-k", Garg et al., TNNLS 2022).

    By default k is the number of anomalies in y_true, which uses the test labels.
    The threshold is the k-th highest score, so when several points share that
    score, more than k points are flagged.
    """
    y_true, test_score = check_labels_and_scores(y_true, test_score)
    if k is None:
        k = int(y_true.sum())
    k = check_integer(k, "k", 1)
    if k > len(test_score):
        raise ValueError(f"k must be at most len(test_score) = {len(test_score)}, got {k}.")
    return float(np.sort(test_score)[-k])


def percentile_threshold(train_score, q=97):
    """
    Threshold at the q-th percentile of the training scores (no test labels used).

    Computed with np.percentile (linear interpolation). If test scores of normal
    points follow the training distribution, about (100 - q)% of them are flagged.
    """
    train_score = check_scores(train_score, "train_score")
    if not 0 <= q <= 100:
        raise ValueError(f"q must be between 0 and 100, got {q}.")
    return float(np.percentile(train_score, q))


def _event_max_scores(test_score, events):
    return np.array([test_score[start:end].max() for start, end in events])


def _best(thresholds, f1):
    # The highest threshold among those reaching the best F1. Each f1 value comes
    # from a single division of integer counts, so equal F1 values are exactly
    # equal floats and the tie test below is reliable.
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])
