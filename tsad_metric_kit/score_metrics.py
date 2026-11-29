"""
Metrics that compare continuous anomaly scores with 0/1 labels, without a threshold.

Every function takes y_true, a 1-D array of 0/1 with at least one anomaly and one
normal point, and test_score, a 1-D float array of the same length where a higher
score means more anomalous.
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ._checks import check_has_normal, check_integer, check_labels_and_scores
from ._counting import count_at_or_above, sum_at_or_above
from ._vendor.pate.PATE_metric import PATE
from .events import _find_events

# The official VUS code evaluates 250 thresholds taken at evenly spaced ranks.
N_THRESHOLDS = 250


def auc_roc(y_true, test_score):
    """
    Area under the ROC curve, computed with sklearn.metrics.roc_auc_score.

    Equal to the probability that a random anomaly scores higher than a random
    normal point (ties count one half).
    """
    y_true, test_score = _check(y_true, test_score)
    return float(roc_auc_score(y_true, test_score))


def auc_pr(y_true, test_score):
    """
    Area under the precision-recall curve, as average precision (AP).

    AP = sum over thresholds of (R_n - R_(n-1)) * P_n, computed with
    sklearn.metrics.average_precision_score. The trapezoidal rule on the PR curve
    is not used: it interpolates linearly between points and can be too optimistic.
    """
    y_true, test_score = _check(y_true, test_score)
    return float(average_precision_score(y_true, test_score))


def range_auc(y_true, test_score, sliding_window):
    """
    Range-AUC-ROC and Range-AUC-PR (Paparrizos et al., VLDB 2022, Sec. 4.1).

    Each true event gets a buffer of sliding_window // 2 points on both sides with
    labels between 0 and 1 (Eq. 13); TPR also counts which events are reached.
    Follows the official `vus` package 0.0.6 (get_metrics, metric="range_auc").
    Returns (r_auc_roc, r_auc_pr).
    """
    y_true, test_score = _check(y_true, test_score)
    sliding_window = check_integer(sliding_window, "sliding_window", 0)
    labels = _buffer_labels(y_true, _find_events(y_true), sliding_window)
    segments = _find_events((labels > 0).astype(int))
    thresholds = _sampled_thresholds(test_score)
    tp, n_predicted, detected = _range_counts(test_score, labels, segments, thresholds)
    # Number of positives: anomalies count 1, buffer points count half their label.
    n_positive = (y_true.sum() + labels.sum()) / 2
    tpr, fpr, precision = _range_rates(tp, n_predicted, detected, n_positive, len(y_true))
    return _roc_area(tpr, fpr), _pr_area_trapezoid(tpr, precision)


def vus(y_true, test_score, sliding_window):
    """
    VUS-ROC and VUS-PR (Paparrizos et al., VLDB 2022; Boniol et al., arXiv 2025).

    Range-AUC averaged over windows w = 0, 1, ..., sliding_window, with the updated
    definition of Boniol et al. (arXiv:2502.13318) used by the official `vus` package
    0.0.6 (version="opt"): a buffer point counts as positive only when predicted, events
    whose buffers only touch are not merged when checking which events are reached, and
    the PR area is a step sum. Returns (vus_roc, vus_pr).
    """
    y_true, test_score = _check(y_true, test_score)
    sliding_window = check_integer(sliding_window, "sliding_window", 0)
    events = _find_events(y_true)
    thresholds = _sampled_thresholds(test_score)
    n_anomalies = y_true.sum()
    tp_on_anomalies = count_at_or_above(test_score[y_true == 1], thresholds)
    roc_areas, pr_areas = [], []
    for window in range(sliding_window + 1):
        labels = _buffer_labels(y_true, events, window)
        segments = _merged_buffer_segments(events, window // 2, len(y_true))
        tp, n_predicted, detected = _range_counts(test_score, labels, segments, thresholds)
        n_positive = n_anomalies + (tp - tp_on_anomalies) / 2
        tpr, fpr, precision = _range_rates(tp, n_predicted, detected, n_positive, len(y_true))
        roc_areas.append(_roc_area(tpr, fpr))
        pr_areas.append(_pr_area_step(tpr, precision))
    return float(np.mean(roc_areas)), float(np.mean(pr_areas))


def pate(y_true, test_score, e_buffer=100, d_buffer=100):
    """
    PATE (Ghorbani et al., KDD 2024) for continuous scores.

    Area under a precision-recall curve with partial credit near true events (see
    pate_f1). As in the official defaults, it is averaged over buffer sizes
    {0, e_buffer} x {0, d_buffer} (the paper uses every size from 0 to the maximum)
    and only 250 thresholds are used (evenly spaced percentiles of the distinct
    candidate thresholds), so the value is an approximation.
    """
    y_true, test_score = _check(y_true, test_score)
    e_buffer = check_integer(e_buffer, "e_buffer", 0)
    d_buffer = check_integer(d_buffer, "d_buffer", 0)
    value = PATE(y_true, test_score, e_buffer=e_buffer, d_buffer=d_buffer, binary_scores=False)
    return float(value)


def _check(y_true, test_score):
    y_true, test_score = check_labels_and_scores(y_true, test_score)
    check_has_normal(y_true)
    return y_true, test_score


def _sampled_thresholds(test_score):
    # Official VUS code: scores at N_THRESHOLDS evenly spaced ranks, highest first.
    ranks = np.linspace(0, len(test_score) - 1, N_THRESHOLDS).astype(int)
    return -np.sort(-test_score)[ranks]


def _buffer_labels(y_true, events, window):
    # Eq. 13 as in the official code: 1 on anomalies, and on window // 2 points on
    # each side sqrt(1 - d / window), with d the distance to the first or last
    # anomaly point. Overlapping buffers add up, capped at 1.
    labels = y_true.astype(float)
    half = window // 2
    for start, end in events:
        after = np.arange(end, min(end + half, len(labels)))
        labels[after] += np.sqrt(1 - (after - (end - 1)) / window)
        before = np.arange(max(start - half, 0), start)
        labels[before] += np.sqrt(1 - (start - before) / window)
    return np.minimum(labels, 1)


def _merged_buffer_segments(events, half, length):
    # Official VUS code (new_sequence): each event widened by `half` points on both
    # sides; widened events that overlap or share a point are merged into one.
    segments = []
    start = max(events[0][0] - half, 0)
    for (_, end), (next_start, _) in zip(events[:-1], events[1:]):
        if end - 1 + half < next_start - half:
            segments.append((start, end + half))
            start = next_start - half
    segments.append((start, min(events[-1][1] + half, length)))
    return segments


def _range_counts(test_score, labels, segments, thresholds):
    # For each threshold: true positives weighted by the labels, number of
    # predicted points, and fraction of segments with at least one predicted point.
    labeled = labels > 0
    tp = sum_at_or_above(test_score[labeled], labels[labeled], thresholds)
    n_predicted = count_at_or_above(test_score, thresholds)
    segment_max = np.array([test_score[start:end].max() for start, end in segments])
    detected = count_at_or_above(segment_max, thresholds) / len(segments)
    return tp, n_predicted, detected


def _range_rates(tp, n_predicted, detected, n_positive, length):
    # Eqs. 14-16: range-based TPR, FPR and precision for every threshold.
    tpr = np.minimum(tp / n_positive, 1) * detected
    fpr = (n_predicted - tp) / (length - n_positive)
    precision = tp / n_predicted
    return tpr, fpr, precision


def _roc_area(tpr, fpr):
    # Trapezoids from (0, 0) through all thresholds to (1, 1).
    tpr = np.concatenate([[0], tpr, [1]])
    fpr = np.concatenate([[0], fpr, [1]])
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))


def _pr_area_trapezoid(tpr, precision):
    # Recall axis is the range-based TPR, starting from recall 0 with precision 1.
    recall = np.concatenate([[0], tpr])
    precision = np.concatenate([[1], precision])
    return float(np.sum((recall[1:] - recall[:-1]) * (precision[1:] + precision[:-1]) / 2))


def _pr_area_step(tpr, precision):
    # Each recall step times the precision at the end of the step.
    recall = np.concatenate([[0], tpr])
    return float(np.sum((recall[1:] - recall[:-1]) * precision))
