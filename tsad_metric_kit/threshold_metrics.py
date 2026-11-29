"""
Metrics that compare 0/1 predictions with 0/1 labels.

Every function takes y_true and y_pred, 1-D arrays of 0/1 with the same length,
and returns (precision, recall, f1), except pate_f1 which returns only f1.
Shared conventions:
- y_true must contain at least one anomaly, otherwise ValueError is raised.
- If y_pred contains no 1, precision, recall and f1 are all 0.
"""
import numpy as np

from ._checks import check_integer, check_labels
from ._vendor.affiliation.metrics import pr_from_events
from ._vendor.pate.PATE_metric import PATE
from .events import _find_events


def point_wise_f1(y_true, y_pred):
    """
    Point-wise precision, recall and F1.

    Every time point is counted on its own as a TP, FP or FN.
    """
    y_true, y_pred = check_labels(y_true, y_pred)
    return _point_wise(y_true, y_pred)


def point_adjusted_f1(y_true, y_pred):
    """
    Point-adjusted precision, recall and F1 (Xu et al., WWW 2018).

    If at least one point of a true event is predicted, all points of that
    event count as predicted; point-wise scores are then computed.
    Garg et al. (TNNLS 2022) show this can give a random detector a high score.
    """
    y_true, y_pred = check_labels(y_true, y_pred)
    adjusted = y_pred.copy()
    for start, end in _find_events(y_true):
        if y_pred[start:end].any():
            adjusted[start:end] = 1
    return _point_wise(y_true, adjusted)


def composite_f1(y_true, y_pred):
    """
    Composite F1 (Garg et al., TNNLS 2022, Eq. 5).

    Harmonic mean of point-wise precision and event-wise recall; an event is
    detected if at least one of its points is predicted.
    """
    y_true, y_pred = check_labels(y_true, y_pred)
    precision, _, _ = _point_wise(y_true, y_pred)
    events = _find_events(y_true)
    n_detected = sum(bool(y_pred[start:end].any()) for start, end in events)
    recall = n_detected / len(events)
    return precision, recall, _f1(precision, recall)


def affiliation_f1(y_true, y_pred):
    """
    Affiliation precision, recall and F1 (Huet et al., KDD 2022).

    Scores depend on the time distance between predicted and true events and
    are computed with the official code (see _vendor/README.md).
    The official code gives precision NaN when nothing is predicted; here all
    three values are 0 in that case, as for the other metrics.
    """
    y_true, y_pred = check_labels(y_true, y_pred)
    if y_pred.sum() == 0:
        return 0.0, 0.0, 0.0
    precision, recall = _affiliation_pr(y_true, y_pred)
    return precision, recall, _f1(precision, recall)


def uaff_f1(y_true, y_pred, bias=None):
    """
    Unbiased affiliation (UAff) precision, recall and F1 (SimAD, TNNLS 2025, Eqs. 10-11).

    Affiliation precision P becomes (P - bias) / (1 - bias); F1 takes the sign of it.
    Default bias = 1/2 + 1/2 * r**2 with r the anomaly ratio of y_true (Eq. 16 of
    arXiv:2405.11238v2). SimAD's tables use measured per-dataset biases instead,
    which can be passed with `bias`. Returns (0, 0, 0) when nothing is predicted.
    """
    y_true, y_pred = check_labels(y_true, y_pred)
    if bias is not None and not 0 <= bias < 1:
        raise ValueError(f"bias must be in [0, 1), got {bias}.")
    # Checked before the default bias, so that predicting nothing gives zeros
    # even when every point of y_true is an anomaly.
    if y_pred.sum() == 0:
        return 0.0, 0.0, 0.0
    if bias is None:
        if y_true.all():
            raise ValueError(
                "y_true contains no normal point, so the default bias would be 1 and "
                "UAff is undefined. Pass bias explicitly."
            )
        bias = 0.5 + 0.5 * float(y_true.mean()) ** 2
    return _unbiased_affiliation(y_true, y_pred, bias)


def naff_f1(y_true, y_pred):
    """
    Normalized affiliation (NAff) precision, recall and F1 (SimAD, TNNLS 2025).

    Same as uaff_f1 with the bias fixed to a constant (SimAD Sec. III-C), set to 0.5
    as in Appendix C-B of arXiv:2405.11238v2.
    """
    y_true, y_pred = check_labels(y_true, y_pred)
    return _unbiased_affiliation(y_true, y_pred, 0.5)


def pate_f1(y_true, y_pred, e_buffer=100, d_buffer=100):
    """
    PATE-F1 (Ghorbani et al., KDD 2024) for 0/1 predictions.

    Predictions up to d_buffer points after a true event, or up to e_buffer points
    before it when the event itself is also detected, get partial credit that decreases
    with distance. F1 is averaged over buffer sizes {0, e_buffer} x {0, d_buffer}, the
    official default (the paper uses every size from 0 to the maximum). Returns only
    F1: the average has no single precision or recall.
    """
    y_true, y_pred = check_labels(y_true, y_pred)
    e_buffer = check_integer(e_buffer, "e_buffer", 0)
    d_buffer = check_integer(d_buffer, "d_buffer", 0)
    return float(PATE(y_true, y_pred, e_buffer=e_buffer, d_buffer=d_buffer, binary_scores=True))


def _point_wise(y_true, y_pred):
    tp = int(np.sum(y_true * y_pred))
    n_predicted = int(y_pred.sum())
    precision = tp / n_predicted if n_predicted > 0 else 0.0
    recall = tp / int(y_true.sum())
    return precision, recall, _f1(precision, recall)


def _f1(precision, recall):
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _affiliation_pr(y_true, y_pred):
    # Callers make sure y_pred has at least one 1 (see affiliation_f1).
    result = pr_from_events(_find_events(y_pred), _find_events(y_true), (0, len(y_true)))
    return result["precision"], result["recall"]


def _unbiased_affiliation(y_true, y_pred, bias):
    if y_pred.sum() == 0:
        return 0.0, 0.0, 0.0
    precision, recall = _affiliation_pr(y_true, y_pred)
    unbiased_precision = (precision - bias) / (1 - bias)
    f1 = _f1(abs(unbiased_precision), recall)
    # SimAD Eq. 11: F1 is negative when the unbiased precision is negative.
    if unbiased_precision < 0:
        f1 = -f1
    return unbiased_precision, recall, f1
