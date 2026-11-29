"""
Input checks, called once at the start of each public function.
"""
import numpy as np


def check_binary(y, name):
    """
    Return y as a 1-D int array of 0/1, or raise ValueError.
    """
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got shape {y.shape}.")
    is_binary = np.isin(y, (0, 1))
    if not is_binary.all():
        bad_values = np.unique(y[~is_binary])[:5]
        raise ValueError(f"{name} must contain only 0 and 1, found {bad_values}.")
    return y.astype(int)


def check_scores(score, name):
    """
    Return score as a 1-D float64 array of finite values, or raise ValueError.

    max - min must be finite too: np.percentile (percentile_threshold, PATE)
    interpolates between two scores using their difference, which overflows for
    scores near the float64 limit (about 1.8e308) and gives a wrong threshold.
    """
    score = np.asarray(score, dtype=float)
    if score.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got shape {score.shape}.")
    if len(score) == 0:
        raise ValueError(f"{name} is empty.")
    if not np.isfinite(score).all():
        raise ValueError(f"{name} contains NaN or infinite values.")
    # Python floats: an overflow gives inf, without a numpy warning.
    if float(score.max()) - float(score.min()) == float("inf"):
        raise ValueError(
            f"{name} covers too large a range (max - min is larger than the float64 "
            "limit, about 1.8e308). Rescale the scores."
        )
    return score


def check_integer(value, name, minimum):
    """
    Return value as a Python int, or raise ValueError unless it is an integer >= minimum
    (True/False not accepted).

    numpy integers are converted because unsigned ones (np.uint32, ...) wrap around
    in later arithmetic such as -k or start - half.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return int(value)


def check_labels(y_true, y_pred):
    """
    Check the (y_true, y_pred) pair used by the threshold-based metrics.
    """
    y_true = check_binary(y_true, "y_true")
    y_pred = check_binary(y_pred, "y_pred")
    _check_against_y_true(y_true, y_pred, "y_pred")
    return y_true, y_pred


def check_labels_and_scores(y_true, test_score):
    """
    Check the (y_true, test_score) pair used by thresholds and score-based metrics.
    """
    y_true = check_binary(y_true, "y_true")
    test_score = check_scores(test_score, "test_score")
    _check_against_y_true(y_true, test_score, "test_score")
    return y_true, test_score


def check_has_normal(y_true):
    """
    Raise ValueError if every point of y_true is an anomaly.
    """
    if y_true.all():
        raise ValueError("y_true contains no normal point, so false positive rates are undefined.")


def _check_against_y_true(y_true, other, name):
    if len(y_true) != len(other):
        raise ValueError(
            f"y_true and {name} must have the same length, got {len(y_true)} and {len(other)}."
        )
    if y_true.sum() == 0:
        raise ValueError("y_true contains no anomaly, so recall is undefined.")
