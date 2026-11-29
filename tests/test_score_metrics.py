"""
Tests for tsad_metric_kit.score_metrics.

The Range-AUC, VUS and PATE examples use one true event at points 4 and 5:

    index    0   1   2   3   4   5   6   7   8   9
    y_true   0   0   0   0   1   1   0   0   0   0
"""
import json
from math import sqrt
from pathlib import Path

import numpy as np
import pytest

from tsad_metric_kit import auc_pr, auc_roc, pate, range_auc, vus
from tsad_metric_kit.score_metrics import _buffer_labels

ALL_METRICS = [auc_roc, auc_pr, pate]
WINDOW_METRICS = [range_auc, vus]

Y_TRUE = [0, 0, 0, 0, 1, 1, 0, 0, 0, 0]
# Anomalies score highest, then the two neighbours of the event, then the rest.
SCORE_PERFECT = [0.5, 0.4, 0.3, 0.7, 0.9, 0.8, 0.6, 0.2, 0.1, 0.05]
# Same, but the normal point 0 is ranked second.
SCORE_ONE_FALSE_ALARM = [0.85, 0.4, 0.3, 0.7, 0.9, 0.8, 0.6, 0.2, 0.1, 0.05]


def test_auc_roc():
    # Anomalies score .7 and .35; the 8 normal points score .1 .2 .3 .4 .5 .15 .05 .25.
    # AUC-ROC = fraction of (anomaly, normal) pairs where the anomaly scores higher:
    # .7 beats all 8, .35 beats 6 (not .4 and .5) -> 14/16
    y_true = [0, 0, 0, 1, 0, 0, 1, 0, 0, 0]
    test_score = [0.1, 0.2, 0.3, 0.7, 0.4, 0.5, 0.35, 0.15, 0.05, 0.25]
    assert auc_roc(y_true, test_score) == pytest.approx(14 / 16)


def test_auc_pr_is_average_precision():
    # Same data. From the highest score down: .7 is an anomaly (precision 1, recall 1/2),
    # then .5 and .4 are normal, then .35 is an anomaly (precision 2/4, recall 1).
    # AP = 1/2 * 1 + 1/2 * 2/4 = 0.75
    # (The trapezoidal rule would give 1/2 * 1 + 1/2 * (1/3 + 1/2) / 2 = 0.708.)
    y_true = [0, 0, 0, 1, 0, 0, 1, 0, 0, 0]
    test_score = [0.1, 0.2, 0.3, 0.7, 0.4, 0.5, 0.35, 0.15, 0.05, 0.25]
    assert auc_pr(y_true, test_score) == pytest.approx(0.75)


def test_range_auc():
    # sliding_window = 2: one buffer point on each side (2 // 2), points 3 and 6, with
    # label a = sqrt(1 - 1/2). Positives P = (2 + (2 + 2a)) / 2 = 2 + a, negatives 8 - a.
    # The 250 sampled thresholds are the 10 scores (repeated, which adds no area):
    #   t = .9: TP 1      -> TPR 1/(2+a), FPR 0,           precision 1
    #   t = .8: TP 2      -> TPR 2/(2+a), FPR 0,           precision 1
    #   t = .7: TP 2 + a  -> TPR 1,       FPR (1-a)/(8-a), precision (2+a)/3
    #   lower thresholds keep TPR 1.
    # ROC area = 1 - (1-a)/(8-a) * (1 - (2/(2+a) + 1) / 2) = 1 - (1-a)/(8-a) * a / (2(2+a))
    # PR area (trapezoids from recall 0, precision 1)
    #   = 2/(2+a) * 1 + (1 - 2/(2+a)) * (1 + (2+a)/3) / 2
    a = sqrt(0.5)
    expected_roc = 1 - (1 - a) / (8 - a) * a / (2 * (2 + a))
    expected_pr = 2 / (2 + a) + (1 - 2 / (2 + a)) * (1 + (2 + a) / 3) / 2
    assert range_auc(Y_TRUE, SCORE_PERFECT, 2) == pytest.approx((expected_roc, expected_pr))


def test_vus():
    # sliding_window = 2: buffer sizes 0, 1, 2; sizes 0 and 1 have no buffer point (1 // 2 = 0).
    # Without buffer, P = 2 and 8 negatives:
    #   t = .9 : TP 1, FP 0 -> TPR 1/2, FPR 0,   precision 1
    #   t = .85: TP 1, FP 1 -> TPR 1/2, FPR 1/8, precision 1/2
    #   t = .8 : TP 2, FP 1 -> TPR 1,   FPR 1/8, precision 2/3
    #   lower thresholds keep TPR 1.
    #   ROC area = 1/8 * 1/2 + 7/8 * 1 = 15/16, PR area (step sum) = 1/2 * 1 + 1/2 * 2/3 = 5/6
    # Buffer size 2: in the official 'opt' code a buffer point counts as positive only
    # once it is predicted, which happens after TPR already reached 1: same areas.
    # VUS = mean over the three buffer sizes = (15/16, 5/6)
    assert vus(Y_TRUE, SCORE_ONE_FALSE_ALARM, 2) == pytest.approx((15 / 16, 5 / 6))


def test_vus_of_a_perfect_ranking_is_one():
    # With every anomaly above every other point, TPR reaches 1 at FPR 0 and with
    # precision 1 for every buffer size. (Range-AUC of the same scores is below 1,
    # see test_range_auc, because there the buffer always counts as positive.)
    assert vus(Y_TRUE, SCORE_PERFECT, 2) == pytest.approx((1, 1))


def test_buffer_has_the_same_length_before_and_after_an_event():
    # An older version of the official VUS code put one point less after an event
    # than before it.
    # window 4 -> 2 buffer points on each side of the event at points 3, 4:
    #   before: distance 2, 1 -> sqrt(1 - 2/4), sqrt(1 - 1/4)
    #   after:  distance 1, 2 -> sqrt(1 - 1/4), sqrt(1 - 2/4)
    y_true = np.array([0, 0, 0, 1, 1, 0, 0, 0, 0, 0])
    expected = [0, sqrt(0.5), sqrt(0.75), 1, 1, sqrt(0.75), sqrt(0.5), 0, 0, 0]
    assert _buffer_labels(y_true, [(3, 5)], 4) == pytest.approx(expected)


def test_pate_without_buffer():
    # With e_buffer = d_buffer = 0 there is no partial credit, so PATE is the area under
    # the plain precision-recall curve (trapezoids from recall 0, precision 1):
    #   t = .9 : predicted {4}        precision 1,   recall 1/2
    #   t = .85: predicted {0, 4}     precision 1/2, recall 1/2
    #   t = .8 : predicted {0, 4, 5}  precision 2/3, recall 1
    #   area = 1/2 * 1 + 1/2 * (1/2 + 2/3) / 2 = 19/24
    assert pate(Y_TRUE, SCORE_ONE_FALSE_ALARM, e_buffer=0, d_buffer=0) == pytest.approx(19 / 24)


def test_pate_of_a_perfect_ranking_is_one():
    assert pate(Y_TRUE, SCORE_PERFECT) == pytest.approx(1)


def test_matches_the_official_implementations():
    # Values from the official vus 0.0.6 and PATE 0.1.1, see reference/make_score_reference.py
    path = Path(__file__).parent / "reference" / "score_metrics.json"
    for case in json.loads(path.read_text()):
        y_true = [int(c) for c in case["y_true"]]
        test_score = case["test_score"]
        window = case["sliding_window"]
        expected_range_auc = (case["r_auc_roc"], case["r_auc_pr"])
        expected_vus = (case["vus_roc"], case["vus_pr"])
        assert range_auc(y_true, test_score, window) == pytest.approx(expected_range_auc, abs=1e-12)
        assert vus(y_true, test_score, window) == pytest.approx(expected_vus, abs=1e-12)
        value = pate(y_true, test_score, e_buffer=case["e_buffer"], d_buffer=case["d_buffer"])
        # Exactly equal for PATE (vendored official code with speed-only changes);
        # Range-AUC and VUS are our own code, equal up to rounding.
        assert value == case["pate"]


def test_pate_prints_nothing(capsys):
    # Metrics must not print anything.
    pate(Y_TRUE, SCORE_PERFECT)
    assert capsys.readouterr().out == ""


def test_results_are_plain_floats():
    for metric in ALL_METRICS:
        assert type(metric(Y_TRUE, SCORE_PERFECT)) is float, metric.__name__
    for metric in WINDOW_METRICS:
        assert all(type(value) is float for value in metric(Y_TRUE, SCORE_PERFECT, 2))


def test_invalid_inputs_raise():
    all_anomalies = [1, 1, 1]
    for metric in ALL_METRICS:
        with pytest.raises(ValueError, match="no normal point"):
            metric(all_anomalies, [0.1, 0.2, 0.3])
        with pytest.raises(ValueError, match="no anomaly"):
            metric([0, 0, 0], [0.1, 0.2, 0.3])
        with pytest.raises(ValueError, match="NaN"):
            metric([0, 1, 0], [0.1, np.nan, 0.3])
        # Infinite scores would fail inside scikit-learn or give NaN thresholds
        # inside PATE.
        with pytest.raises(ValueError, match="infinite"):
            metric([0, 1, 0], [0.1, np.inf, 0.3])
    for metric in WINDOW_METRICS:
        with pytest.raises(ValueError, match="no normal point"):
            metric(all_anomalies, [0.1, 0.2, 0.3], 2)
        with pytest.raises(ValueError, match="sliding_window"):
            metric(Y_TRUE, SCORE_PERFECT, -1)
        for bad_window in [2.5, 2.0, True]:
            with pytest.raises(ValueError, match="sliding_window"):
                metric(Y_TRUE, SCORE_PERFECT, bad_window)
    for bad_buffer in [-1, 2.9, np.nan, np.inf]:
        with pytest.raises(ValueError, match="e_buffer"):
            pate(Y_TRUE, SCORE_PERFECT, e_buffer=bad_buffer)


@pytest.mark.parametrize("window", [np.int64(4), np.uint32(4), np.uint64(4)])
def test_numpy_integer_windows_and_buffers_give_the_same_values(window):
    # The event starts at point 1, so start - window // 2 is negative. Unsigned
    # numpy integers used to wrap around there instead.
    y_true = [0, 1, 0, 0]
    test_score = [0.1, 0.9, 0.6, 0.3]
    assert range_auc(y_true, test_score, window) == range_auc(y_true, test_score, 4)
    assert vus(y_true, test_score, window) == vus(y_true, test_score, 4)
    assert pate(y_true, test_score, e_buffer=window, d_buffer=window) == pate(
        y_true, test_score, e_buffer=4, d_buffer=4
    )


def test_pate_rejects_scores_whose_range_overflows():
    # Same ranking, scores scaled close to the float64 limit. The thresholds are
    # interpolated with max - min, which overflows; the official PATE then gives
    # 0.125 instead of 0.25.
    y_true = [0, 0, 1, 0]
    assert pate(y_true, [-1.0, -0.9, 0.9, 1.0], e_buffer=0, d_buffer=0) == 0.25
    with pytest.raises(ValueError, match="too large a range"):
        pate(y_true, [-1e308, -9e307, 9e307, 1e308], e_buffer=0, d_buffer=0)
