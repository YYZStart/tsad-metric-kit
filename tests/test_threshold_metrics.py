"""
Tests for tsad_metric_kit.threshold_metrics.

Most hand-worked examples use this series (15 points, two true events):

    index   0 1 2 3 4 5 6 7 8 9 10 11 12 13 14
    y_true  0 0 1 1 1 1 0 0 0 0  1  1  0  0  0    events [2, 6) and [10, 12)
    y_pred  0 1 0 0 1 0 0 0 0 0  0  0  0  1  0    predicted points 1, 4, 13
"""
import json
from pathlib import Path

import numpy as np
import pytest

from tsad_metric_kit import (
    affiliation_f1,
    composite_f1,
    naff_f1,
    pate_f1,
    point_adjusted_f1,
    point_wise_f1,
    uaff_f1,
)
from tsad_metric_kit._vendor.affiliation.generics import convert_vector_to_events
from tsad_metric_kit._vendor.affiliation.metrics import pr_from_events

Y_TRUE = [0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0]
Y_PRED = [0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0]

TUPLE_METRICS = [point_wise_f1, point_adjusted_f1, composite_f1, affiliation_f1, uaff_f1, naff_f1]
ALL_METRICS = TUPLE_METRICS + [pate_f1]


def test_point_wise_f1():
    # TP = {4}, FP = {1, 13}, FN = {2, 3, 5, 10, 11}
    # precision = 1/3, recall = 1/6, F1 = 2 * (1/3) * (1/6) / (1/3 + 1/6) = 2/9
    assert point_wise_f1(Y_TRUE, Y_PRED) == pytest.approx((1 / 3, 1 / 6, 2 / 9))


def test_point_adjusted_f1():
    # Point 4 hits event [2, 6), so points 2, 3, 4, 5 all count as TP.
    # TP = 4, FP = {1, 13} = 2, FN = event [10, 12) = 2
    # precision = 4/6, recall = 4/6, F1 = 2/3
    assert point_adjusted_f1(Y_TRUE, Y_PRED) == pytest.approx((2 / 3, 2 / 3, 2 / 3))


def test_composite_f1():
    # Precision is point-wise: 1/3. Event recall: 1 of 2 events detected = 1/2.
    # F1 = 2 * (1/3) * (1/2) / (1/3 + 1/2) = 2/5
    assert composite_f1(Y_TRUE, Y_PRED) == pytest.approx((1 / 3, 1 / 2, 2 / 5))


def test_hit_on_the_last_point_of_an_event_counts():
    # Treating the inclusive end of an event as exclusive (an easy slicing
    # mistake) would miss this hit and give F1 = 0.
    y_true = [0, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    y_pred = [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    assert point_adjusted_f1(y_true, y_pred) == pytest.approx((1, 1, 1))
    assert composite_f1(y_true, y_pred) == pytest.approx((1, 1, 1))


def test_perfect_prediction_with_one_point_event_at_the_end():
    # The event must be (9, 10). As (9, 8), point-adjust would count fn = -1 and
    # composite would give F1 = 0.
    y = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    for metric in [point_wise_f1, point_adjusted_f1, composite_f1]:
        assert metric(y, y) == pytest.approx((1, 1, 1)), metric.__name__


# Affiliation examples: 10 points and one true event [4, 6). With a single
# event, the affiliation zone of the event is the whole series [0, 10].
Y_TRUE_AFF = [0, 0, 0, 0, 1, 1, 0, 0, 0, 0]
Y_PRED_INSIDE = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
Y_PRED_AFTER = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0]


def test_affiliation_f1_prediction_inside_the_event():
    # The prediction [4, 5] lies inside the event, distance 0, so precision = 1.
    # Recall: for each event point y, the probability that a random point of
    # [0, 10] is farther from y than the prediction is, averaged over y in [4, 6]:
    #   y in [4, 5]: distance 0           -> probability 1
    #   y in [5, 6]: distance d = y - 5   -> probability 1 - 2d/10, mean 0.9
    # recall = (1 + 0.9) / 2 = 0.95, F1 = 2 * 0.95 / 1.95 = 38/39
    assert affiliation_f1(Y_TRUE_AFF, Y_PRED_INSIDE) == pytest.approx((1, 0.95, 38 / 39))


def test_affiliation_f1_prediction_after_the_event():
    # The prediction [6, 7] starts where the event [4, 6] ends.
    # Precision: a predicted point x is at distance d = x - 6 from the event.
    #   A random point of [0, 10] is at least d away from [4, 6] with
    #   probability (8 - 2d) / 10; the mean over x in [6, 7] is (8 - 1) / 10 = 0.7
    # Recall: an event point y is at distance d = 6 - y from the prediction,
    #   probability 1 - 2d/10; the mean over y in [4, 6] is 1 - 2 * 1 / 10 = 0.8
    # F1 = 2 * 0.7 * 0.8 / 1.5 = 1.12 / 1.5
    assert affiliation_f1(Y_TRUE_AFF, Y_PRED_AFTER) == pytest.approx((0.7, 0.8, 1.12 / 1.5))


def test_affiliation_f1_with_two_events_and_one_missed():
    # Two true events, [1, 2) and [4, 7); the prediction is exactly the first one.
    # Each event has its own zone (cut halfway between the events).
    # Precision is averaged over the zones that contain a prediction: only the
    # first zone, where the prediction lies on the event, so precision = 1.
    # Recall is averaged over all true events, whatever their length: 1 for the
    # first event and 0 for the missed one, so recall = (1 + 0) / 2 = 0.5.
    y_true = [0, 1, 0, 0, 1, 1, 1, 0]
    y_pred = [0, 1, 0, 0, 0, 0, 0, 0]
    assert affiliation_f1(y_true, y_pred) == pytest.approx((1.0, 0.5, 2 / 3))


def test_uaff_f1_default_bias():
    # Affiliation precision 0.7 and recall 0.8, see the test above.
    # Anomaly ratio r = 2/10, bias = 1/2 + 1/2 * 0.2**2 = 0.52
    # UAff precision = (0.7 - 0.52) / (1 - 0.52) = 0.375
    # UAff F1 = 2 * 0.375 * 0.8 / (0.375 + 0.8) = 0.6 / 1.175
    assert uaff_f1(Y_TRUE_AFF, Y_PRED_AFTER) == pytest.approx((0.375, 0.8, 0.6 / 1.175))


def test_uaff_f1_is_negative_below_the_bias():
    # bias = 0.8 > 0.7: UAff precision = (0.7 - 0.8) / 0.2 = -0.5
    # F1 = -(2 * 0.5 * 0.8 / 1.3), negative as in SimAD Eq. 11
    assert uaff_f1(Y_TRUE_AFF, Y_PRED_AFTER, bias=0.8) == pytest.approx((-0.5, 0.8, -0.8 / 1.3))


def test_naff_f1():
    # Bias fixed to 0.5: precision = (0.7 - 0.5) / 0.5 = 0.4
    # F1 = 2 * 0.4 * 0.8 / 1.2 = 0.64 / 1.2
    assert naff_f1(Y_TRUE_AFF, Y_PRED_AFTER) == pytest.approx((0.4, 0.8, 0.64 / 1.2))


def test_affiliation_matches_the_official_conversion_on_random_data():
    # The official code turns vectors into events with convert_vector_to_events;
    # tsad_metric_kit uses its own labels_to_events. The results must be identical.
    rng = np.random.default_rng(0)
    for _ in range(20):
        y_true = (rng.random(300) < 0.1).astype(int)
        y_pred = (rng.random(300) < 0.1).astype(int)
        official = pr_from_events(
            convert_vector_to_events(y_pred), convert_vector_to_events(y_true), (0, 300)
        )
        precision, recall, _ = affiliation_f1(y_true, y_pred)
        assert precision == official["precision"]
        assert recall == official["recall"]


def test_affiliation_matches_the_official_values():
    # Values from the official affiliation code (not the vendored copy), see
    # reference/make_affiliation_reference.py: several events of different
    # lengths, missed events, predictions in several zones.
    path = Path(__file__).parent / "reference" / "affiliation.json"
    for case in json.loads(path.read_text()):
        y_true = [int(c) for c in case["y_true"]]
        y_pred = [int(c) for c in case["y_pred"]]
        precision, recall, _ = affiliation_f1(y_true, y_pred)
        # Equal up to rounding: Python 3.12 adds floats in sum() more accurately
        # than Python 3.11, which was used to make the file.
        assert precision == pytest.approx(case["precision"], abs=1e-12)
        assert recall == pytest.approx(case["recall"], abs=1e-12)


def test_pate_f1_late_detection():
    # True event at points 4, 5; prediction at 4, 5, 6 (one point late).
    # With e_buffer = d_buffer = 2, F1 is averaged over e in {0, 2} x d in {0, 2}.
    # d = 0: point 6 is a plain FP. TP = 2, FP = 1 -> precision 2/3, recall 1, F1 0.8
    # d = 2: point 6 is in the delay buffer [6, 7]. Its TP weight is
    #        1 - (|6-4| + |6-5|) / (|7-4| + |7-5|) = 1 - 3/5 = 0.4 and its FP weight 0.6,
    #        so precision = 2.4 / 3 = 0.8, recall 1, F1 = 1.6 / 1.8 = 8/9
    # e does not matter here. Average = (0.8 + 0.8 + 8/9 + 8/9) / 4 = 38/45
    y_pred = [0, 0, 0, 0, 1, 1, 1, 0, 0, 0]
    assert pate_f1(Y_TRUE_AFF, y_pred, e_buffer=2, d_buffer=2) == pytest.approx(38 / 45)


def test_pate_f1_early_detection():
    # Mirror image of the test above: prediction at 3, 4, 5 (one point early).
    # e = 2: point 3 is in the early buffer [2, 3] with TP weight
    #        1 - (|4-3| + |5-3|) / (|4-2| + |5-2|) = 0.4, so F1 = 8/9 again;
    # e = 0: F1 = 0.8. Average = 38/45
    y_pred = [0, 0, 0, 1, 1, 1, 0, 0, 0, 0]
    assert pate_f1(Y_TRUE_AFF, y_pred, e_buffer=2, d_buffer=2) == pytest.approx(38 / 45)


def test_pate_f1_matches_the_official_implementation():
    # Values computed with the official PATE 0.1.1, see reference/make_pate_reference.py
    path = Path(__file__).parent / "reference" / "pate_f1.json"
    for case in json.loads(path.read_text()):
        y_true = [int(c) for c in case["y_true"]]
        y_pred = [int(c) for c in case["y_pred"]]
        value = pate_f1(y_true, y_pred, e_buffer=case["e_buffer"], d_buffer=case["d_buffer"])
        # Exactly equal: the vendored PATE only has speed-only changes.
        assert value == case["pate_f1"]


def test_no_prediction_gives_zeros():
    # Predicting nothing must give zeros, not a ZeroDivisionError.
    y_pred = np.zeros(len(Y_TRUE), dtype=int)
    for metric in TUPLE_METRICS:
        assert metric(Y_TRUE, y_pred) == (0.0, 0.0, 0.0), metric.__name__
    assert pate_f1(Y_TRUE, y_pred) == 0.0


def test_predict_everything():
    # All 15 points predicted: TP = 6, FP = 9 -> precision 0.4, recall 1,
    # F1 = 2 * 0.4 / 1.4 = 4/7. Point-adjust and composite give the same here.
    y_pred = np.ones(len(Y_TRUE), dtype=int)
    for metric in [point_wise_f1, point_adjusted_f1, composite_f1]:
        assert metric(Y_TRUE, y_pred) == pytest.approx((0.4, 1, 4 / 7)), metric.__name__


def test_results_are_plain_floats():
    for metric in TUPLE_METRICS:
        assert all(type(value) is float for value in metric(Y_TRUE, Y_PRED)), metric.__name__
    assert type(pate_f1(Y_TRUE, Y_PRED)) is float


def test_accepts_bool_and_float_inputs():
    expected = point_wise_f1(Y_TRUE, Y_PRED)
    assert point_wise_f1(Y_TRUE, np.array(Y_PRED, dtype=bool)) == expected
    assert point_wise_f1(np.array(Y_TRUE, dtype=float), np.array(Y_PRED, dtype=float)) == expected


def test_y_true_without_anomaly_raises():
    y_true = np.zeros(10, dtype=int)
    y_pred = np.zeros(10, dtype=int)
    y_pred[3] = 1
    for metric in ALL_METRICS:
        with pytest.raises(ValueError, match="no anomaly"):
            metric(y_true, y_pred)


def test_invalid_inputs_raise():
    for metric in ALL_METRICS:
        with pytest.raises(ValueError, match="same length"):
            metric([0, 1, 1], [0, 1])
        with pytest.raises(ValueError, match="only 0 and 1"):
            metric([0, 1, 1], [0, 0.5, 1])
        with pytest.raises(ValueError, match="1-D"):
            metric([[0, 1], [1, 0]], [[0, 1], [1, 0]])
    with pytest.raises(ValueError, match="bias"):
        uaff_f1(Y_TRUE, Y_PRED, bias=1.0)
    # Buffers must be integers: NaN, inf or 2.9 used to give silently wrong results.
    for bad_buffer in [-1, 2.9, np.nan, np.inf, True]:
        with pytest.raises(ValueError, match="e_buffer"):
            pate_f1(Y_TRUE, Y_PRED, e_buffer=bad_buffer)
        with pytest.raises(ValueError, match="d_buffer"):
            pate_f1(Y_TRUE, Y_PRED, d_buffer=bad_buffer)


def test_uaff_f1_when_every_point_is_an_anomaly():
    # The default bias would be 1/2 + 1/2 * 1**2 = 1, which leaves UAff undefined,
    # so a clear error asks for an explicit bias.
    with pytest.raises(ValueError, match="Pass bias explicitly"):
        uaff_f1([1, 1, 1, 1], [1, 1, 1, 1])
    # Perfect prediction with bias 0.5: (1 - 0.5) / 0.5 = 1
    assert uaff_f1([1, 1, 1, 1], [1, 1, 1, 1], bias=0.5) == (1.0, 1.0, 1.0)


def test_uaff_f1_predicting_nothing_when_every_point_is_an_anomaly():
    # Predicting nothing gives zeros, as for the other metrics, before the
    # default bias (undefined here, see the test above) is needed.
    assert uaff_f1([1, 1, 1], [0, 0, 0]) == (0.0, 0.0, 0.0)
    # A wrong explicit bias is still an error.
    with pytest.raises(ValueError, match="bias"):
        uaff_f1([1, 1, 1], [0, 0, 0], bias=1.0)


@pytest.mark.parametrize("buffer", [np.int64(2), np.uint32(2), np.uint64(2)])
def test_pate_f1_accepts_numpy_integer_buffers(buffer):
    value = pate_f1(Y_TRUE, Y_PRED, e_buffer=buffer, d_buffer=buffer)
    assert value == pate_f1(Y_TRUE, Y_PRED, e_buffer=2, d_buffer=2)
