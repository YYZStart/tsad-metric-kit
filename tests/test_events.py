import numpy as np
import pytest

from tsad_metric_kit import events_to_labels, labels_to_events


def test_labels_to_events():
    # Events are half-open (start, end): y[start:end] is exactly the event.
    assert labels_to_events([0, 1, 1, 0, 0, 1, 0]) == [(1, 3), (5, 6)]


def test_event_at_the_end_keeps_its_last_point():
    # An event touching the end of the series keeps its last point.
    assert labels_to_events([0, 1, 1, 0, 0, 1, 1]) == [(1, 3), (5, 7)]
    assert labels_to_events([0, 0, 1]) == [(2, 3)]


def test_event_at_the_start_and_whole_series():
    assert labels_to_events([1, 1, 0, 0]) == [(0, 2)]
    assert labels_to_events([1, 1, 1]) == [(0, 3)]


def test_no_event():
    assert labels_to_events([0, 0, 0]) == []


def test_round_trip():
    y = np.array([1, 0, 0, 1, 1, 0, 1, 1, 1])
    events = labels_to_events(y)
    assert events == [(0, 1), (3, 5), (6, 9)]
    assert np.array_equal(events_to_labels(events, len(y)), y)


def test_events_that_touch_become_one_event():
    assert labels_to_events(events_to_labels([(0, 2), (2, 4)], 5)) == [(0, 4)]


def test_events_cover_exactly_the_anomalies_on_random_labels():
    rng = np.random.default_rng(0)
    y = (rng.random(200) < 0.3).astype(int)
    events = labels_to_events(y)
    for start, end in events:
        assert y[start:end].all()
        assert start == 0 or y[start - 1] == 0
        assert end == len(y) or y[end] == 0
    assert sum(end - start for start, end in events) == y.sum()


def test_accepts_bool_and_float_labels():
    assert labels_to_events(np.array([False, True, True])) == [(1, 3)]
    assert labels_to_events(np.array([0.0, 1.0, 0.0])) == [(1, 2)]


def test_invalid_input():
    with pytest.raises(ValueError, match="1-D"):
        labels_to_events([[0, 1], [1, 0]])
    with pytest.raises(ValueError, match="only 0 and 1"):
        labels_to_events([0, 2, 1])
    with pytest.raises(ValueError, match="only 0 and 1"):
        labels_to_events([0, np.nan, 1])
    with pytest.raises(ValueError, match="0 <= start < end"):
        events_to_labels([(3, 2)], 5)
    with pytest.raises(ValueError, match="0 <= start < end"):
        events_to_labels([(3, 6)], 5)
