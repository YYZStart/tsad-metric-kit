"""
Conversion between 0/1 label vectors and anomaly events.

An event is a half-open interval (start, end): points start, ..., end - 1 are
anomalous, so y[start:end] selects exactly the event. This is the same format
as the affiliation code of Huet et al. (KDD 2022).
"""
import numpy as np

from ._checks import check_binary


def labels_to_events(y):
    """
    List the anomaly events of a 0/1 label vector.

    Returns a list of (start, end) tuples with end excluded,
    e.g. [0, 1, 1, 0, 1] -> [(1, 3), (4, 5)].
    """
    return _find_events(check_binary(y, "y"))


def events_to_labels(events, length):
    """
    Build a 0/1 label vector of the given length from (start, end) events.

    End is excluded, so (1, 3) sets points 1 and 2. Undoes labels_to_events; events
    that touch or overlap, such as (0, 2) and (2, 4), simply become one longer event.
    Raises ValueError if an event is empty or outside [0, length].
    """
    y = np.zeros(length, dtype=int)
    for start, end in events:
        if not 0 <= start < end <= length:
            raise ValueError(f"Event ({start}, {end}) must satisfy 0 <= start < end <= {length}.")
        y[start:end] = 1
    return y


def _find_events(y):
    # labels_to_events without the input check, for callers that already checked y.
    # Padding with 0 on both sides gives every event exactly one rise and one fall,
    # also when it touches the first or last point.
    changes = np.flatnonzero(np.diff(np.concatenate([[0], y, [0]])))
    return [(int(start), int(end)) for start, end in zip(changes[::2], changes[1::2])]
