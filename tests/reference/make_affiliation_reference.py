"""
Write affiliation.json with values from the official affiliation code.

The official code is not on PyPI. Download it at the commit that was vendored
(see tsad_metric_kit/_vendor/README.md) and put the repository folder on the path:

    git clone https://github.com/ahstat/affiliation-metrics-py
    git -C affiliation-metrics-py checkout 8d8449858096bbade6a6e70848d05c9cc9b846fe
    PYTHONPATH=affiliation-metrics-py python tests/reference/make_affiliation_reference.py

The official vector-to-events conversion is used, so neither the conversion nor
the metric of tsad-metric-kit is involved in these values. Inputs are saved as
strings of 0/1, as in make_pate_reference.py.
"""
import json
from pathlib import Path

import numpy as np
from affiliation.generics import convert_vector_to_events
from affiliation.metrics import pr_from_events

# Small cases where wrong zone bounds, wrong averages or wrong integrals change
# the result (the first one is worked out by hand in test_threshold_metrics.py).
HAND_PICKED = [
    ("01001110", "01000000"),
    ("101", "111"),
    ("11011", "00101"),
    ("1000000001", "0000110000"),
    ("0011000000111110000", "0000000000000000011"),
]

# length, number of events, max event length, shift of the prediction,
# fraction of flipped prediction points
CONFIGS = [
    (50, 3, 5, 1, 0.05),
    (50, 3, 5, -2, 0.0),
    (100, 5, 10, 0, 0.0),
    (200, 4, 15, 3, 0.02),
    (200, 6, 10, -8, 0.05),
    (200, 8, 3, 0, 0.1),
    (500, 5, 40, 15, 0.01),
    (500, 10, 20, -5, 0.03),
    (1000, 10, 50, 20, 0.005),
    (1000, 20, 10, 0, 0.02),
]


def random_labels(rng, length, n_events, max_event_length):
    y = np.zeros(length, dtype=int)
    for start in rng.choice(length - max_event_length, size=n_events, replace=False):
        y[start:start + rng.integers(1, max_event_length + 1)] = 1
    return y


def random_prediction(rng, y_true, shift, flip_rate):
    # A shifted copy of the labels with some points flipped. Some events are
    # then missed (empty zones) and some predictions reach into other zones.
    y_pred = np.roll(y_true, shift)
    flip = rng.random(len(y_true)) < flip_rate
    y_pred[flip] = 1 - y_pred[flip]
    return y_pred


def sparse_prediction(rng, y_true):
    # Only a few predicted points: most zones get no prediction.
    y_pred = np.zeros(len(y_true), dtype=int)
    y_pred[rng.choice(len(y_true), size=3, replace=False)] = 1
    return y_pred


def to_string(y):
    return "".join(str(v) for v in y)


rng = np.random.default_rng(0)
pairs = [(np.array([int(c) for c in t]), np.array([int(c) for c in p])) for t, p in HAND_PICKED]
for length, n_events, max_len, shift, flip_rate in CONFIGS:
    y_true = random_labels(rng, length, n_events, max_len)
    pairs.append((y_true, random_prediction(rng, y_true, shift, flip_rate)))
    pairs.append((y_true, sparse_prediction(rng, y_true)))

cases = []
for y_true, y_pred in pairs:
    assert y_true.any() and y_pred.any()
    result = pr_from_events(
        convert_vector_to_events(y_pred), convert_vector_to_events(y_true), (0, len(y_true))
    )
    cases.append({
        "y_true": to_string(y_true),
        "y_pred": to_string(y_pred),
        "precision": float(result["precision"]),
        "recall": float(result["recall"]),
    })

Path(__file__).with_name("affiliation.json").write_text(json.dumps(cases, indent=1) + "\n")
print(f"wrote {len(cases)} cases")
