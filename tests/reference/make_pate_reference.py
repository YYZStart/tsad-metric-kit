"""
Write pate_f1.json with values from the official PATE implementation.

Run in a separate environment with the official package installed
(PATE 0.1.1 needs Python <= 3.11 and scikit-learn < 1.8):

    pip install PATE==0.1.1
    python tests/reference/make_pate_reference.py

Inputs are saved in the JSON file as strings of 0/1, so the tests do not depend
on numpy's random generator giving the same numbers in another numpy version.
"""
import json
from pathlib import Path

import numpy as np
from pate.PATE_metric import PATE

# length, number of events, max event length, shift of the prediction,
# fraction of flipped prediction points, e_buffer, d_buffer
CONFIGS = [
    (50, 2, 5, 1, 0.05, 100, 100),
    (50, 2, 5, -2, 0.0, 3, 3),
    (200, 4, 15, 3, 0.02, 100, 100),
    (200, 4, 15, -5, 0.02, 10, 20),
    (200, 4, 15, 0, 0.1, 0, 0),
    (200, 6, 10, 8, 0.0, 20, 0),
    (500, 5, 40, -10, 0.01, 100, 100),
    (500, 5, 40, 15, 0.03, 30, 10),
    (500, 8, 20, 0, 0.2, 0, 50),
    (1000, 10, 50, 20, 0.005, 100, 100),
]


def random_labels(rng, length, n_events, max_event_length):
    y = np.zeros(length, dtype=int)
    for start in rng.choice(length - max_event_length, size=n_events, replace=False):
        y[start:start + rng.integers(1, max_event_length + 1)] = 1
    return y


def random_prediction(rng, y_true, shift, flip_rate):
    # A shifted copy of the labels with some points flipped: early, late,
    # partial and false detections all appear.
    y_pred = np.roll(y_true, shift)
    flip = rng.random(len(y_true)) < flip_rate
    y_pred[flip] = 1 - y_pred[flip]
    return y_pred


def to_string(y):
    return "".join(str(v) for v in y)


rng = np.random.default_rng(0)
cases = []
for length, n_events, max_len, shift, flip_rate, e_buffer, d_buffer in CONFIGS:
    y_true = random_labels(rng, length, n_events, max_len)
    y_pred = random_prediction(rng, y_true, shift, flip_rate)
    value = PATE(y_true, y_pred, e_buffer=e_buffer, d_buffer=d_buffer, binary_scores=True)
    cases.append({
        "y_true": to_string(y_true),
        "y_pred": to_string(y_pred),
        "e_buffer": e_buffer,
        "d_buffer": d_buffer,
        "pate_f1": float(value),
    })

Path(__file__).with_name("pate_f1.json").write_text(json.dumps(cases, indent=1) + "\n")
print(f"wrote {len(cases)} cases")
