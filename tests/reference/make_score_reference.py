"""
Write score_metrics.json with values from the official VUS and PATE code.

Run in a separate environment with the official packages installed
(PATE 0.1.1 needs Python <= 3.11 and scikit-learn < 1.8):

    pip install PATE==0.1.1 tqdm
    pip install --no-deps vus==0.0.6
    python tests/reference/make_score_reference.py

vus.metrics.get_metrics cannot be imported without its heavy dependencies
(matplotlib, arch, tensorflow, ...), so this script calls the two functions that
get_metrics uses: metricor().RangeAUC for metric="range_auc" and
metricor().RangeAUC_volume_opt for metric="vus" (version="opt", thre=250).
"""
import json
from pathlib import Path

import numpy as np
from pate.PATE_metric import PATE
from vus.utils.metrics import metricor

# length, number of events, max event length, lag of the score, sliding_window,
# e_buffer, d_buffer
CONFIGS = [
    (30, 1, 5, 0, 2, 100, 100),
    (30, 2, 4, 1, 3, 2, 2),
    (120, 3, 15, -3, 10, 100, 100),
    (120, 4, 10, 2, 0, 5, 10),
    (120, 3, 20, 5, 1, 0, 0),
    (400, 4, 30, -8, 25, 100, 100),
    (400, 6, 20, 0, 50, 20, 20),
    (400, 2, 60, 10, 4, 100, 100),
    (800, 5, 40, 4, 30, 100, 100),
    (800, 8, 25, -2, 16, 10, 0),
]


def random_labels(rng, length, n_events, max_event_length):
    y = np.zeros(length, dtype=int)
    for start in rng.choice(length - max_event_length, size=n_events, replace=False):
        y[start:start + rng.integers(1, max_event_length + 1)] = 1
    return y


def random_scores(rng, y_true, lag):
    # Noise plus a shifted copy of the labels, rounded so that some scores tie.
    return np.round(rng.random(len(y_true)) + 0.7 * np.roll(y_true, lag), 4)


rng = np.random.default_rng(0)
cases = []
for length, n_events, max_len, lag, window, e_buffer, d_buffer in CONFIGS:
    y_true = random_labels(rng, length, n_events, max_len)
    test_score = random_scores(rng, y_true, lag)
    labels = y_true.astype(float)
    r_auc_roc, r_auc_pr, _, _, _ = metricor().RangeAUC(
        labels=labels, score=test_score, window=window, plot_ROC=True
    )
    *_, vus_roc, vus_pr = metricor().RangeAUC_volume_opt(
        labels_original=labels, score=test_score, windowSize=window, thre=250
    )
    pate = PATE(y_true, test_score, e_buffer=e_buffer, d_buffer=d_buffer, binary_scores=False)
    cases.append({
        "y_true": "".join(str(v) for v in y_true),
        "test_score": test_score.tolist(),
        "sliding_window": window,
        "e_buffer": e_buffer,
        "d_buffer": d_buffer,
        "r_auc_roc": float(r_auc_roc),
        "r_auc_pr": float(r_auc_pr),
        "vus_roc": float(vus_roc),
        "vus_pr": float(vus_pr),
        "pate": float(pate),
    })

Path(__file__).with_name("score_metrics.json").write_text(json.dumps(cases, indent=1) + "\n")
print(f"wrote {len(cases)} cases")
