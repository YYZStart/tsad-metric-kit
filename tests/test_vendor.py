"""
Checks on the changes made to the vendored code (see tsad_metric_kit/_vendor/README.md).
"""
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

from tsad_metric_kit._vendor.pate.PATE_metric import PATE, _binary_clf_curve

VENDOR_DIR = Path(__file__).parents[1] / "tsad_metric_kit" / "_vendor"


def sklearn_binary_clf_curve(y_true, y_score, sample_weight=None):
    # Before 1.8, scikit-learn has the private function the PATE code used;
    # from 1.8 on, the public confusion_matrix_at_thresholds replaces it.
    from sklearn import metrics
    from sklearn.metrics import _ranking

    if hasattr(_ranking, "_binary_clf_curve"):
        return _ranking._binary_clf_curve(y_true, y_score, sample_weight=sample_weight)
    _, fps, _, tps, thresholds = metrics.confusion_matrix_at_thresholds(
        y_true, y_score, sample_weight=sample_weight
    )
    return fps, tps, thresholds


def test_binary_clf_curve_matches_scikit_learn():
    rng = np.random.default_rng(0)
    y_true = (rng.random(500) < 0.2).astype(int)
    y_score = np.round(rng.random(500), 2)  # rounding creates tied scores
    ours = _binary_clf_curve(y_true, y_score)
    expected = sklearn_binary_clf_curve(y_true, y_score)
    for a, b in zip(ours, expected):
        assert np.array_equal(a, b)

    # Weights, including zero weights, which scikit-learn ignores.
    weight = rng.random(500)
    weight[rng.random(500) < 0.2] = 0
    ours = _binary_clf_curve(y_true, y_score, sample_weight=weight)
    expected = sklearn_binary_clf_curve(y_true, y_score, sample_weight=weight)
    for a, b in zip(ours, expected):
        assert np.allclose(a, b)


def test_sped_up_pate_gives_exactly_the_official_results():
    # The PATE copy has speed-only changes (see _vendor/README.md). Where the official
    # package is installed (it needs Python <= 3.11 and scikit-learn < 1.8, see
    # tests/reference), the results must be identical to the last bit.
    official = pytest.importorskip("pate.PATE_metric")
    rng = np.random.default_rng(0)
    buffers = [(100, 100), (0, 0), (3, 7), (10, 1), (2, 2)]
    for case in range(100):
        n = int(rng.choice([15, 40, 200]))
        y_true = np.zeros(n, dtype=int)
        for _ in range(int(rng.integers(1, 8))):
            start = int(rng.integers(0, n - 1))
            y_true[start:start + int(rng.integers(1, n // 5 + 2))] = 1
        score = rng.random(n) + rng.uniform(0, 1) * np.roll(y_true, int(rng.integers(-5, 6)))
        e_buffer, d_buffer = buffers[case % len(buffers)]
        y_pred = (score >= np.quantile(score, 0.7)).astype(int)
        for values, binary in [(y_pred, True), (score, False)]:
            if not binary and case % 5 != 0:
                continue  # the continuous version is slower, test fewer cases
            settings = dict(e_buffer=e_buffer, d_buffer=d_buffer, binary_scores=binary)
            assert PATE(y_true, values, **settings) == official.PATE(y_true, values, **settings)


def test_import_does_not_change_logging():
    # Regression: the original PATE_utils called logging.basicConfig on import.
    code = "import logging, tsad_metric_kit; print(len(logging.getLogger().handlers))"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "0"


def test_vendored_code_compiles_without_warnings():
    # Docstrings with LaTeX in the affiliation code gave SyntaxWarning on Python 3.12.
    for path in VENDOR_DIR.rglob("*.py"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
