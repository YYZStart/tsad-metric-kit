import numpy as np
import pytest

from tsad_metric_kit import (
    affiliation_f1,
    auc_pr,
    auc_roc,
    best_composite_f1_threshold,
    best_point_adjusted_f1_threshold,
    best_point_wise_f1_threshold,
    composite_f1,
    evaluate,
    naff_f1,
    pate,
    pate_f1,
    percentile_threshold,
    point_adjusted_f1,
    point_wise_f1,
    range_auc,
    top_k_threshold,
    uaff_f1,
    vus,
)

# Same data as test_best_composite_f1_threshold in test_thresholds.py.
Y_TRUE = [0, 1, 1, 0, 0, 0, 1, 0, 0, 0]
TEST_SCORE = [0.1, 0.5, 0.2, 0.3, 0.1, 0.1, 0.7, 0.2, 0.1, 0.1]
# 0.00, 0.01, ..., 1.00: the 97th percentile is 0.97, above every test score.
TRAIN_SCORE = np.arange(101) / 100

THRESHOLD_METRICS = {
    "point_wise_f1": point_wise_f1,
    "point_adjusted_f1": point_adjusted_f1,
    "composite_f1": composite_f1,
    "affiliation_f1": affiliation_f1,
    "uaff_f1": uaff_f1,
    "naff_f1": naff_f1,
    "pate_f1": pate_f1,
}


def test_result_structure():
    results = evaluate(Y_TRUE, TEST_SCORE, sliding_window=2)
    assert list(results) == [
        "best_point_wise_f1",
        "best_point_adjusted_f1",
        "best_composite_f1",
        "top_k",
        "threshold_free",
    ]
    for name in ["best_point_wise_f1", "best_point_adjusted_f1", "best_composite_f1", "top_k"]:
        assert list(results[name]) == ["threshold"] + list(THRESHOLD_METRICS)
    assert list(results["threshold_free"]) == [
        "auc_roc", "auc_pr", "r_auc_roc", "r_auc_pr", "vus_roc", "vus_pr", "pate"
    ]
    assert "train_percentile" in evaluate(Y_TRUE, TEST_SCORE, 2, train_score=TRAIN_SCORE)


def test_values_match_the_individual_functions():
    results = evaluate(Y_TRUE, TEST_SCORE, sliding_window=2, train_score=TRAIN_SCORE)
    thresholds = {
        "best_point_wise_f1": best_point_wise_f1_threshold(Y_TRUE, TEST_SCORE),
        "best_point_adjusted_f1": best_point_adjusted_f1_threshold(Y_TRUE, TEST_SCORE),
        "best_composite_f1": best_composite_f1_threshold(Y_TRUE, TEST_SCORE),
        "top_k": top_k_threshold(Y_TRUE, TEST_SCORE),
        "train_percentile": percentile_threshold(TRAIN_SCORE),
    }
    for name, threshold in thresholds.items():
        y_pred = (np.array(TEST_SCORE) >= threshold).astype(int)
        assert results[name]["threshold"] == threshold
        for metric_name, metric in THRESHOLD_METRICS.items():
            assert results[name][metric_name] == metric(Y_TRUE, y_pred), (name, metric_name)
    expected_range_auc = range_auc(Y_TRUE, TEST_SCORE, 2)
    expected_vus = vus(Y_TRUE, TEST_SCORE, 2)
    assert results["threshold_free"] == {
        "auc_roc": auc_roc(Y_TRUE, TEST_SCORE),
        "auc_pr": auc_pr(Y_TRUE, TEST_SCORE),
        "r_auc_roc": expected_range_auc[0],
        "r_auc_pr": expected_range_auc[1],
        "vus_roc": expected_vus[0],
        "vus_pr": expected_vus[1],
        "pate": pate(Y_TRUE, TEST_SCORE),
    }


def test_hand_checked_entries():
    results = evaluate(Y_TRUE, TEST_SCORE, sliding_window=2, train_score=TRAIN_SCORE)
    # Best composite threshold .5 flags points 1 and 6: both events, no false alarm.
    assert results["best_composite_f1"]["threshold"] == 0.5
    assert results["best_composite_f1"]["composite_f1"] == pytest.approx((1, 1, 1))
    # The train percentile 0.97 is above every test score: nothing is predicted,
    # so every metric is 0 (see the conventions in threshold_metrics.py).
    assert results["train_percentile"]["threshold"] == pytest.approx(0.97)
    assert results["train_percentile"]["point_wise_f1"] == (0.0, 0.0, 0.0)
    assert results["train_percentile"]["pate_f1"] == 0.0


def test_invalid_inputs_raise():
    with pytest.raises(ValueError, match="no normal point"):
        evaluate([1, 1, 1], [0.1, 0.2, 0.3], sliding_window=2)
    with pytest.raises(ValueError, match="no anomaly"):
        evaluate([0, 0, 0], [0.1, 0.2, 0.3], sliding_window=2)
    with pytest.raises(ValueError, match="sliding_window"):
        evaluate(Y_TRUE, TEST_SCORE, sliding_window=-1)
    with pytest.raises(ValueError, match="train_score"):
        evaluate(Y_TRUE, TEST_SCORE, sliding_window=2, train_score=[])
