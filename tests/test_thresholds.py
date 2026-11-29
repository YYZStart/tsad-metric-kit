import numpy as np
import pytest

from tsad_metric_kit import (
    best_composite_f1_threshold,
    best_point_adjusted_f1_threshold,
    best_point_wise_f1_threshold,
    composite_f1,
    percentile_threshold,
    point_adjusted_f1,
    point_wise_f1,
    top_k_threshold,
)

BEST_F1_SEARCHES = [
    (best_point_wise_f1_threshold, point_wise_f1),
    (best_point_adjusted_f1_threshold, point_adjusted_f1),
    (best_composite_f1_threshold, composite_f1),
]


def predict(test_score, threshold):
    return (np.asarray(test_score) >= threshold).astype(int)


def test_best_point_wise_f1_threshold():
    # index   0   1   2   3   4   5   6   7
    # y_true  0   0   0   0   1   1   0   0
    # score  .1  .2  .3  .4  .8  .9  .5  .6
    # Threshold .8 flags exactly points 4 and 5: TP 2, FP 0, FN 0, F1 = 1.
    # Any lower threshold adds a false positive, any higher one misses point 4.
    # Predicting with '>' instead of '>=' would miss point 4 (F1 0.67).
    y_true = [0, 0, 0, 0, 1, 1, 0, 0]
    test_score = [0.1, 0.2, 0.3, 0.4, 0.8, 0.9, 0.5, 0.6]
    threshold = best_point_wise_f1_threshold(y_true, test_score)
    assert threshold == 0.8
    assert point_wise_f1(y_true, predict(test_score, threshold)) == pytest.approx((1, 1, 1))


def test_best_point_adjusted_f1_threshold():
    # index   0  1  2  3  4  5  6  7  8  9 10 11
    # y_true  0  1  1  0  0  0  0  1  1  1  1  0    events A = [1, 3), B = [7, 11)
    # score  .1 .9 .8 .5 .5 .1 .1 .3 .2 .2 .2 .1    highest score: A .9, B .3
    # F1 = 2TP / (TP + FP + 6), with 6 true anomalies:
    #   t = .9 or .8: A detected, TP 2, FP 0 -> 4/8   = 0.5
    #   t = .5      : A detected, TP 2, FP 2 -> 4/10  = 0.4
    #   t = .3 or .2: A and B,    TP 6, FP 2 -> 12/14 = 6/7  (best; highest is .3)
    #   t = .1      : A and B,    TP 6, FP 6 -> 12/18 = 2/3
    y_true = [0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0]
    test_score = [0.1, 0.9, 0.8, 0.5, 0.5, 0.1, 0.1, 0.3, 0.2, 0.2, 0.2, 0.1]
    threshold = best_point_adjusted_f1_threshold(y_true, test_score)
    assert threshold == 0.3
    assert point_adjusted_f1(y_true, predict(test_score, threshold))[2] == pytest.approx(6 / 7)


def test_best_composite_f1_threshold():
    # index   0  1  2  3  4  5  6  7  8  9
    # y_true  0  1  1  0  0  0  1  0  0  0    events [1, 3) and [6, 7)
    # score  .1 .5 .2 .3 .1 .1 .7 .2 .1 .1
    #   t = .7: flags {6}              precision 1,    event recall 1/2 -> F1 2/3
    #   t = .5: flags {1, 6}           precision 1,    event recall 1   -> F1 1  (best)
    #   t = .3: flags {1, 3, 6}        precision 2/3,  event recall 1   -> F1 0.8
    #   t = .2: flags {1, 2, 3, 6, 7}  precision 3/5,  event recall 1   -> F1 0.75
    #   t = .1: all 10 points          precision 3/10, event recall 1   -> F1 6/13
    y_true = [0, 1, 1, 0, 0, 0, 1, 0, 0, 0]
    test_score = [0.1, 0.5, 0.2, 0.3, 0.1, 0.1, 0.7, 0.2, 0.1, 0.1]
    threshold = best_composite_f1_threshold(y_true, test_score)
    assert threshold == 0.5
    assert composite_f1(y_true, predict(test_score, threshold)) == pytest.approx((1, 1, 1))


def test_tied_best_f1_returns_the_highest_threshold():
    # One true event [0, 2). Thresholds .7 and .4 both give composite F1 0.4:
    #   t = .7: flags {0, 3, 7, 8}, 1 of them anomalous -> precision 1/4, recall 1, F1 0.4
    #   t = .4: flags 8 points, 2 of them anomalous     -> precision 2/8, recall 1, F1 0.4
    # The highest tied threshold, .7, is returned.
    y_true = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    test_score = [0.7, 0.4, 0.1, 0.7, 0.5, 0.3, 0.5, 0.9, 0.9, 0.4]
    assert best_composite_f1_threshold(y_true, test_score) == 0.7


def brute_force_best(metric, y_true, test_score):
    # Try every distinct score; return the best F1 and the highest threshold reaching it.
    results = [(metric(y_true, predict(test_score, t))[2], t) for t in np.unique(test_score)]
    best_f1 = max(f1 for f1, _ in results)
    # The metric functions compute F1 from P and R, so equal F1 values can differ
    # in the last digit; hence the tolerance.
    highest = max(t for f1, t in results if abs(f1 - best_f1) < 1e-12)
    return best_f1, highest


def test_best_f1_thresholds_match_brute_force_on_random_data():
    rng = np.random.default_rng(0)
    for case in range(300):
        n = int(rng.integers(5, 60))
        y_true = (rng.random(n) < rng.uniform(0.05, 0.5)).astype(int)
        y_true[rng.integers(n)] = 1
        test_score = rng.random(n) + rng.uniform(0, 1) * y_true
        if case % 2 == 1:
            test_score = np.round(test_score, 1)  # many tied scores
        for search, metric in BEST_F1_SEARCHES:
            threshold = search(y_true, test_score)
            best_f1, highest = brute_force_best(metric, y_true, test_score)
            f1 = metric(y_true, predict(test_score, threshold))[2]
            assert f1 == pytest.approx(best_f1, abs=1e-12)
            assert threshold == highest, search.__name__


def test_best_f1_thresholds_are_scores_and_repeatable():
    # No random sampling: the same input always gives the same threshold.
    rng = np.random.default_rng(1)
    y_true = np.zeros(5000, dtype=int)
    y_true[1000:1100] = 1
    y_true[3000:3020] = 1
    test_score = rng.random(5000) + 0.5 * y_true
    for search, _ in BEST_F1_SEARCHES:
        threshold = search(y_true, test_score)
        assert threshold in test_score
        assert search(y_true, test_score) == threshold


def test_top_k_threshold():
    # Scores .1 .9 .3 .7 .5 with 2 anomalies: k = 2, threshold = 2nd highest score = .7,
    # which flags exactly 2 points.
    y_true = [0, 1, 0, 1, 0]
    test_score = [0.1, 0.9, 0.3, 0.7, 0.5]
    assert top_k_threshold(y_true, test_score) == 0.7
    assert predict(test_score, 0.7).sum() == 2
    assert top_k_threshold(y_true, test_score, k=3) == 0.5


def test_top_k_threshold_with_ties_flags_more_than_k():
    # The 2nd highest score .7 appears twice, so 3 points are flagged.
    test_score = [0.1, 0.9, 0.7, 0.7, 0.5]
    threshold = top_k_threshold([0, 1, 0, 1, 0], test_score)
    assert threshold == 0.7
    assert predict(test_score, threshold).sum() == 3


def test_top_k_flags_exactly_k_points_when_scores_are_distinct():
    rng = np.random.default_rng(2)
    for _ in range(50):
        n = int(rng.integers(10, 1000))
        y_true = (rng.random(n) < 0.1).astype(int)
        y_true[0] = 1
        test_score = rng.random(n)
        threshold = top_k_threshold(y_true, test_score)
        assert predict(test_score, threshold).sum() == y_true.sum()


def test_percentile_threshold():
    # The 97th percentile of 0, 1, ..., 100 is exactly 97 (97 is also the default q).
    # For [1, 2, 3, 4] at q = 50, linear interpolation gives 2.5.
    assert percentile_threshold(np.arange(101)) == 97.0
    assert percentile_threshold([1, 2, 3, 4], q=50) == 2.5


def test_percentile_threshold_flags_about_3_percent_of_similar_data():
    rng = np.random.default_rng(3)
    threshold = percentile_threshold(rng.standard_normal(100_000))
    flagged = predict(rng.standard_normal(100_000), threshold).mean()
    assert flagged == pytest.approx(0.03, abs=0.003)


def test_invalid_inputs_raise():
    searches = [search for search, _ in BEST_F1_SEARCHES] + [top_k_threshold]
    for search in searches:
        with pytest.raises(ValueError, match="NaN"):
            search([0, 1, 0], [0.1, np.nan, 0.3])
        with pytest.raises(ValueError, match="infinite"):
            search([0, 1, 0], [0.1, np.inf, 0.3])
        with pytest.raises(ValueError, match="same length"):
            search([0, 1, 0], [0.1, 0.2])
        with pytest.raises(ValueError, match="no anomaly"):
            search([0, 0, 0], [0.1, 0.2, 0.3])
        with pytest.raises(ValueError, match="1-D"):
            search([0, 1, 0], [[0.1, 0.2, 0.3]])
    with pytest.raises(ValueError, match="k must be"):
        top_k_threshold([0, 1, 0], [0.1, 0.2, 0.3], k=0)
    with pytest.raises(ValueError, match="k must be"):
        top_k_threshold([0, 1, 0], [0.1, 0.2, 0.3], k=4)
    for bad_k in [2.0, np.float64(2), True]:
        with pytest.raises(ValueError, match="k must be"):
            top_k_threshold([0, 1, 0], [0.1, 0.2, 0.3], k=bad_k)
    with pytest.raises(ValueError, match="q must be"):
        percentile_threshold([1, 2, 3], q=101)
    with pytest.raises(ValueError, match="empty"):
        percentile_threshold([])
    with pytest.raises(ValueError, match="NaN"):
        percentile_threshold([1, np.nan, 3])
    # An infinite training score would make the threshold NaN.
    with pytest.raises(ValueError, match="infinite"):
        percentile_threshold([0, 0.1, 0.2, np.inf])


@pytest.mark.parametrize("k", [np.int64(2), np.uint32(2), np.uint64(2)])
def test_top_k_threshold_accepts_numpy_integers(k):
    # Unsigned numpy integers used to wrap around in -k (index 4294967294).
    assert top_k_threshold([0, 1, 0, 0], [0.1, 0.9, 0.6, 0.3], k=k) == 0.6


def test_percentile_threshold_rejects_scores_whose_range_overflows():
    # Both scores are finite, but max - min = 2e308 is above the float64 limit.
    # np.percentile interpolates with that difference and returned -inf here
    # instead of 0.
    with pytest.raises(ValueError, match="too large a range"):
        percentile_threshold([-1e308, 1e308], q=50)
    assert percentile_threshold([-1e307, 1e307], q=50) == 0.0
