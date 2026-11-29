"""
Compute every thresholding function and metric of the package in one call.
"""
from ._checks import check_has_normal, check_labels_and_scores
from .score_metrics import auc_pr, auc_roc, pate, range_auc, vus
from .threshold_metrics import (
    affiliation_f1,
    composite_f1,
    naff_f1,
    pate_f1,
    point_adjusted_f1,
    point_wise_f1,
    uaff_f1,
)
from .thresholds import (
    best_composite_f1_threshold,
    best_point_adjusted_f1_threshold,
    best_point_wise_f1_threshold,
    percentile_threshold,
    top_k_threshold,
)


def evaluate(y_true, test_score, sliding_window, train_score=None):
    """
    All metrics with default settings, as a nested dict.

    For each thresholding function (plus "train_percentile" if train_score is given):
    {"threshold": t, "point_wise_f1": (precision, recall, f1), ..., "pate_f1": f1}.
    Under "threshold_free": AUC-ROC, AUC-PR, Range-AUC, VUS (using sliding_window) and PATE.
    The best-F1 and top-k thresholds use the test labels (oracle).
    """
    y_true, test_score = check_labels_and_scores(y_true, test_score)
    check_has_normal(y_true)
    thresholds = {
        "best_point_wise_f1": best_point_wise_f1_threshold(y_true, test_score),
        "best_point_adjusted_f1": best_point_adjusted_f1_threshold(y_true, test_score),
        "best_composite_f1": best_composite_f1_threshold(y_true, test_score),
        "top_k": top_k_threshold(y_true, test_score),
    }
    if train_score is not None:
        thresholds["train_percentile"] = percentile_threshold(train_score)

    results = {}
    for name, threshold in thresholds.items():
        results[name] = _metrics_at_threshold(y_true, test_score, threshold)
    r_auc_roc, r_auc_pr = range_auc(y_true, test_score, sliding_window)
    vus_roc, vus_pr = vus(y_true, test_score, sliding_window)
    results["threshold_free"] = {
        "auc_roc": auc_roc(y_true, test_score),
        "auc_pr": auc_pr(y_true, test_score),
        "r_auc_roc": r_auc_roc,
        "r_auc_pr": r_auc_pr,
        "vus_roc": vus_roc,
        "vus_pr": vus_pr,
        "pate": pate(y_true, test_score),
    }
    return results


def _metrics_at_threshold(y_true, test_score, threshold):
    y_pred = (test_score >= threshold).astype(int)
    return {
        "threshold": threshold,
        "point_wise_f1": point_wise_f1(y_true, y_pred),
        "point_adjusted_f1": point_adjusted_f1(y_true, y_pred),
        "composite_f1": composite_f1(y_true, y_pred),
        "affiliation_f1": affiliation_f1(y_true, y_pred),
        "uaff_f1": uaff_f1(y_true, y_pred),
        "naff_f1": naff_f1(y_true, y_pred),
        "pate_f1": pate_f1(y_true, y_pred),
    }
