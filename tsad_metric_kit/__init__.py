"""
tsad-metric-kit: evaluation of time-series anomaly detection results.
"""
from .evaluate import evaluate
from .events import events_to_labels, labels_to_events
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
