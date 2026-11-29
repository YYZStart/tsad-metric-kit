"""
Basic usage of tsad-metric-kit on made-up anomaly scores.

In practice test_score comes from your model: one score per time point, aligned
with y_true, higher meaning more anomalous (see "Input format" in the README).
"""
import numpy as np

import tsad_metric_kit

# Labels of a test set with 2000 time points and three anomalous segments.
y_true = np.zeros(2000, dtype=int)
y_true[300:340] = 1
y_true[1200:1210] = 1
y_true[1700:1780] = 1

# Made-up scores of a noisy model that reacts 5 points late. Replace these two
# lines with the scores of your own model on the training and test data.
rng = np.random.default_rng(0)
train_score = rng.normal(size=5000)
test_score = rng.normal(size=2000) + 3 * np.roll(y_true, 5)

# All thresholding functions and metrics at once.
results = tsad_metric_kit.evaluate(y_true, test_score, sliding_window=50, train_score=train_score)
for section, values in results.items():
    print(section)
    for name, value in values.items():
        print(f"  {name:<18} {np.round(value, 3)}")

# The same functions can also be used one by one.
threshold = tsad_metric_kit.percentile_threshold(train_score, q=99)
y_pred = (test_score >= threshold).astype(int)
precision, recall, f1 = tsad_metric_kit.composite_f1(y_true, y_pred)
print(f"Composite F1 with the 99th percentile of the training scores: {f1:.3f}")
