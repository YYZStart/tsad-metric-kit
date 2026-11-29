# tsad-metric-kit

This repository provides **tsad-metric-kit**, a Python package of thresholding functions and evaluation metrics for time-series anomaly detection.

Following Garg et al. [1], anomaly detection is split into three steps:

1. a **scoring function** gives an anomaly score to every time point (this comes from your model and is not part of this package);
2. a **thresholding function** turns the scores into 0/1 predictions;
3. an **evaluation metric** compares the predictions, or the scores, with the labels.

This package implements steps 2 and 3 with plain functions on numpy arrays:

- **12 metrics and 5 thresholding functions** with one input format, or all of them in one call with `evaluate` (see [Thresholding functions](#thresholding-functions) and [Metrics](#metrics)).
- **Checked against official implementations.** The tests compare Affiliation, PATE, Range-AUC and VUS with stored values from the official implementations. PATE matches exactly on those cases and the benchmark inputs.
- **Fast PATE.** On an Intel Core i5-13500, the kit ran 7.5–136.5× faster than the official PATE package using 8 worker processes across five datasets (see [Speed of PATE](#speed-of-pate)).
- **Compatible with Python 3.11 and later.** The kit depends on NumPy, scikit-learn and joblib. Its PATE implementation also works with scikit-learn 1.8 and later.

## Installation

Install from the GitHub source with Python 3.11 or later.

```bash
git clone https://github.com/YYZStart/tsad-metric-kit.git
cd tsad-metric-kit
python -m pip install .
```

NumPy, scikit-learn and joblib are installed automatically.

## Usage

You need two arrays of the same length, with one value per time point of the test set:

- `y_true`: the labels, 1 for an anomaly and 0 for a normal point;
- `test_score`: the anomaly scores of your model, a higher score meaning more anomalous.

The example below types them by hand. With your own model, load them from your files instead, e.g. `test_score = np.load("test_score.npy")`.

### Step by step

```python
import numpy as np
import tsad_metric_kit

y_true = np.array([0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0])
test_score = np.array([0.1, 0.2, 0.9, 0.25, 0.8, 0.1, 0.3, 0.2, 0.7, 0.6, 0.1, 0.2])

# 1. Choose a threshold. top_k_threshold flags as many points as there are
#    anomalies in y_true (here 5), so the threshold is the 5th highest score.
threshold = tsad_metric_kit.top_k_threshold(y_true, test_score)  # 0.3

# 2. Turn the scores into 0/1 predictions.
y_pred = (test_score >= threshold).astype(int)  # [0 0 1 0 1 0 1 0 1 1 0 0]

# 3. Compare the predictions with the labels: (precision, recall, F1).
tsad_metric_kit.point_wise_f1(y_true, y_pred)  # (0.8, 0.8, 0.8)
tsad_metric_kit.composite_f1(y_true, y_pred)  # (0.8, 1.0, 0.889)

# Threshold-free metrics take the scores directly.
tsad_metric_kit.auc_roc(y_true, test_score)  # 0.971
```

### Everything at once

`evaluate` runs every thresholding function and every metric:

```python
results = tsad_metric_kit.evaluate(y_true, test_score, sliding_window=2)

results["top_k"]["composite_f1"]  # (0.8, 1.0, 0.889), as above
results["threshold_free"]["auc_roc"]  # 0.971
```

`results` is a dictionary of dictionaries:

| Key | Content |
|---|---|
| `"best_point_wise_f1"`, `"best_point_adjusted_f1"`, `"best_composite_f1"`, `"top_k"` | The threshold given by that thresholding function (`"threshold"`) and the seven metrics computed with it: `"point_wise_f1"`, `"point_adjusted_f1"`, `"composite_f1"`, `"affiliation_f1"`, `"uaff_f1"`, `"naff_f1"`, `"pate_f1"`. |
| `"train_percentile"` | The same, only if you also pass `train_score=` (the scores of the training data). |
| `"threshold_free"` | `"auc_roc"`, `"auc_pr"`, `"r_auc_roc"`, `"r_auc_pr"`, `"vus_roc"`, `"vus_pr"`, `"pate"`. |

The three best-F1 thresholds and the default `top_k` use the test labels. Report these as oracle results when comparing scoring functions. For a threshold that can be chosen before seeing test labels, use the training percentile or a threshold calibrated on a separate validation set.

`sliding_window` is measured in time points and applies to Range-AUC and VUS. `evaluate` uses the default PATE buffers of 100 time points on each side. See the [complete usage example](https://github.com/YYZStart/tsad-metric-kit/blob/main/examples/basic_usage.py).

## Input format

- `y_true`: 1-D array of 0/1, the test labels (1 = anomaly).
- `test_score`: 1-D array of finite numbers (no NaN or infinity) of the same length, one score per time point; a higher score means more anomalous.
- `train_score`: scores of the training data, only used by `percentile_threshold`.
- `y_pred`: 1-D array of 0/1. In the whole package predictions are made as `y_pred = (test_score >= threshold).astype(int)`. Scores are converted to float64 internally; if yours are float32, apply this rule to `test_score.astype(float)` so that you get the same predictions.

**Window-based models.** Many models give one score per sliding window rather than per time point. This package does not do that alignment, because the right choice depends on the model. Before calling any function, convert the window scores into one score per time point aligned with `y_true`.

Whatever rule you choose, make sure that `y_true` and the scores are aligned in the same way for every model you compare, and report the rule.

Other conventions:

- `y_true` must contain at least one anomaly (and, for the threshold-free metrics, at least one normal point); otherwise a `ValueError` is raised.
- For `uaff_f1`, pass `bias` explicitly when all labels are anomalous and at least one point is predicted as anomalous.
- If `y_pred` contains no 1, precision, recall and F1 are 0 for every metric.
- `k`, `sliding_window`, `e_buffer` and `d_buffer` must be integers.
- The highest score minus the lowest score must be below about 1.8e308 (the float64 limit); otherwise a `ValueError` is raised.
- Threshold-based metrics return `(precision, recall, f1)`, except `pate_f1` which returns only F1.

## Thresholding functions

| Function | Description |
|---|---|
| `best_point_wise_f1_threshold` | Threshold with the highest point-wise F1 on the test set [1]. |
| `best_point_adjusted_f1_threshold` | Same, with point-adjusted F1 [1, 2]. |
| `best_composite_f1_threshold` | Same, with composite F1 [1]. |
| `top_k_threshold` | Flags the k highest scores; by default k is the number of anomalies in `y_true` ("top-k" in [1]). |
| `percentile_threshold` | The q-th percentile of the training scores, q = 97 by default. |

The best-F1 searches try every distinct score, so the returned threshold gives exactly the best F1; if several thresholds tie, the highest is returned. `top_k_threshold` returns the k-th highest score, so with tied scores more than k points can be flagged. For datasets made of several entities (machines, channels), Garg et al. compute one top-k threshold per entity.

## Metrics

Threshold-based metrics take `y_true` and `y_pred`:

| Function | Description |
|---|---|
| `point_wise_f1` | Every time point is counted on its own. |
| `point_adjusted_f1` | If one point of a true event is predicted, the whole event counts as predicted [2]. It can give high scores to random predictions [1]. |
| `composite_f1` | Point-wise precision with event-wise recall [1]. |
| `affiliation_f1` | Precision and recall based on the time distance between predicted and true events [3]. |
| `uaff_f1` | Affiliation precision rescaled so that a random detector scores about 0; F1 is negative below that [4]. |
| `naff_f1` | Same as `uaff_f1` with the bias fixed to 0.5 [4]. |
| `pate_f1` | Predictions shortly after a true event, or shortly before it when the event itself is detected, get partial credit; F1 averaged over buffer sizes [5]. |

The default bias of `uaff_f1` is 1/2 + r²/2, with r the anomaly ratio of `y_true` (Eq. 16 of arXiv:2405.11238v2, the arXiv version of [4]). The results tables of [4] use measured per-dataset biases instead; pass them with `bias=` to reproduce them. UAff and NAff are defined in the same way in all versions of [4] (arXiv v1, arXiv v2 and the journal version); only the equation numbers differ.

Threshold-free metrics take `y_true` and `test_score`:

| Function | Description |
|---|---|
| `auc_roc` | Area under the ROC curve. |
| `auc_pr` | Area under the precision-recall curve as average precision, not the trapezoidal rule, which can be too optimistic. |
| `range_auc` | Range-AUC-ROC and Range-AUC-PR: each true event gets a buffer of `sliding_window // 2` points on both sides [6]. |
| `vus` | VUS-ROC and VUS-PR: Range-AUC averaged over windows 0 to `sliding_window` [6], with the updated definition of [7]. |
| `pate` | Area under a precision-recall curve with partial credit near true events [5]. |

`sliding_window` has no default. The VUS authors suggest the typical anomaly length or the period of the series [6].

## Implementation notes

- **Affiliation and PATE** use the official code, copied into `tsad_metric_kit/_vendor/` with its MIT licenses. `tsad_metric_kit/_vendor/README.md` documents the compatibility and speed changes. PATE matches the official package exactly on the stored reference cases and the benchmark inputs.
- **Range-AUC** follows Eqs. 13–16 of [6]. **VUS** follows the updated definition of [7]. A buffer point contributes to the positive count only when predicted, PR area uses a step sum, and the result averages over integer windows from 0 to `sliding_window`. The reference tests match the corresponding functions in `vus` 0.0.6, including `"opt"` for VUS, up to floating-point rounding. Both metrics sample 250 evenly spaced ranks in the sorted scores. Even with perfect ranking, VUS can fall below 1 if the sampled ranks miss the cutoff between anomalies and normal points.
- **PATE** follows the defaults of the official package. It averages over the buffer sizes {0, `e_buffer`} × {0, `d_buffer`}, while the paper [5] averages over every size from 0 to `e_buffer` and from 0 to `d_buffer`, which is about 2,500 times more work with the default buffers of 100. It also uses only 250 thresholds, so it is an approximation.
- **Affiliation** can be slow when there are many events, because the official code compares every true event with every predicted event.
- The tests compare with values from the official implementations, stored in `tests/reference/` together with the scripts that produced them. Run them with `pip install pytest` and `python -m pytest`.

## Speed of PATE

Measured on an Intel Core i5-13500 using scores regenerated locally from released TriP-LLM checkpoints. Measurements were completed on 2026-11-27, 2026-11-29. The environment used Windows, Python 3.11.9, NumPy 1.24.4, scikit-learn 1.3.2 and joblib 1.4.2.

Timing covers continuous `pate()` with labels and scores in memory and excludes model inference. The kit runs in one process and reports the median of three runs per dataset. The reference is PyPI `PATE` 0.1.1 with `n_jobs=8`, measured once per dataset. Both use `e_buffer=d_buffer=100` and 250 thresholds. PATE values matched exactly within every row.

| Dataset | Length | True events | PATE (both) | tsad-metric-kit | Official, `n_jobs=8` | Speed-up |
|---|---:|---:|---:|---:|---:|---:|
| MSL | 73,729 | 36 | 0.21483244317624975 | 11.91 s | 89.52 s | 7.52× |
| PSM | 87,841 | 72 | 0.5671556261674786 | 15.51 s | 746.91 s | 48.17× |
| SMD | 708,420 | 327 | 0.24105785923508916 | 35.64 s | 481.06 s | 13.50× |
| NIPS_TS_Swan | 60,000 | 6,139 | 0.7431349441665455 | 27.84 s | 2,333.73 s | 83.83× |
| SWAT | 449,919 | 35 | 0.7351804605860923 | 28.53 s | 3,894.22 s | 136.49× |

The official single-process run on MSL took 588.68 s, or 49.43× the kit time. The number of prediction intervals and true events affects speed, so timing ratios vary across datasets.

[TriP-LLM checkpoints](https://huggingface.co/YYZStart/TriP-LLM)

## References

[1] A. Garg, W. Zhang, J. Samaran, R. Savitha, C.-S. Foo. An Evaluation of Anomaly Detection and Diagnosis in Multivariate Time Series. IEEE TNNLS, 2022.

[2] H. Xu et al. Unsupervised Anomaly Detection via Variational Auto-Encoder for Seasonal KPIs in Web Applications. WWW 2018.

[3] A. Huet, J. M. Navarro, D. Rossi. Local Evaluation of Time Series Anomaly Detection Algorithms. KDD 2022.

[4] Z. Zhong et al. SimAD: A Simple Dissimilarity-Based Approach for Time-Series Anomaly Detection. IEEE TNNLS, 2025.

[5] R. Ghorbani, M. J. T. Reinders, D. M. J. Tax. PATE: Proximity-Aware Time Series Anomaly Evaluation. KDD 2024.

[6] J. Paparrizos, P. Boniol, T. Palpanas, R. S. Tsay, A. Elmore, M. J. Franklin. Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection. PVLDB 15(11), 2022. The authors of the `vus` package also ask to cite the other papers listed in its repository.

[7] P. Boniol, A. K. Krishna, M. Bruel, Q. Liu, M. Huang, T. Palpanas, R. S. Tsay, A. Elmore, M. J. Franklin, J. Paparrizos. VUS: Effective and Efficient Accuracy Measures for Time-Series Anomaly Detection. arXiv:2502.13318, 2025.

[8] Y.-C. Yu, Y.-C. Ouyang, C.-A. Lin. TriP-LLM: A Tri-Branch Patch-Wise Large Language Model Framework for Time-Series Anomaly Detection. IEEE Access 13,
2025. Code: https://github.com/YYZStart/TriP-LLM

## Citation

If you find this package useful for your research, please cite the papers of the metrics you use:

<details>
<summary>BibTeX</summary>

```bibtex
@article{garg2022evaluation,
  title   = {An Evaluation of Anomaly Detection and Diagnosis in Multivariate Time Series},
  author  = {Garg, Astha and Zhang, Wenyu and Samaran, Jules and Savitha, Ramasamy and Foo, Chuan-Sheng},
  journal = {IEEE Transactions on Neural Networks and Learning Systems},
  volume  = {33},
  number  = {6},
  pages   = {2508--2517},
  year    = {2022},
  doi     = {10.1109/TNNLS.2021.3105827}
}

@inproceedings{xu2018unsupervised,
  title     = {Unsupervised Anomaly Detection via Variational Auto-Encoder for Seasonal KPIs in Web Applications},
  author    = {Xu, Haowen and Chen, Wenxiao and Zhao, Nengwen and Li, Zeyan and Bu, Jiahao and Li, Zhihan and Liu, Ying and Zhao, Youjian and Pei, Dan and Feng, Yang and Chen, Jie and Wang, Zhaogang and Qiao, Honglin},
  booktitle = {Proceedings of the 2018 World Wide Web Conference},
  pages     = {187--196},
  year      = {2018},
  doi       = {10.1145/3178876.3185996}
}

@inproceedings{huet2022local,
  title     = {Local Evaluation of Time Series Anomaly Detection Algorithms},
  author    = {Huet, Alexis and Navarro, Jose Manuel and Rossi, Dario},
  booktitle = {Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  pages     = {635--645},
  year      = {2022},
  doi       = {10.1145/3534678.3539339}
}

@article{zhong2025simad,
  title   = {SimAD: A Simple Dissimilarity-Based Approach for Time-Series Anomaly Detection},
  author  = {Zhong, Zhijie and Yu, Zhiwen and Xi, Xing and Xu, Yue and Cao, Wenming and Yang, Yiyuan and Yang, Kaixiang and You, Jane},
  journal = {IEEE Transactions on Neural Networks and Learning Systems},
  volume  = {36},
  number  = {11},
  pages   = {19669--19680},
  year    = {2025},
  doi     = {10.1109/TNNLS.2025.3590220}
}

@inproceedings{ghorbani2024pate,
  title     = {PATE: Proximity-Aware Time Series Anomaly Evaluation},
  author    = {Ghorbani, Ramin and Reinders, Marcel J. T. and Tax, David M. J.},
  booktitle = {Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  pages     = {872--883},
  year      = {2024},
  doi       = {10.1145/3637528.3671971}
}

@article{paparrizos2022volume,
  title   = {Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection},
  author  = {Paparrizos, John and Boniol, Paul and Palpanas, Themis and Tsay, Ruey S. and Elmore, Aaron and Franklin, Michael J.},
  journal = {Proceedings of the VLDB Endowment},
  volume  = {15},
  number  = {11},
  pages   = {2774--2787},
  year    = {2022},
  doi     = {10.14778/3551793.3551830}
}

@article{boniol2025vus,
  title   = {VUS: Effective and Efficient Accuracy Measures for Time-Series Anomaly Detection},
  author  = {Boniol, Paul and Krishna, Ashwin K. and Bruel, Marine and Liu, Qinghua and Huang, Mingyi and Palpanas, Themis and Tsay, Ruey S. and Elmore, Aaron and Franklin, Michael J. and Paparrizos, John},
  journal = {arXiv preprint arXiv:2502.13318},
  year    = {2025}
}
```

</details>

## Acknowledgement

The metrics and thresholding functions of this package follow the papers listed above and build on the code released by their authors:

- Affiliation metrics: https://github.com/ahstat/affiliation-metrics-py (copied in `tsad_metric_kit/_vendor/affiliation/`)
- PATE: https://github.com/raminghorbanii/PATE (copied in `tsad_metric_kit/_vendor/pate/`)
- Range-AUC and VUS: https://github.com/TheDatumOrg/VUS
- UAff and NAff: https://github.com/EmorZz1G/SimAD
- Point-adjusted F1, composite F1 and the thresholding functions: https://github.com/astha-chem/mvts-ano-eval

We sincerely thank the authors of these works for open-sourcing their code.

## License

MIT, see `LICENSE`. The code in `tsad_metric_kit/_vendor/` keeps its own MIT licenses.
