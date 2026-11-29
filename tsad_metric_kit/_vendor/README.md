# Vendored third-party code

This folder contains copies of third-party code, so that `tsad-metric-kit` does not depend on packages that are either not on PyPI or not installable with recent numpy / scikit-learn. Each subfolder keeps its original license file. The metric computations are not modified; only the changes listed below were made. In the PATE code, each change is marked with a comment starting with "Changed by tsad-metric-kit" or "Added by tsad-metric-kit".

## affiliation

- Source: https://github.com/ahstat/affiliation-metrics-py
- Commit: `8d8449858096bbade6a6e70848d05c9cc9b846fe` (2022-05-30)
- License: MIT, see `affiliation/LICENSE`
- Paper: A. Huet, J. M. Navarro, D. Rossi. Local Evaluation of Time Series Anomaly Detection Algorithms. KDD 2022.
- Changes:
  - Imports changed from `affiliation.xxx` to relative imports `.xxx`.
  - `_integral_interval.py`: 7 docstrings containing LaTeX (`\int`) made raw strings (`r"""`) to avoid `SyntaxWarning: invalid escape sequence` on Python 3.12+.

## pate

- Source: https://github.com/raminghorbanii/PATE (same code as PyPI `PATE` 0.1.1)
- Commit: `2d358ce1b065674fcdadda115a08bbe6376273d0` (2024-12-19)
- License: MIT, see `pate/LICENSE`
- Paper: R. Ghorbani, M. J. T. Reinders, D. M. J. Tax. PATE: Proximity-Aware Time Series Anomaly Evaluation. KDD 2024.
- Changes:
  - `PATE_metric.py`: import of `PATE_utils` made relative.
  - `PATE_metric.py`: `sklearn.metrics._ranking._binary_clf_curve` (private, removed in scikit-learn 1.8) replaced by a small local function with the same outputs (zero sample weights are ignored, as in scikit-learn).
  - `PATE_utils.py`: removed `logging.basicConfig(...)`, which changed the logging settings of any program importing PATE.
  - `PATE_utils.py`: removed `ACF_find_buffer_size` and its imports (statsmodels, scipy.signal). It is a helper for choosing the buffer size and is not used by the metric.
- Speed-only changes in `PATE_utils.py` (each marked "Changed/Added by tsad-metric-kit"):
  - `convert_vector_to_events_PATE`: events found with numpy instead of `itertools.groupby`. The event bounds keep their original type (numpy integers): on Python >= 3.12 the built-in `sum()` adds Python floats and numpy floats differently, so the type matters for identical results.
  - `categorize_predicted_ranges_with_ids`: the buffer zones of each label are computed once, and each predicted range is compared only with the labels whose zones can reach it.
  - `cal_Wtp_postbuffer`, `cal_Wtp_prebuffer`, `cal_Wfn_partial_missed`: sums of distances computed with the formula for sums of consecutive integers instead of loops (exact integers).
  - `apply_weights`: the first true detection of each label is looked up in a dictionary built once, instead of scanning the list for every item.

  The results are bit-for-bit identical to the official code. The tests check this with exact equality against values stored from the official package (`tests/reference/`), and, when the official package is installed (it needs Python <= 3.11), directly on random data (`tests/test_vendor.py::test_sped_up_pate_gives_exactly_the_official_results`). Timings on one machine with synthetic data: PATE-F1 on 500,000 points went from 86 s to 0.3 s, PATE on 20,000 points from 88 s to 7.4 s. For timings on real anomaly scores, see "Speed of PATE" in the main [README](../../README.md#speed-of-pate).
