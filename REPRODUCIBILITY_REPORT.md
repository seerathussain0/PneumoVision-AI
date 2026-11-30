# PneumoVision AI - Reproducibility Report

## Verification Date

November 30, 2026

## Executive Summary

The complete research notebook was rerun using an
isolated Python environment on the same computer.

All 109 non-empty code cells executed successfully.
All seven reported test metrics matched the original
results within an absolute tolerance of 1e-8.

## Environment

- Python: 3.13.11
- TensorFlow: 2.21.0
- Keras: 3.15.1
- Scikit-learn: 1.9.1
- NumPy: 2.5.4
- Pandas: 3.1.1
- Dependency conflicts: 0
- Library import tests: 15/15 passed
- Recorded package versions: 106

## Dataset Integrity

| Metric | Result |
|---|---:|
| Original images | 5856 |
| Unique file hashes | 5824 |
| Unreadable images detected | 0 |
| Extra duplicate copies | 32 |
| Cross-split exact file duplicates | 0 |
| Original train-test filename group overlap | 170 |

## Cleaned Split Audit

A separate reconstruction of the cleaning and
group-based splitting procedure produced:

| Metric | Result |
|---|---:|
| Unique development images | 4737 |
| Training images | 3790 |
| Validation images | 947 |
| Original test images | 624 |
| Unique test file hashes | 618 |
| Defined overlap checks passed | 6/6 |

## Notebook Execution

- Code cells executed: 109/109
- Execution errors: 0
- Unexecuted non-empty code cells: 0
- Research model exported successfully
- Evaluation CSV files generated successfully
- Existing deployment retained separately

## Numerical Reproducibility

| Metric | Original | Reproduced | Status |
|---|---:|---:|---|
| Accuracy | 77.40% | 77.40% | PASS |
| Precision | 73.80% | 73.80% | PASS |
| Recall | 98.97% | 98.97% | PASS |
| Specificity | 41.45% | 41.45% | PASS |
| F1-score | 84.56% | 84.56% | PASS |
| Balanced Accuracy | 70.21% | 70.21% | PASS |
| ROC-AUC | 93.56% | 93.56% | PASS |

Absolute tolerance: 1e-8

Metrics matched: 7/7.

## Supporting Files

- [Research Notebook](PneumoVision_AI_Portfolio_Final_Review.ipynb)
- [Environment Lock](requirements-research-lock.txt)
- [Original Test Results](outputs/final_test_results.csv)
- [Model Comparison](outputs/model_comparison.csv)

## Research Limitations

- Reproduction was performed on the same computer.
- Independent external replication remains pending.
- Filename-based groups do not establish verified
  patient-level independence.
- Near-duplicate image separation remains unverified.
- The original test set contains six duplicate copies.
- The selected model demonstrates limited specificity.
- Clinical validation has not been established.

## Conclusion

The project demonstrates successful same-machine
computational reproducibility for the reported metrics
under the tested environment and dataset conditions.

This project is intended for educational research only.
It is not a medical diagnostic tool.
