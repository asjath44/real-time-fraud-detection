# Real-data benchmark — ULB Credit Card Fraud

The synthetic pipeline in this repository validates methodology on authored patterns. This benchmark checks the **same model family and methodology on real, messy public data**, so the numbers below are not comparable to the synthetic headline metrics — they answer a different question: *does the approach hold up on real fraud?*

## Dataset

- **ULB Credit Card Fraud (OpenML 1597 'creditcard')** — [https://www.openml.org/d/1597](https://www.openml.org/d/1597), licence as listed by OpenML: **Public**. Downloaded by `scripts/benchmark_real_data.py` into gitignored `storage/`; the dataset itself is **not committed** to this repo.
- 284,807 real European card transactions over two days in September 2013, 492 frauds (0.172%); collected by Worldline and the Machine Learning Group of ULB. V1-V28 are PCA-anonymised; only Time and Amount are untransformed.
- Creators: Andrea Dal Pozzolo, Olivier Caelen, Gianluca Bontempi. Please cite: *Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi. Calibrating Probability with Undersampling for Unbalanced Classification. Symposium on Computational Intelligence and Data Mining (CIDM), IEEE, 2015.*
- IEEE-CIS Fraud Detection was considered but requires a Kaggle account/authentication, so this openly downloadable dataset was used instead.

## Methodology

- time-ordered 60/20/20 by Time (seconds since first transaction); Time used for splitting only, not a feature.
- Features: V1–V28 (PCA components) + log1p(Amount). No causal velocity/geo/device features are possible here — the anonymisation removes account identity, which is itself a real-world limitation.
- Logistic Regression baseline vs class-weighted HistGradientBoosting (same hyperparameters as the synthetic pipeline).
- Threshold: chosen on validation by minimising business cost (missed fraud = amount; false alarm/review = 8 currency units, stated assumption), frozen for test.

## Splits (time-ordered)

| Split | Transactions | Fraud | Prevalence | Time window (s) |
|---|---|---|---|---|
| train | 170,884 | 360 | 0.211% | 0–120,396 |
| validation | 56,961 | 57 | 0.100% | 120,396–145,247 |
| test | 56,962 | 75 | 0.132% | 145,248–172,792 |

## Held-out test results (threshold frozen from validation)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR | Confusion |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.747 | 0.982 | 0.504 | 0.800 | 0.619 | 0.104% | TP 60 · FP 59 · FN 15 · TN 56,828 |
| HistGradientBoosting | 0.752 | 0.954 | 0.846 | 0.733 | 0.786 | 0.018% | TP 55 · FP 10 · FN 20 · TN 56,877 |

Note the honest nuance: Logistic Regression edges validation PR-AUC (0.756 vs 0.754) and catches more fraud at its cost-chosen threshold, while HistGradientBoosting is far more precise on test (0.846 vs 0.504, only 10 false alarms) with higher F1. On real data the two models are close — unlike the synthetic set, where the gap was clear. With only 57 validation and 75 test frauds, small ranking differences are within noise.

Selected by validation PR-AUC: **logistic_regression** (validation PR-AUC 0.756, threshold 0.990). Under the stated cost model it saves 4,379 of 7,729 currency units of fraud loss vs approve-all (56.7%). Amounts are in the dataset's own currency units (the source does not name the currency) and the 8-unit review cost is a stated assumption, not a measured price.

![Real-data precision-recall curve](figures/real_data_pr_curve.png)

## Honest limitations

- **PCA-anonymised features**: V1–V28 have no business meaning, so per-transaction risk-factor explanations (a headline feature of the synthetic system) are impossible on this data.
- **Two days in September 2013, European cardholders**: not representative of India/Sri Lanka/Middle East payment fraud today, and too short to measure drift, seasonality or adversarial adaptation. It is a reality check, not a regional benchmark.
- Prevalence here is 0.172% overall vs 0.80% in the synthetic data, so precision at a given recall is naturally lower; PR-AUC values across the two datasets are not directly comparable.
- Labels are as provided; chargeback delay and label noise in the original collection are unknown.

Raw measurements: [`real_data_benchmark.json`](real_data_benchmark.json). Reproduce with `PYTHONPATH=src python scripts/benchmark_real_data.py` (downloads ~150 MB ARFF from OpenML on first run; no account needed).
