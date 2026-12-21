# Comparing fraud models under the same review budget

The separate [public-data benchmark](REAL_DATA_BENCHMARK.md) gives each model its own validation-selected threshold. For this follow-up, give them **exactly the same number of reviews** and count how much fraud each surfaces.

Both models were fitted using the original chronological train split of the [ULB public dataset](https://www.openml.org/d/1597) and the same features and parameters as before. The validation set was not used to pick thresholds or budgets. The held-out tail contained **56,962 transactions and 75 fraud cases**. It was split into two consecutive windows of 28,481 rows (53 and 22 fraud cases). Within each completed window, rank transactions by score and review the highest-scoring 25, 50 or 100; ties keep source time order.

| Reviews per window | Total reviews | Logistic: detected / false alerts | Boosting: detected / false alerts |
|---:|---:|---:|---:|
| 25 | 50 | 39 / 11 | 41 / 9 |
| 50 | 100 | 57 / 43 | 56 / 44 |
| 100 | 200 | 63 / 137 | 59 / 141 |

At the smallest budget, boosting surfaced two more fraud cases, thanks to the later window. At the higher budgets, logistic surfaced more. There's no single winner. With only 75 held-out fraud cases, these differences are descriptive, not evidence of a significant or generalizable advantage.

This is a **retrospective batch comparison**, not a real-time decision policy. The holdout covers about 7 hours 39 minutes, not a full day. It cannot validate a staffing assumption such as “20 reviews per day.” For a deployment decision, repeat the comparison on several complete, unseen days at the actual review budget, and compare missed-fraud cost and review delay as well as counts.

## Reproduce

Use the original OpenML dataset's ARFF file, stored locally at `storage/creditcard.arff`. Do not commit the dataset. The run used scikit-learn 1.10.0, pandas 2.2.3 and SciPy 1.17.0.

```bash
python -m pip install -r requirements-dev.txt
python -m pip install scikit-learn==1.10.0 pandas==2.2.3 scipy==1.17.0
PYTHONPATH=src python -m pytest tests/test_review_capacity.py -q
PYTHONPATH=src python scripts/benchmark_review_capacity.py --output /tmp/review-capacity.json
```

[Per-window aggregate results](review_capacity_benchmark.json). No row-level transactions or scores are published.
