# Project 3 — Real-Time Fraud Detection: Report

> Synthetic data (seed 42). All metrics measured by `scripts/train.py`; see `eval/results.json`.

## 1. Problem

Payment fraud must be stopped in the milliseconds before a transaction completes, at a fraud prevalence near 0.62% in this dataset. At that imbalance, accuracy is meaningless (approving everything is 99.4% accurate and catches nothing), so the system is optimised and judged on PR-AUC, precision/recall at a business-cost-chosen threshold, false-positive rate, and expected cost versus approving everything.

## 2. Data (synthetic)

All data is synthetic, generated with seed 42: 80,000 transactions over 90 simulated days for 2,500 accounts, 0.80% fraud. Fraud is injected as four labelled patterns — account takeover, card testing, velocity bursts, high-risk merchant abuse — while legitimate behaviour includes travel, new devices and large purchases so classes overlap. This validates methodology and engineering; it does not estimate production performance.

## 3. Features and leakage controls

Features are causal / point-in-time: velocity counts and sums (1h/24h), time since last transaction, and amount ratio to the account's recent median use only earlier transactions of the same account. Geo/device mismatch, merchant risk, hour, account age and amount transforms complete the set. The identical feature builder serves training, API, CLI and streaming, eliminating train/serve skew. Splits are time-based (60/20/20), so evaluation is always on the future.

## 4. Models compared

Logistic Regression (scaled, class-weighted) reached validation PR-AUC 0.8741; HistGradientBoosting (class-weighted) reached 0.9192 and was selected. Both handle the ~0.8% prevalence with class weighting; PR-AUC is the selection metric because ROC-AUC flatters at low prevalence.

## 5. Threshold and business cost

The review threshold (0.446) was chosen on validation data by minimising business cost: a missed fraud costs its transaction amount, a false alarm costs $8 of review/friction. The block threshold (0.837) is the lowest score with validation precision at least 90%. Thresholds were frozen before touching the test set. Decisions are approve / review / block, each with inspectable risk factors.

## 6. Held-out test results

Test set: n=16,000, fraud=99 (prevalence 0.62%). PR-AUC 0.9624, ROC-AUC 0.9984, precision 0.7661, recall 0.9596, F1 0.8520, false-positive rate 0.182%, alert rate 0.78%. Confusion matrix: TP=95, FP=29, FN=4, TN=15,872. Expected cost $1,423 versus $2,908 for approving everything — a saving of $1,485 (51.1%) under the stated cost model. Note many injected frauds are micro-amount card tests, which caps the dollar saving even at high recall.

## 7. Real-time performance

Single-transaction scoring latency measured over 300 transactions in this environment: mean 5.31 ms, p50 1.76 ms, p95 65.52 ms (shared-CPU environment; p95 includes scheduling spikes). Streaming replay of the 16,000 test transactions in timestamp order, with cold-start per-account state, flagged 123 alerts at precision 0.764 / recall 0.949 and 191 transactions/second single-threaded. Streaming recall is slightly below batch recall because account history starts empty at replay start — an honest cold-start effect.

## 8. Explainability

Global drivers are measured by permutation importance (drop in validation PR-AUC). Per transaction, the scorer returns a plain risk-factor list derived from that transaction's own feature values (geo mismatch, unknown device, velocity, amount anomaly, night hour, high-risk merchant, card-testing pattern). This is an inspectable explanation, not a claim of exact model attribution; SHAP would be the production upgrade.

## 9. Limitations

Synthetic authored patterns are cleaner than real fraud; absolute metrics will not transfer. No real labels, chargeback delay, concept drift, adversarial adaptation, or network/graph features are modelled. Probabilities from a class-weighted model are ranking scores, not calibrated probabilities. The $8 false-alarm cost is an assumption; real thresholding needs the operator's true review capacity and loss data.

## 10. Future work

Calibrated probabilities (isotonic/Platt on validation), graph features (shared devices/IPs across accounts), sequence models over account history, drift monitoring with scheduled retraining, champion/ challenger shadow deployment, and analyst feedback loops for label correction.

## 11. Interview talking points

Why PR-AUC over accuracy/ROC at 0.8% prevalence; causal velocity features and time-based splits as leakage controls; threshold as a business-cost decision, not 0.5; approve/review/ block bands matched to review capacity; cold-start effects in streaming; train/serve skew avoided by one shared feature builder; honest synthetic data caveats.

## Figures

![architecture](figures/architecture.png)

![pr_roc_curves](figures/pr_roc_curves.png)

![confusion_matrix](figures/confusion_matrix.png)

![feature_importance](figures/feature_importance.png)

![score_distribution](figures/score_distribution.png)

![threshold_cost](figures/threshold_cost.png)
