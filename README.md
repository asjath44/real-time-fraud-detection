# 🛡️ Real-Time Fraud Detection System

Scores payment transactions in real time and returns an **approve / review /
block** decision with plain-English risk factors. The prototype uses causal (point-in-time) velocity features, time-based
validation, class-imbalance handling, a **business-cost-chosen threshold**
(not 0.5), streaming replay, and measured latency. Runs **fully offline, no
API key**.

> ⚠️ **The local streaming demo uses synthetic data** (seed 42, generated
> by the included code). Its metrics validate the pipeline and methodology,
> not production performance. The same model family and methodology are
> also benchmarked on **real public fraud data** (ULB Credit Card Fraud,
> 284,807 transactions) — see
> [Real-data benchmark](#-real-data-benchmark-ulb-credit-card-fraud) and
> [Limitations](#-limitations).

## Try the demo and compare it with the public benchmark

**[Open the live walkthrough](https://asjath44-fraud-walkthrough.streamlit.app/)** · Three fixed, fictional scenarios. For the real-data results, see the benchmark section below.

For a guided walkthrough with three fixed synthetic examples:

```bash
pip install -r app/requirements.txt
streamlit run app/public_demo.py
```

Choose **Normal payment**, **Possible account takeover**, or **Possible card testing**. The walkthrough accepts no real payments or custom transaction inputs.

**What the card-testing example isolates:** the same set of fictional events is scored with and without prior history. Each is approved in isolation; the last two are blocked in sequence. In the original preset, the first event blocked even with no prior activity, and scoring events independently did not change the decisions. That preset did not demonstrate that history changed the outcome. The new demo lists observed rule-based flags separately from the decisions; they are not model attributions.

 The results below come from a separate evaluation; the walkthrough does not score the public benchmark dataset.

To run the original command-line replay:

```bash
pip install -r requirements-dev.txt
PYTHONPATH=src python scripts/demo.py
```

The local demo uses synthetic transactions. In a **separate** benchmark on held-out ULB card transactions, the README reports **0.752 PR-AUC** for gradient boosting. The public dataset does not include the customer/device history used by the synthetic pipeline, so the two results are not interchangeable.

![Architecture](reports/figures/architecture.svg)

## 🌏 Regional real-world use cases

Designed for payment providers in **India, Sri Lanka and the Middle East**,
for example:

- **India:** UPI and card payments, where high transaction volume needs a
  fast approve / review / block decision with explainable risk factors.
- **Sri Lanka:** card and online-banking fraud checks for banks and
  payment gateways, tuned so good customers are rarely blocked.
- **Middle East:** remittance and cross-border transfers, where amount,
  corridor and velocity patterns differ from domestic payments.

**Adaptation notes:** all transactions here are synthetic. A real deployment
would train on the provider's own labelled transactions (INR/LKR/AED/SAR
amounts, local merchant categories, festival-season volume spikes such as
Diwali, Ramadan/Eid and Sinhala/Tamil New Year), recalibrate thresholds to
local review-team capacity and loss costs, and meet local payment-data and
data-residency requirements. No real regional data was used in this project;
the real-data benchmark below is European (2013) and is a methodology
reality check, not regional validation.

## ✨ What it does

- ⚡ **Real-time scoring** — single transaction in, risk score + decision +
  risk factors out (CLI, FastAPI, Streamlit, streaming simulator)
- 🕐 **Causal features** — velocity (1h/24h counts & sums), time since last
  transaction, amount vs account's recent median, geo/device mismatch,
  merchant risk, hour, account age. Only *past* information, exactly what a
  live scorer can know — no leakage, no train/serve skew (one shared
  feature builder everywhere)
- ⚖️ **Imbalance handled properly** — class-weighted models, PR-AUC as the
  headline metric at ~0.8% prevalence (accuracy would be 99.2% for doing
  nothing)
- 💸 **Cost-based thresholding** — review threshold chosen on validation by
  minimising business cost (missed fraud = transaction amount, false alarm
  = $8 review cost); block threshold = lowest score with ≥90% validation
  precision
- 🌊 **Streaming simulation** — replays transactions in timestamp order with
  per-account state, emitting alerts as a live system would
- 🔍 **Explainable** — permutation importance globally; per-transaction
  risk-factor list locally

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Transaction<br/>CLI · API · UI · stream] --> B[Causal features<br/>velocity · geo/device<br/>amount anomaly]
    B --> C[HistGradientBoosting<br/>class-weighted]
    C --> D{Decision bands}
    D -->|score < 0.446| E[Approve]
    D -->|0.446 – 0.837| F[Review]
    D -->|≥ 0.837| G[Block]
    F --> H[Alert + risk factors]
    G --> H
```

**Training methodology.** 80,000 synthetic transactions (90 days, 2,500
accounts, 0.80% fraud) split **by time** 60/20/20 — the model is always
judged on its future. Logistic Regression vs HistGradientBoosting compared
on validation PR-AUC; threshold frozen on validation; test set touched once.

## 🚀 Quick start

```bash
pip install -r requirements-dev.txt

# Train (generates data, compares models, thresholds, evaluates, saves model)
PYTHONPATH=src python scripts/train.py

# Scripted demo: normal purchase, account takeover, card-testing burst
PYTHONPATH=src python scripts/demo.py

# Score one transaction
PYTHONPATH=src python scripts/score_one.py --amount 850 --merchant-category crypto

# Streaming replay of the held-out test period
PYTHONPATH=src python scripts/stream_simulate.py

# Real-data benchmark (downloads ULB Credit Card Fraud from OpenML, ~150 MB,
# no account needed; dataset stays in gitignored storage/, never committed)
PYTHONPATH=src python scripts/benchmark_real_data.py

# API (docs at http://localhost:8000/docs)
PYTHONPATH=src uvicorn api.main:app --port 8000

# UI
PYTHONPATH=src streamlit run app/streamlit_app.py

# Tests
PYTHONPATH=src:. python -m pytest tests -q
```

A trained model artifact (`models/fraud_model.joblib`, ~0.4 MB) and model
card are committed, so scoring works immediately; `scripts/train.py`
regenerates everything deterministically.

### Example score response

```json
{
  "risk_score": 0.993013,
  "decision": "block",
  "review_threshold": 0.4456,
  "block_threshold": 0.8368,
  "risk_factors": [
    "transaction country differs from account home country",
    "unrecognised device",
    "transaction at an unusual hour (23:00-05:00)",
    "high-risk merchant category (crypto)"
  ],
  "latency_ms": 10.266
}
```

## 📊 Measured results

Model comparison on **validation** (n=16,000):

| Model | Validation PR-AUC | Validation ROC-AUC |
|---|---|---|
| Logistic Regression (baseline) | 0.874 | 0.990 |
| **HistGradientBoosting (selected)** | **0.919** | 0.984 |

Held-out **test** set (n=16,000, fraud=99, prevalence 0.62%), threshold
frozen from validation:

| Metric | Value |
|---|---|
| PR-AUC | **0.962** |
| ROC-AUC | 0.998 |
| Precision @ review threshold 0.446 | 0.766 |
| Recall | 0.960 |
| F1 | 0.852 |
| False-positive rate | 0.182% |
| Alert rate | 0.775% |
| Confusion matrix | TP 95 · FP 29 · FN 4 · TN 15,872 |
| Expected cost vs approve-all | **$1,485 saved (51.1%)** under stated cost model |
| Scoring latency (n=300, this environment) | mean 5.3 ms · p50 1.8 ms · p95 65.5 ms* |

\* Shared-CPU environment; p95 includes scheduling spikes. Streaming replay
of the 16,000 test transactions (cold-start account state): 123 alerts,
precision 0.764, recall 0.949, ~191 transactions/second single-threaded.
Streaming recall is slightly below batch because account history starts
empty — an honest cold-start effect.

Note: many injected frauds are micro-amount card tests, so dollar savings
are capped even at 96% recall. That is exactly why thresholding is done on
cost, not accuracy.

![PR and ROC curves](reports/figures/pr_roc_curves.png)
![Confusion matrix](reports/figures/confusion_matrix.png)
![Feature importance](reports/figures/feature_importance.png)
![Score distribution](reports/figures/score_distribution.png)
![Threshold cost trade-off](reports/figures/threshold_cost.png)

Full write-up: [`reports/REPORT.md`](reports/REPORT.md) and
[`reports/Project_3_Fraud_Detection_Report.pdf`](reports/Project_3_Fraud_Detection_Report.pdf).
Raw measurements: `eval/results.json`, `eval/results.csv`,
`eval/streaming_results.json`.

## 🌍 Real-data benchmark (ULB Credit Card Fraud)

Synthetic metrics alone can flatter a pipeline, so the **same model family
and methodology** (time-ordered 60/20/20 split, class weighting,
validation-cost-chosen threshold frozen for test) were run on real public
data: **ULB Credit Card Fraud** — 284,807 real European card transactions
over two days in September 2013, 492 frauds (0.172%), collected by Worldline
and the Machine Learning Group of ULB, via
[OpenML dataset 1597](https://www.openml.org/d/1597) (licence as listed by
OpenML: Public; cite Dal Pozzolo et al., CIDM/IEEE 2015). IEEE-CIS was
considered but requires Kaggle authentication, so this openly downloadable
dataset was used. The dataset is downloaded to gitignored `storage/` and is
**not committed**; only results are.

Held-out test period (n=56,962, fraud=75, prevalence 0.132%):

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR | Confusion |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.747 | 0.982 | 0.504 | 0.800 | 0.619 | 0.104% | TP 60 · FP 59 · FN 15 · TN 56,828 |
| HistGradientBoosting | 0.752 | 0.954 | 0.846 | 0.733 | 0.786 | 0.018% | TP 55 · FP 10 · FN 20 · TN 56,877 |

**[New: compare the models at the same review capacity](reports/REVIEW_CAPACITY.md).** The preferred model changed with the budget; the held-out data is too short to infer a daily policy.

### What the benchmark changed about the model choice

The more complex model did not win on every measure. On the validation period, logistic regression had a small PR-AUC lead (0.756 vs. 0.754). On the held-out test period, gradient boosting produced fewer false alerts, but missed more fraud. Each `#` below represents approximately five transactions.

```text
                                False alerts              Missed fraud
Logistic regression             59  ############          15  ###
Gradient boosting               10  ##                    20  ####
```

With a constrained review team, I'd start by evaluating gradient boosting: it produced 49 fewer false alerts in this test, at the cost of 5 more missed fraud cases. If missing fraud is more expensive, I would keep logistic regression as a baseline and compare both at the same review capacity before choosing. Only 75 cases in the test period were fraudulent, so these counts inform the next test rather than prove a universal winner.

**Synthetic vs real, honestly:** synthetic test PR-AUC was 0.962 at 0.62%
prevalence; real test PR-AUC is ~0.75 at 0.13% prevalence. That drop is
expected — real fraud is messier, prevalence is ~5× lower (which mechanically
lowers precision/PR-AUC), and the real features are PCA-anonymised (V1–V28),
so the causal velocity/geo/device features and per-transaction risk-factor
explanations of the synthetic system cannot be built here. Also honest:
Logistic Regression edges validation PR-AUC (0.756 vs 0.754) and catches
more fraud, while HistGradientBoosting is far more precise on test — on real
data the models are close, and with only 57 validation / 75 test frauds that
ranking is within noise. Under the stated cost model (missed fraud = amount,
review/false alarm = 8 currency units), the validation-selected model saves
56.7% of fraud loss vs approve-all on the test period.

![Real-data precision-recall curve](reports/figures/real_data_pr_curve.png)

Full write-up: [`reports/REAL_DATA_BENCHMARK.md`](reports/REAL_DATA_BENCHMARK.md);
raw measurements: `reports/real_data_benchmark.json`. Reproduce:
`PYTHONPATH=src python scripts/benchmark_real_data.py`.

## 🐳 Docker

```bash
docker build -t fraud-detection .
docker run -p 8000:8000 fraud-detection   # trains at build, serves API
```

## 🗂️ Repository structure

```
src/fraud_detection/   data generator · causal features · training ·
                       scorer · streaming · config
scripts/               generate_data · train · evaluate · score_one ·
                       stream_simulate · demo · benchmark_real_data
api/  app/             FastAPI service · Streamlit UI
data/                  data card + 500-row sample (full data generated)
eval/                  measured results + curves (JSON/CSV)
models/                trained artifact + model card
reports/               REPORT.md · PDF · figures (PNG+SVG) · generators ·
                       REAL_DATA_BENCHMARK.md + real_data_benchmark.json
tests/                 27 pytest tests
storage/               generated/downloaded data (gitignored)
```

## ⚠️ Limitations

- **Synthetic authored patterns** (deployed demo system) are cleaner than
  real fraud; its absolute metrics will not transfer to production. The
  real-data benchmark above is the reality check, and its PR-AUC (~0.75) is
  the more honest expectation-setter.
- The real benchmark data is **PCA-anonymised, two days from September
  2013, European cardholders** — not regional (India/Sri Lanka/Middle East)
  data, no account identity for velocity/graph features, no explainable
  risk factors, and too short to measure drift or seasonality.
- Still no chargeback-delay modelling, concept drift handling, adversarial
  adaptation, or graph/network features (shared devices across accounts)
  in the deployed system.
- Class-weighted scores are ranking scores, not calibrated probabilities —
  production would add isotonic/Platt calibration on validation.
- The $8 false-alarm cost is a stated assumption; real thresholding needs
  the operator's review capacity and loss data.

## 🗺️ Roadmap

Calibration → graph features → sequence models over account history →
drift monitoring + scheduled retraining → shadow deployment with analyst
feedback loops.

## 📄 Licence

MIT — see [LICENSE](LICENSE).
