"""Real-time single-transaction scoring with decision bands + explanations.

Per-transaction explanation is an honest, inspectable risk-factor list
derived from the transaction's own feature values (not a black-box
attribution claim); global drivers come from permutation importance in
eval/results.json.
"""
from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd

from .config import MODEL_PATH
from .features import (CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES,
                       AccountHistory, make_feature_row)

DEFAULT_HISTORY = {"txn_count_1h": 0, "txn_count_24h": 0,
                   "amount_sum_24h": 0.0, "hours_since_last": 720.0,
                   "amount_ratio_to_median": 1.0}


def risk_factors(row: dict) -> list[str]:
    factors = []
    if row["country_mismatch"]:
        factors.append("transaction country differs from account home country")
    if row["device_mismatch"]:
        factors.append("unrecognised device")
    if row["amount_ratio_to_median"] >= 4:
        factors.append(f"amount is {row['amount_ratio_to_median']:.1f}x the "
                       "account's recent median")
    if row["txn_count_1h"] >= 3:
        factors.append(f"velocity: {row['txn_count_1h']} transactions in the "
                       "last hour")
    if row["txn_count_24h"] >= 8:
        factors.append(f"velocity: {row['txn_count_24h']} transactions in 24h")
    if row["is_night"]:
        factors.append("transaction at an unusual hour (23:00-05:00)")
    if row["merchant_risk"] >= 0.4:
        factors.append(f"high-risk merchant category "
                       f"({row['merchant_category']})")
    if row["is_small_amount"] and row["txn_count_1h"] >= 2:
        factors.append("repeated micro-amounts (possible card testing)")
    if row["account_age_days"] < 30:
        factors.append("new account (<30 days)")
    return factors


class FraudScorer:
    def __init__(self, model, review_threshold: float, block_threshold: float):
        self.model = model
        self.review_threshold = review_threshold
        self.block_threshold = block_threshold
        self.histories: dict[str, AccountHistory] = {}
        # Fast path: bypass pandas/ColumnTransformer per transaction by
        # pre-building the transformed vector (numeric passthrough/scaled
        # is handled by falling back unless numeric is passthrough).
        self._fast = None
        try:
            pre = model.named_steps["pre"]
            clf = model.named_steps["clf"]
            transformers = {name: tr for name, tr, _ in pre.transformers_}
            if type(transformers["num"]).__name__ == "FunctionTransformer":  # passthrough
                cats = transformers["cat"].categories_
                self._fast = (clf, list(cats[0]), list(cats[1]))
        except Exception:
            self._fast = None

    @classmethod
    def load(cls, path=MODEL_PATH) -> "FraudScorer":
        bundle = joblib.load(path)
        return cls(bundle["model"], bundle["review_threshold"],
                   bundle["block_threshold"])

    def score(self, txn: dict, history_stats: dict | None = None,
              update_history: bool = False) -> dict:
        ts = pd.Timestamp(txn["timestamp"])
        if history_stats is None:
            hist = self.histories.setdefault(txn.get("account_id", "unknown"),
                                             AccountHistory())
            history_stats = hist.stats(ts, float(txn["amount"]))
            if update_history:
                hist.add(ts, float(txn["amount"]))
        row = make_feature_row(txn, history_stats)
        start = time.perf_counter()
        if self._fast is not None:
            clf, merchant_cats, channel_cats = self._fast
            vec = [float(row[f]) for f in NUMERIC_FEATURES]
            vec += [1.0 if row["merchant_category"] == c else 0.0
                     for c in merchant_cats]
            vec += [1.0 if row["channel"] == c else 0.0 for c in channel_cats]
            score = float(clf.predict_proba(np.array([vec]))[0, 1])
        else:
            X = pd.DataFrame([row], columns=FEATURES)
            score = float(self.model.predict_proba(X)[0, 1])
        latency_ms = (time.perf_counter() - start) * 1000
        decision = ("block" if score >= self.block_threshold else
                    "review" if score >= self.review_threshold else "approve")
        return {
            "risk_score": round(score, 6),
            "decision": decision,
            "review_threshold": self.review_threshold,
            "block_threshold": self.block_threshold,
            "risk_factors": risk_factors(row),
            "latency_ms": round(latency_ms, 3),
        }

    def score_batch(self, txns: list[dict]) -> list[dict]:
        return [self.score(t) for t in txns]


def benchmark_latency(scorer: FraudScorer, txns: list[dict]) -> dict:
    for txn in txns[:20]:  # warm-up, excluded from measurement
        scorer.score(txn, history_stats=dict(DEFAULT_HISTORY))
    latencies = []
    for txn in txns:
        start = time.perf_counter()
        scorer.score(txn, history_stats=dict(DEFAULT_HISTORY))
        latencies.append((time.perf_counter() - start) * 1000)
    arr = np.array(latencies)
    return {"n": int(len(arr)), "mean_ms": float(arr.mean()),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "throughput_tps_single_thread": float(1000 / arr.mean())}
