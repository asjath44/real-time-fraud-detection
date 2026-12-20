"""Streaming simulation: replay transactions in timestamp order.

Per-account velocity state is maintained as events arrive, each event is
scored with only past information, and alerts (review/block) are emitted
exactly as a real-time system would produce them.
"""
from __future__ import annotations

import time

import pandas as pd

from .scorer import FraudScorer


def replay(scorer: FraudScorer, df: pd.DataFrame,
           max_alerts_kept: int = 20) -> dict:
    alerts, tp, fp, fn, tn = [], 0, 0, 0, 0
    start = time.perf_counter()
    for rec in df.itertuples(index=False):
        txn = rec._asdict()
        result = scorer.score(txn, update_history=True)
        flagged = result["decision"] != "approve"
        fraud = int(txn["is_fraud"]) == 1
        tp += flagged and fraud
        fp += flagged and not fraud
        fn += not flagged and fraud
        tn += not flagged and not fraud
        if flagged and len(alerts) < max_alerts_kept:
            alerts.append({
                "transaction_id": txn["transaction_id"],
                "timestamp": str(txn["timestamp"]),
                "account_id": txn["account_id"], "amount": float(txn["amount"]),
                "decision": result["decision"],
                "risk_score": result["risk_score"],
                "was_fraud": fraud,
                "risk_factors": result["risk_factors"]})
    elapsed = time.perf_counter() - start
    return {
        "n_transactions": int(len(df)),
        "alerts_review_or_block": int(tp + fp),
        "true_positives": int(tp), "false_positives": int(fp),
        "false_negatives": int(fn), "true_negatives": int(tn),
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "elapsed_seconds": elapsed,
        "throughput_tps": float(len(df) / elapsed) if elapsed else 0.0,
        "sample_alerts": alerts,
    }
