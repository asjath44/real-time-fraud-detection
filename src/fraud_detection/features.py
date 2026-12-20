"""Causal (point-in-time) feature engineering.

Velocity / history features for a transaction use ONLY that account's
earlier transactions — never the transaction itself or the future — so
training features match what a real-time scorer can know at decision time.
The same `make_feature_row` builds the vector for training, the API, the
CLI and the streaming simulator, so there is no train/serve skew.
"""
from __future__ import annotations

import math
from collections import deque
from statistics import median

import pandas as pd

from .config import MERCHANT_RISK

NUMERIC_FEATURES = [
    "amount", "log_amount", "hour", "is_night", "day_of_week", "is_weekend",
    "country_mismatch", "device_mismatch", "account_age_days",
    "merchant_risk", "txn_count_1h", "txn_count_24h", "amount_sum_24h",
    "log_amount_sum_24h", "hours_since_last", "amount_ratio_to_median",
    "is_small_amount",
]
CATEGORICAL_FEATURES = ["merchant_category", "channel"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


class AccountHistory:
    """Per-account rolling state used by batch, streaming and scoring."""

    def __init__(self) -> None:
        self.events: deque[tuple[pd.Timestamp, float]] = deque()
        self.amounts: list[float] = []

    def stats(self, ts: pd.Timestamp, amount: float) -> dict:
        while self.events and (ts - self.events[0][0]).total_seconds() > 86400:
            self.events.popleft()
        last_hour = [e for e in self.events
                     if (ts - e[0]).total_seconds() <= 3600]
        med = median(self.amounts[-50:]) if self.amounts else amount
        return {
            "txn_count_1h": len(last_hour),
            "txn_count_24h": len(self.events),
            "amount_sum_24h": float(sum(e[1] for e in self.events)),
            "hours_since_last": (
                (ts - self.events[-1][0]).total_seconds() / 3600
                if self.events else 720.0),
            "amount_ratio_to_median": float(amount / med) if med > 0 else 1.0,
        }

    def add(self, ts: pd.Timestamp, amount: float) -> None:
        self.events.append((ts, amount))
        self.amounts.append(amount)


def make_feature_row(txn: dict, history_stats: dict) -> dict:
    """Build one model feature row from raw fields + causal history stats."""
    ts = pd.Timestamp(txn["timestamp"])
    amount = float(txn["amount"])
    return {
        "amount": amount,
        "log_amount": math.log1p(amount),
        "hour": ts.hour,
        "is_night": int(ts.hour < 5 or ts.hour >= 23),
        "day_of_week": ts.weekday(),
        "is_weekend": int(ts.weekday() >= 5),
        "country_mismatch": int(txn["country"] != txn["home_country"]),
        "device_mismatch": int(not txn["device_match"]),
        "account_age_days": int(txn["account_age_days"]),
        "merchant_risk": MERCHANT_RISK[txn["merchant_category"]],
        "txn_count_1h": int(history_stats["txn_count_1h"]),
        "txn_count_24h": int(history_stats["txn_count_24h"]),
        "amount_sum_24h": float(history_stats["amount_sum_24h"]),
        "log_amount_sum_24h": math.log1p(float(history_stats["amount_sum_24h"])),
        "hours_since_last": float(min(history_stats["hours_since_last"], 720.0)),
        "amount_ratio_to_median": float(min(
            history_stats["amount_ratio_to_median"], 100.0)),
        "is_small_amount": int(amount < 5.0),
        "merchant_category": txn["merchant_category"],
        "channel": txn["channel"],
    }


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Causal features for a time-sorted transaction frame."""
    histories: dict[str, AccountHistory] = {}
    rows = []
    for rec in df.itertuples(index=False):
        txn = rec._asdict()
        hist = histories.setdefault(txn["account_id"], AccountHistory())
        rows.append(make_feature_row(txn, hist.stats(txn["timestamp"],
                                                     float(txn["amount"]))))
        hist.add(txn["timestamp"], float(txn["amount"]))
    return pd.DataFrame(rows, columns=FEATURES)
