"""Causal (point-in-time) feature engineering.

Velocity / history features for a transaction use ONLY that account's
earlier transactions — never the transaction itself or the future — so
training features match what a real-time scorer can know at decision time.
The same `make_feature_row` builds the vector for training, the API, the
CLI and the streaming simulator, so there is no train/serve skew.

History state is corruption-resistant: `AccountHistory.stats` never
mutates state and only counts events at or before the scored timestamp,
and `add` keeps events time-sorted, so invalid, out-of-order or
future-dated transactions cannot poison later scores. Transactions are
validated (`validate_txn`) before any history is read or written.
"""
from __future__ import annotations

import bisect
import math
import numbers
from datetime import datetime
from statistics import median

import pandas as pd

from .config import CHANNELS, MERCHANT_RISK

NUMERIC_FEATURES = [
    "amount", "log_amount", "hour", "is_night", "day_of_week", "is_weekend",
    "country_mismatch", "device_mismatch", "account_age_days",
    "merchant_risk", "txn_count_1h", "txn_count_24h", "amount_sum_24h",
    "log_amount_sum_24h", "hours_since_last", "amount_ratio_to_median",
    "is_small_amount",
]
CATEGORICAL_FEATURES = ["merchant_category", "channel"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

_HISTORY_KEYS = ("txn_count_1h", "txn_count_24h", "amount_sum_24h",
                 "hours_since_last", "amount_ratio_to_median")


def _is_number(value) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def as_utc(value) -> pd.Timestamp:
    """Parse a timestamp and normalise to UTC (naive input assumed UTC).

    Training data is UTC, so features (hour, night flag) are computed in
    UTC regardless of the offset a caller supplies, and history
    comparisons never mix naive and aware timestamps.
    """
    if not isinstance(value, (str, datetime, pd.Timestamp)):
        raise ValueError(f"timestamp: unsupported type {type(value).__name__}")
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"timestamp: unparseable value {value!r}") from exc
    if pd.isna(ts):
        raise ValueError("timestamp: missing/NaT value")
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def validate_amount(value) -> float:
    if not _is_number(value) or not math.isfinite(float(value)) \
            or float(value) <= 0:
        raise ValueError(f"amount: must be a finite number > 0, got {value!r}")
    return float(value)


def validate_txn(txn: dict) -> tuple[pd.Timestamp, float]:
    """Reject malformed transactions before they touch history or model.

    Returns (utc_timestamp, amount). Raises ValueError naming the field.
    """
    if not isinstance(txn, dict):
        raise ValueError("transaction: must be a mapping")
    required = ("timestamp", "amount", "merchant_category", "channel",
                "country", "home_country", "device_match", "account_age_days")
    for field in required:
        if field not in txn:
            raise ValueError(f"{field}: missing")
    ts = as_utc(txn["timestamp"])
    amount = validate_amount(txn["amount"])
    if txn["merchant_category"] not in MERCHANT_RISK:
        raise ValueError(
            f"merchant_category: unknown value {txn['merchant_category']!r}")
    if txn["channel"] not in CHANNELS:
        raise ValueError(f"channel: unknown value {txn['channel']!r}")
    for field in ("country", "home_country"):
        if not isinstance(txn[field], str) or not txn[field]:
            raise ValueError(f"{field}: must be a non-empty string")
    # bool and numpy bool_ (from DataFrame rows); numpy bool_ is not a
    # numbers.Real and its type name is 'bool'/'bool_' depending on version.
    if not isinstance(txn["device_match"], bool) \
            and type(txn["device_match"]).__name__ not in ("bool", "bool_"):
        raise ValueError("device_match: must be a boolean")
    age = txn["account_age_days"]
    if not _is_number(age) or not math.isfinite(float(age)) \
            or float(age) < 0 or float(age) != int(float(age)):
        raise ValueError(
            f"account_age_days: must be an integer >= 0, got {age!r}")
    if "account_id" in txn and txn["account_id"] is not None:
        if not isinstance(txn["account_id"], str) or not txn["account_id"]:
            raise ValueError("account_id: must be a non-empty string")
    return ts, amount


def validate_history_stats(history_stats: dict) -> dict:
    """Reject non-finite/negative caller-supplied history stats.

    Without this, NaN stats produce a NaN score whose threshold
    comparisons are all False — silently approving the transaction.
    """
    if not isinstance(history_stats, dict):
        raise ValueError("history_stats: must be a mapping")
    out = {}
    for key in _HISTORY_KEYS:
        if key not in history_stats:
            raise ValueError(f"history_stats.{key}: missing")
        value = history_stats[key]
        if not _is_number(value) or not math.isfinite(float(value)) \
                or float(value) < 0:
            raise ValueError(
                f"history_stats.{key}: must be finite and >= 0, got {value!r}")
        out[key] = float(value)
    return out


class AccountHistory:
    """Per-account rolling state used by batch, streaming and scoring.

    Events are kept time-sorted. `stats` is read-only and causal: it
    counts only events at or before the scored timestamp, so scoring a
    future-dated or out-of-order transaction neither prunes nor leaks
    into other transactions' features. State is intentionally not
    pruned — pruning relative to one timestamp would destroy the
    history an out-of-order earlier transaction legitimately needs
    (the amounts list was already unbounded for the median window).
    """

    def __init__(self) -> None:
        self.events: list[tuple[pd.Timestamp, float]] = []
        self.amounts: list[float] = []  # parallel to events, time order

    def _prior_count(self, ts: pd.Timestamp) -> int:
        return bisect.bisect_right(self.events, ts, key=lambda e: e[0])

    def stats(self, ts: pd.Timestamp, amount: float) -> dict:
        ts = as_utc(ts)
        amount = validate_amount(amount)
        prior = self.events[:self._prior_count(ts)]
        in_24h = [e for e in prior
                  if (ts - e[0]).total_seconds() <= 86400]
        in_1h = [e for e in in_24h
                 if (ts - e[0]).total_seconds() <= 3600]
        med = median(self.amounts[:len(prior)][-50:]) if prior else amount
        return {
            "txn_count_1h": len(in_1h),
            "txn_count_24h": len(in_24h),
            "amount_sum_24h": float(sum(e[1] for e in in_24h)),
            "hours_since_last": (
                (ts - prior[-1][0]).total_seconds() / 3600
                if prior else 720.0),
            "amount_ratio_to_median": float(amount / med) if med > 0 else 1.0,
        }

    def add(self, ts: pd.Timestamp, amount: float) -> None:
        ts = as_utc(ts)
        amount = validate_amount(amount)
        idx = self._prior_count(ts)
        self.events.insert(idx, (ts, amount))
        self.amounts.insert(idx, amount)


def make_feature_row(txn: dict, history_stats: dict) -> dict:
    """Build one model feature row from raw fields + causal history stats."""
    ts, amount = validate_txn(txn)
    stats = validate_history_stats(history_stats)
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
        "txn_count_1h": int(stats["txn_count_1h"]),
        "txn_count_24h": int(stats["txn_count_24h"]),
        "amount_sum_24h": stats["amount_sum_24h"],
        "log_amount_sum_24h": math.log1p(stats["amount_sum_24h"]),
        "hours_since_last": float(min(stats["hours_since_last"], 720.0)),
        "amount_ratio_to_median": float(min(
            stats["amount_ratio_to_median"], 100.0)),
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
