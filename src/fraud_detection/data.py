"""Synthetic transaction generator.

ALL DATA IS SYNTHETIC. It is generated from documented behavioural
assumptions so the full ML pipeline (features -> training -> thresholding ->
real-time scoring) can be built, tested and measured offline. It is not
real payment data and performance on it does not transfer to production.

Fraud is injected as labelled patterns on top of legitimate behaviour:
- account takeover: foreign country + unknown device + large amount, odd hour
- card testing: bursts of tiny online transactions in minutes
- velocity burst: many mid-size transactions in a short window
- high-risk merchant: gift cards / crypto / cash advance, amount anomaly
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (
    CHANNELS, COUNTRIES, MERCHANT_CATEGORIES, N_ACCOUNTS,
    N_TRANSACTIONS, RANDOM_SEED, SIMULATION_DAYS, TARGET_FRAUD_RATE,
)

LEGIT_CATEGORY_P = np.array([0.20, 0.16, 0.10, 0.16, 0.05, 0.06, 0.10,
                             0.06, 0.06, 0.015, 0.01, 0.025])
LEGIT_CATEGORY_P = LEGIT_CATEGORY_P / LEGIT_CATEGORY_P.sum()
FRAUD_CATEGORY_P = np.array([0.02, 0.02, 0.02, 0.10, 0.08, 0.22, 0.12,
                             0.01, 0.03, 0.16, 0.14, 0.08])
FRAUD_CATEGORY_P = FRAUD_CATEGORY_P / FRAUD_CATEGORY_P.sum()
HOUR_P = np.array([1, 0.6, 0.4, 0.3, 0.4, 0.8, 1.6, 2.6, 3.4, 3.8, 4.0, 4.2,
                   4.4, 4.2, 4.0, 3.9, 3.9, 4.1, 4.4, 4.6, 4.2, 3.4, 2.4, 1.6],
                  dtype=float)
HOUR_P = HOUR_P / HOUR_P.sum()
START = pd.Timestamp("2026-01-01", tz="UTC")


def generate_transactions(n: int = N_TRANSACTIONS, n_accounts: int = N_ACCOUNTS,
                          seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate `n` labelled synthetic transactions, sorted by time."""
    rng = np.random.default_rng(seed)
    # --- accounts -------------------------------------------------------
    home_country = rng.choice(COUNTRIES, size=n_accounts,
                              p=[0.55, 0.15, 0.07, 0.07, 0.05, 0.04, 0.04, 0.03])
    account_age = rng.integers(5, 3000, size=n_accounts)
    typical_amount = np.exp(rng.normal(np.log(45), 0.7, size=n_accounts))

    n_fraud = int(round(n * TARGET_FRAUD_RATE))
    n_legit = n - n_fraud
    rows: list[dict] = []

    def base_time() -> pd.Timestamp:
        day = rng.integers(0, SIMULATION_DAYS)
        hour = rng.choice(24, p=HOUR_P)
        return START + pd.Timedelta(days=int(day), hours=int(hour),
                                    minutes=int(rng.integers(0, 60)),
                                    seconds=int(rng.integers(0, 60)))

    # --- legitimate -----------------------------------------------------
    activity = np.exp(rng.normal(0, 0.9, size=n_accounts)); activity /= activity.sum()
    acct = rng.choice(n_accounts, size=n_legit, p=activity)
    for a in acct:
        travelling = rng.random() < 0.06
        rows.append({
            "timestamp": base_time(),
            "account_id": f"acct_{a:05d}",
            "amount": float(np.round(max(1.0, rng.lognormal(
                np.log(typical_amount[a]), 0.75)), 2)),
            "merchant_category": rng.choice(MERCHANT_CATEGORIES, p=LEGIT_CATEGORY_P),
            "channel": rng.choice(CHANNELS, p=[0.45, 0.30, 0.22, 0.03]),
            "country": (rng.choice(COUNTRIES) if travelling else home_country[a]),
            "home_country": home_country[a],
            "device_match": bool(rng.random() > 0.08),
            "account_age_days": int(account_age[a]),
            "is_fraud": 0,
            "fraud_pattern": "none",
        })

    # --- fraud patterns ---------------------------------------------------
    patterns = ["account_takeover", "card_testing", "velocity_burst",
                "high_risk_merchant"]
    made = 0
    while made < n_fraud:
        a = int(rng.integers(0, n_accounts))
        pattern = patterns[made % len(patterns)]
        t0 = base_time()
        if pattern == "card_testing":
            burst = min(rng.integers(4, 9), n_fraud - made)
            for i in range(burst):
                rows.append({
                    "timestamp": t0 + pd.Timedelta(minutes=int(i * rng.integers(1, 4))),
                    "account_id": f"acct_{a:05d}",
                    "amount": float(np.round(rng.uniform(0.5, 9.0), 2)),
                    "merchant_category": rng.choice(
                        ["online_services", "gift_cards", "retail"]),
                    "channel": "online",
                    "country": rng.choice(COUNTRIES),
                    "home_country": home_country[a],
                    "device_match": False,
                    "account_age_days": int(account_age[a]),
                    "is_fraud": 1, "fraud_pattern": pattern,
                })
                made += 1
            continue
        if pattern == "velocity_burst":
            burst = min(rng.integers(4, 8), n_fraud - made)
            for i in range(burst):
                rows.append({
                    "timestamp": t0 + pd.Timedelta(minutes=int(i * rng.integers(5, 25))),
                    "account_id": f"acct_{a:05d}",
                    "amount": float(np.round(rng.lognormal(np.log(90), 0.6), 2)),
                    "merchant_category": rng.choice(MERCHANT_CATEGORIES, p=FRAUD_CATEGORY_P),
                    "channel": rng.choice(["online", "mobile_app", "card_present"],
                                          p=[0.5, 0.3, 0.2]),
                    "country": (home_country[a] if rng.random() < 0.5
                                else rng.choice(COUNTRIES)),
                    "home_country": home_country[a],
                    "device_match": bool(rng.random() < 0.5),
                    "account_age_days": int(account_age[a]),
                    "is_fraud": 1, "fraud_pattern": pattern,
                })
                made += 1
            continue
        if pattern == "account_takeover":
            rows.append({
                "timestamp": t0.replace(hour=int(rng.choice([0, 1, 2, 3, 4, 23]))),
                "account_id": f"acct_{a:05d}",
                "amount": float(np.round(max(50.0, rng.lognormal(
                    np.log(typical_amount[a] * 4), 0.8)), 2)),
                "merchant_category": rng.choice(MERCHANT_CATEGORIES, p=FRAUD_CATEGORY_P),
                "channel": rng.choice(["online", "mobile_app"], p=[0.7, 0.3]),
                "country": rng.choice([c for c in COUNTRIES if c != home_country[a]]),
                "home_country": home_country[a],
                "device_match": bool(rng.random() < 0.15),
                "account_age_days": int(account_age[a]),
                "is_fraud": 1, "fraud_pattern": pattern,
            })
        else:  # high_risk_merchant
            rows.append({
                "timestamp": t0,
                "account_id": f"acct_{a:05d}",
                "amount": float(np.round(max(30.0, rng.lognormal(
                    np.log(typical_amount[a] * 2.5), 0.8)), 2)),
                "merchant_category": rng.choice(
                    ["gift_cards", "crypto", "cash_advance", "electronics"],
                    p=[0.35, 0.3, 0.15, 0.2]),
                "channel": rng.choice(["online", "atm", "card_present"],
                                      p=[0.6, 0.15, 0.25]),
                "country": (home_country[a] if rng.random() < 0.6
                            else rng.choice(COUNTRIES)),
                "home_country": home_country[a],
                "device_match": bool(rng.random() < 0.65),
                "account_age_days": int(account_age[a]),
                "is_fraud": 1, "fraud_pattern": pattern,
            })
        made += 1

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "transaction_id", [f"txn_{i:06d}" for i in range(len(df))])
    return df
