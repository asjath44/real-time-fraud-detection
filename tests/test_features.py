import pandas as pd
from fraud_detection.features import FEATURES, AccountHistory, build_features, make_feature_row

def _txn(ts, amount=50.0):
    return {"timestamp": ts, "amount": amount, "merchant_category": "retail",
            "channel": "online", "country": "IN", "home_country": "IN",
            "device_match": True, "account_age_days": 500}

def test_feature_columns(small_df):
    X = build_features(small_df)
    assert list(X.columns) == FEATURES and len(X) == len(small_df)

def test_velocity_is_causal():
    hist = AccountHistory()
    t0 = pd.Timestamp("2026-01-01T10:00:00Z")
    s0 = hist.stats(t0, 50.0)
    assert s0["txn_count_1h"] == 0 and s0["txn_count_24h"] == 0
    hist.add(t0, 50.0)
    s1 = hist.stats(t0 + pd.Timedelta(minutes=10), 50.0)
    assert s1["txn_count_1h"] == 1 and s1["amount_sum_24h"] == 50.0
    s2 = hist.stats(t0 + pd.Timedelta(hours=25), 50.0)
    assert s2["txn_count_24h"] == 0  # expired from window

def test_first_transaction_has_no_history(small_df):
    X = build_features(small_df)
    first = small_df.groupby("account_id").head(1).index
    assert (X.loc[first, "txn_count_24h"] == 0).all()

def test_mismatch_and_night_flags():
    stats = {"txn_count_1h": 0, "txn_count_24h": 0, "amount_sum_24h": 0.0,
             "hours_since_last": 720.0, "amount_ratio_to_median": 1.0}
    txn = _txn("2026-01-01T02:00:00Z")
    txn.update(country="US", device_match=False)
    row = make_feature_row(txn, stats)
    assert row["country_mismatch"] == 1 and row["device_mismatch"] == 1
    assert row["is_night"] == 1
