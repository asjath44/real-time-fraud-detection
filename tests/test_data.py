from fraud_detection.data import generate_transactions

def test_deterministic_same_seed():
    a = generate_transactions(n=2000, n_accounts=200, seed=3)
    b = generate_transactions(n=2000, n_accounts=200, seed=3)
    assert a.equals(b)

def test_schema_and_sorting(small_df):
    for col in ["transaction_id", "timestamp", "account_id", "amount",
                "merchant_category", "channel", "country", "home_country",
                "device_match", "account_age_days", "is_fraud"]:
        assert col in small_df.columns
    assert small_df["timestamp"].is_monotonic_increasing

def test_fraud_rate_and_patterns(small_df):
    assert 0.003 < small_df["is_fraud"].mean() < 0.02
    patterns = set(small_df.loc[small_df.is_fraud == 1, "fraud_pattern"])
    assert {"account_takeover", "card_testing"} <= patterns

def test_amounts_positive(small_df):
    assert (small_df["amount"] > 0).all()
