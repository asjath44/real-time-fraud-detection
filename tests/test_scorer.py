from fraud_detection.scorer import FraudScorer, risk_factors

NORMAL = {"account_id": "a1", "amount": 40.0, "timestamp": "2026-03-15T11:00:00Z",
          "merchant_category": "groceries", "channel": "card_present",
          "country": "IN", "home_country": "IN", "device_match": True,
          "account_age_days": 1500}
RISKY = {"account_id": "a2", "amount": 1500.0, "timestamp": "2026-03-15T02:30:00Z",
         "merchant_category": "crypto", "channel": "online",
         "country": "US", "home_country": "IN", "device_match": False,
         "account_age_days": 1500}

def _scorer(trained):
    r = trained["results"]
    return FraudScorer(trained["model"], r["thresholds"]["review"],
                       r["thresholds"]["block"])

def test_normal_approved(trained):
    out = _scorer(trained).score(dict(NORMAL))
    assert out["decision"] == "approve" and out["risk_score"] < 0.5

def test_risky_flagged_with_factors(trained):
    out = _scorer(trained).score(dict(RISKY))
    assert out["decision"] in {"review", "block"}
    assert any("country" in f for f in out["risk_factors"])
    assert any("device" in f for f in out["risk_factors"])

def test_decision_bands_monotonic(trained):
    s = _scorer(trained)
    assert s.score(dict(RISKY))["risk_score"] > s.score(dict(NORMAL))["risk_score"]

def test_batch_scoring(trained):
    out = _scorer(trained).score_batch([dict(NORMAL), dict(RISKY)])
    assert len(out) == 2 and all("decision" in o for o in out)

def test_risk_factors_empty_for_clean_row():
    row = {"country_mismatch": 0, "device_mismatch": 0,
           "amount_ratio_to_median": 1.0, "txn_count_1h": 0,
           "txn_count_24h": 1, "is_night": 0, "merchant_risk": 0.02,
           "merchant_category": "groceries", "is_small_amount": 0,
           "account_age_days": 900}
    assert risk_factors(row) == []

def test_streaming_replay_counts(trained, small_df):
    from fraud_detection.streaming import replay
    summary = replay(_scorer(trained), small_df.tail(500))
    total = (summary["true_positives"] + summary["false_positives"]
             + summary["false_negatives"] + summary["true_negatives"])
    assert total == 500 and summary["throughput_tps"] > 0

def test_invalid_transactions_do_not_corrupt_history(trained):
    import pandas as pd
    import pytest
    s = _scorer(trained)
    s.score(dict(NORMAL), update_history=True)
    before = list(s.histories["a1"].events)
    bad_variants = [
        dict(NORMAL, merchant_category="not_a_category"),
        dict(NORMAL, channel="carrier_pigeon"),
        dict(NORMAL, amount=-5.0),
        dict(NORMAL, amount=float("nan")),
        dict(NORMAL, amount=float("inf")),
        dict(NORMAL, timestamp="not-a-time"),
        dict(NORMAL, timestamp=None),
        dict(NORMAL, account_age_days=-1),
        {k: v for k, v in NORMAL.items() if k != "amount"},
    ]
    for bad in bad_variants:
        with pytest.raises(ValueError):
            s.score(bad, update_history=True)
    assert s.histories["a1"].events == before
    # A later valid transaction sees exactly the one valid prior event.
    stats = s.histories["a1"].stats(pd.Timestamp("2026-03-15T11:10:00Z"), 40.0)
    assert stats["txn_count_1h"] == 1 and stats["amount_sum_24h"] == 40.0

def test_history_updated_only_after_successful_prediction():
    import pytest
    class BrokenModel:
        def predict_proba(self, X):
            raise RuntimeError("model exploded")
    s = FraudScorer(BrokenModel(), 0.4, 0.8)
    with pytest.raises(RuntimeError):
        s.score(dict(NORMAL), update_history=True)
    assert s.histories == {}

def test_nan_history_stats_rejected_not_approved(trained):
    import pytest
    s = _scorer(trained)
    stats = {"txn_count_1h": float("nan"), "txn_count_24h": 0,
             "amount_sum_24h": 0.0, "hours_since_last": 720.0,
             "amount_ratio_to_median": 1.0}
    with pytest.raises(ValueError):
        s.score(dict(RISKY), history_stats=stats)

def test_future_probe_does_not_erase_history(trained):
    import pandas as pd
    s = _scorer(trained)
    s.score(dict(NORMAL), update_history=True)
    s.score(dict(NORMAL, timestamp="2026-04-15T11:00:00Z"))  # future probe
    assert len(s.histories["a1"].events) == 1
    stats = s.histories["a1"].stats(pd.Timestamp("2026-03-15T11:10:00Z"), 40.0)
    assert stats["txn_count_1h"] == 1

def test_disabled_block_threshold_never_blocks(trained):
    from fraud_detection.model import BLOCK_THRESHOLD_DISABLED
    s = FraudScorer(trained["model"], 0.0, BLOCK_THRESHOLD_DISABLED)
    out = s.score(dict(RISKY))
    assert out["decision"] == "review"  # flagged for humans, not blocked
