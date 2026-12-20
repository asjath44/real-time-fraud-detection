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
