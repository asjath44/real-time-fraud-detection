"""Scripted demo: normal purchase, account takeover, card-testing burst."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud_detection.scorer import FraudScorer

scorer = FraudScorer.load()
cases = [
    ("Normal grocery purchase", {
        "account_id": "acct_demo", "amount": 42.50,
        "timestamp": "2026-03-15T11:20:00Z", "merchant_category": "groceries",
        "channel": "card_present", "country": "IN", "home_country": "IN",
        "device_match": True, "account_age_days": 1400}),
    ("Account takeover pattern", {
        "account_id": "acct_demo", "amount": 1250.00,
        "timestamp": "2026-03-16T02:40:00Z", "merchant_category": "crypto",
        "channel": "online", "country": "US", "home_country": "IN",
        "device_match": False, "account_age_days": 1400}),
]
for name, txn in cases:
    print(f"\n=== {name} ===")
    print(json.dumps(scorer.score(txn, update_history=True), indent=2))
print("\n=== Card-testing burst (same account, minutes apart) ===")
for i in range(5):
    txn = {"account_id": "acct_burst", "amount": 1.99,
           "timestamp": f"2026-03-16T03:0{i}:00Z",
           "merchant_category": "online_services", "channel": "online",
           "country": "GB", "home_country": "IN", "device_match": False,
           "account_age_days": 1400}
    r = scorer.score(txn, update_history=True)
    print(f"  attempt {i+1}: score={r['risk_score']:.3f} decision={r['decision']}")
