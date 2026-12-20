"""Score one transaction from CLI flags (defaults = suspicious example)."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud_detection.scorer import FraudScorer

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--amount", type=float, default=850.0)
    p.add_argument("--timestamp", default="2026-03-15T02:30:00Z")
    p.add_argument("--merchant-category", default="crypto")
    p.add_argument("--channel", default="online")
    p.add_argument("--country", default="US")
    p.add_argument("--home-country", default="IN")
    p.add_argument("--device-match", action="store_true")
    p.add_argument("--account-age-days", type=int, default=900)
    p.add_argument("--account-id", default="acct_demo")
    a = p.parse_args()
    txn = {"amount": a.amount, "timestamp": a.timestamp,
           "merchant_category": a.merchant_category, "channel": a.channel,
           "country": a.country, "home_country": a.home_country,
           "device_match": a.device_match,
           "account_age_days": a.account_age_days, "account_id": a.account_id}
    print(json.dumps(FraudScorer.load().score(txn), indent=2))
