"""Central configuration for the fraud detection system."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "fraud_model.joblib"
MODEL_CARD_PATH = PROJECT_ROOT / "models" / "model_card.json"
RESULTS_PATH = PROJECT_ROOT / "eval" / "results.json"
STORAGE_DIR = PROJECT_ROOT / "storage"

RANDOM_SEED = 42
N_TRANSACTIONS = 80_000
N_ACCOUNTS = 2_500
SIMULATION_DAYS = 90
TARGET_FRAUD_RATE = 0.008  # ~0.8% of transactions

# Business cost model (documented assumptions, not measured facts):
# - A missed fraud (false negative) costs the transaction amount (chargeback loss).
# - A false alarm (false positive) costs a fixed analyst-review / friction cost.
# - A correctly flagged fraud also costs one review.
FALSE_POSITIVE_COST_USD = 8.0
REVIEW_COST_USD = 8.0

MERCHANT_CATEGORIES = [
    "groceries", "restaurants", "fuel", "retail", "travel",
    "electronics", "online_services", "pharmacy", "entertainment",
    "gift_cards", "crypto", "cash_advance",
]
# Prior risk score per category (domain assumption, also learned via one-hot).
MERCHANT_RISK = {
    "groceries": 0.02, "restaurants": 0.03, "fuel": 0.04, "retail": 0.08,
    "travel": 0.12, "electronics": 0.22, "online_services": 0.15,
    "pharmacy": 0.03, "entertainment": 0.06, "gift_cards": 0.45,
    "crypto": 0.55, "cash_advance": 0.40,
}
CHANNELS = ["card_present", "online", "mobile_app", "atm"]
COUNTRIES = ["IN", "US", "GB", "AE", "SG", "DE", "AU", "CA"]
