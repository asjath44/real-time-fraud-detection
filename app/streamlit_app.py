"""Streamlit UI: score a transaction and see decision + risk factors."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import streamlit as st
from fraud_detection.config import CHANNELS, COUNTRIES, MERCHANT_CATEGORIES
from fraud_detection.scorer import FraudScorer

st.set_page_config(page_title="Real-Time Fraud Detection", page_icon="🛡️")
st.title("🛡️ Real-Time Fraud Detection")
st.caption("Synthetic-data demo model. Scores are illustrative, not production decisions.")
amount = st.number_input("Amount (USD)", min_value=0.01, value=850.0)
category = st.selectbox("Merchant category", MERCHANT_CATEGORIES, index=10)
channel = st.selectbox("Channel", CHANNELS, index=1)
country = st.selectbox("Transaction country", COUNTRIES, index=1)
home = st.selectbox("Account home country", COUNTRIES, index=0)
device = st.checkbox("Recognised device", value=False)
age = st.number_input("Account age (days)", min_value=0, value=900)
hour = st.slider("Hour of day (UTC)", 0, 23, 2)
if st.button("Score transaction"):
    txn = {"account_id": "acct_ui", "amount": amount,
           "timestamp": f"2026-03-15T{hour:02d}:30:00Z",
           "merchant_category": category, "channel": channel,
           "country": country, "home_country": home,
           "device_match": device, "account_age_days": int(age)}
    result = FraudScorer.load().score(txn)
    st.metric("Risk score", f"{result['risk_score']:.3f}",
              delta=result["decision"].upper())
    st.write("**Decision:**", result["decision"])
    st.write("**Risk factors:**", result["risk_factors"] or "none")
    st.json(result)
