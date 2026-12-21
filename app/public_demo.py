"""Public walkthrough of the synthetic fraud model with fixed example inputs."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud_detection.scorer import FraudScorer


def event(account, amount, timestamp, category, channel, country, known_device):
    return dict(
        account_id=account, amount=amount, timestamp=timestamp,
        merchant_category=category, channel=channel, country=country,
        home_country="IN", device_match=known_device, account_age_days=1400,
    )


@st.cache_resource
def load_model():
    return FraudScorer.load()


st.set_page_config(page_title="Fraud Detection Walkthrough", page_icon="🛡️")
st.title("Fraud Detection Walkthrough")
st.caption("Fictional transactions only. Not a live payment system.")
st.write("Choose a fixed example to see the model's decisions.")

familiar = event("demo-a", 42.50, "2026-03-15T11:20:00Z", "groceries", "card_present", "IN", True)
unusual = event("demo-a", 1250.00, "2026-03-16T02:40:00Z", "crypto", "online", "US", False)
repeated = [
    event("demo-b", 1.99, f"2026-03-16T03:0{i}:00Z", "online_services", "online", "GB", False)
    for i in range(5)
]
examples = (
    ("Normal payment", [familiar], "A routine purchase on a recognized device."),
    ("Possible account takeover", [familiar, unusual], "A routine payment is followed by unfamiliar activity."),
    ("Possible card testing", repeated, "This example lets the model consider earlier fictional transactions in the same sequence."),
)
for label, events, note in examples:
    if st.button(label):
        try:
            template = load_model()
            scorer = FraudScorer(template.model, template.review_threshold, template.block_threshold)
            rows = [
                {"Example event": i, "Model decision": scorer.score(txn, update_history=True)["decision"].capitalize()}
                for i, txn in enumerate(events, start=1)
            ]
        except (FileNotFoundError, ImportError, AttributeError, ValueError, TypeError):
            st.error("The demo model could not run. Check the repository for the separate public-data benchmark.")
        else:
            st.subheader(label)
            st.write(note)
            st.table(rows)

st.markdown("[Read the separate public-data benchmark](https://github.com/asjath44/real-time-fraud-detection/blob/main/reports/REAL_DATA_BENCHMARK.md)")
