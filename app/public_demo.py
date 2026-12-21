"""Public walkthrough of a synthetic fraud model with three fixed examples."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud_detection.scorer import FraudScorer


def event(account, amount, timestamp, category, channel, country, known_device):
    return dict(
        account_id=account,
        amount=amount,
        timestamp=timestamp,
        merchant_category=category,
        channel=channel,
        country=country,
        home_country="IN",
        device_match=known_device,
        account_age_days=1400,
    )


def fresh_scorer(template):
    """Share model weights, not transaction history."""
    return FraudScorer(template.model, template.review_threshold, template.block_threshold)


def observed_signals(factors):
    """Coarse descriptions of observed flags, not model explanations."""
    descriptions = {
        "transaction country differs": "Unfamiliar region",
        "unrecognised device": "Unrecognized device",
        "transaction at an unusual hour": "Unusual time",
        "high-risk merchant category": "Merchant-category flag",
        "amount is": "Amount differs from past activity",
        "velocity:": "Recent repeated activity",
        "repeated micro-amounts": "Recent repeated activity",
        "new account": "Limited account history",
    }
    found = list(
        dict.fromkeys(
            label
            for factor in factors
            for prefix, label in descriptions.items()
            if factor.startswith(prefix)
        )
    )
    return ", ".join(found) or "No rule-based flags"


@st.cache_resource
def load_model():
    return FraudScorer.load()


st.set_page_config(page_title="Fraud Detection Walkthrough", page_icon="🛡️")
st.title("Fraud Detection Walkthrough")
st.caption("Fictional transactions only. Not a live payment system.")
st.write("Choose a fixed example to see the model's decisions.")

familiar = event(
    "demo-a", 42.50, "2026-03-15T11:20:00Z", "groceries", "card_present", "IN", True
)
unusual = event(
    "demo-a", 1250.00, "2026-03-16T02:40:00Z", "crypto", "online", "US", False
)
# Use routine fictional context so the history comparison starts from an
# ordinary-looking event. The two replays differ only in access to history.
repeated = [
    event(
        "demo-b", 1.99, f"2026-03-16T03:0{i}:00Z", "online_services", "online", "IN", True
    )
    for i in range(5)
]
examples = (
    ("Normal payment", [familiar], "A routine purchase on a recognized device.", False),
    (
        "Possible account takeover",
        [familiar, unusual],
        "A routine payment is followed by unfamiliar activity.",
        False,
    ),
    (
        "Possible card testing",
        repeated,
        "Both columns replay the same fictional payments. Only access to earlier payments changes.",
        True,
    ),
)
for label, events, note, compare in examples:
    if not st.button(label):
        continue
    try:
        template = load_model()
        scorer = fresh_scorer(template)
        isolated = fresh_scorer(template) if compare else None
        rows = []
        observations = []
        for number, transaction in enumerate(events, start=1):
            result = scorer.score(transaction, update_history=True)
            row = {"Event": number, "With history" if compare else "Decision": result["decision"].capitalize()}
            if isolated is not None:
                row["In isolation"] = isolated.score(transaction)["decision"].capitalize()
            rows.append(row)
            observations.append(observed_signals(result["risk_factors"]))
    except (FileNotFoundError, ImportError, AttributeError, ValueError, TypeError):
        st.error("The demo model could not run. See the repository for the separate public-data benchmark.")
    else:
        st.subheader(label)
        st.write(note)
        st.table(rows)
        st.markdown("**Observed signals**")
        st.caption("These are rule-based flags, not proof of what caused the model decision.")
        for number, signals in enumerate(observations, start=1):
            st.write(f"Event {number}: {signals}")

st.markdown("[Read the separate public-data benchmark](https://github.com/asjath44/real-time-fraud-detection/blob/main/reports/REAL_DATA_BENCHMARK.md)")
