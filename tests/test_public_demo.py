"""Regression tests for decisions, history, and public explanations."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "public_demo.py"


def run_example(label):
    app = AppTest.from_file(str(APP)).run(timeout=20)
    next(button for button in app.button if button.label == label).click().run(timeout=20)
    assert not app.exception
    assert not app.error
    assert len(app.table) == 1
    return app, app.table[0].value


@pytest.mark.parametrize(
    ("label", "decisions", "expected_signal"),
    [
        ("Normal payment", ["Approve"], "No rule-based flags"),
        ("Possible account takeover", ["Approve", "Block"], "Unrecognized device"),
    ],
)
def test_public_walkthrough_expected_decisions(label, decisions, expected_signal):
    app, rows = run_example(label)
    assert list(rows.columns) == ["Event", "Decision"]
    assert rows["Decision"].tolist() == decisions
    assert any(expected_signal in item.value for item in app.markdown)
    assert any("not proof of what caused" in item.value for item in app.caption)


def test_card_testing_accumulated_history_is_the_only_difference():
    app, rows = run_example("Possible card testing")
    assert list(rows.columns) == ["Event", "With history", "In isolation"]
    # History escalates the burst: first three approve, then review/block.
    # Event 4 is Block with the committed model and Review after CI
    # retrains on freshly generated synthetic data (thresholds differ
    # slightly), so assert the escalation, not one exact label.
    with_history = rows["With history"].tolist()
    assert with_history[:3] == ["Approve", "Approve", "Approve"]
    assert with_history[3] in {"Review", "Block"}
    assert with_history[4] == "Block"
    assert rows["In isolation"].tolist() == ["Approve"] * 5
    assert any("Event 4:" in item.value and "Recent repeated activity" in item.value for item in app.markdown)
    assert not any("Event 1:" in item.value and "Recent repeated activity" in item.value for item in app.markdown)
