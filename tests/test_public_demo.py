"""Smoke-test the fixed-example portfolio app with Streamlit's test runner."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "public_demo.py"


@pytest.mark.parametrize("label,n", [
    ("Normal payment", 1),
    ("Possible account takeover", 2),
    ("Possible card testing", 5),
])
def test_public_walkthrough_renders_an_example(label, n):
    app = AppTest.from_file(str(APP)).run(timeout=20)
    button = next(btn for btn in app.button if btn.label == label)
    button.click().run(timeout=20)
    assert not app.exception
    assert not app.error
    assert len(app.table) == 1
    rows = app.table[0].value
    assert len(rows) == n
    assert list(rows.columns) == ["Example event", "Model decision"]
    assert set(rows["Model decision"]) <= {"Approve", "Review", "Block"}
