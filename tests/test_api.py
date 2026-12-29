from fastapi.testclient import TestClient
from api.main import app
from tests.test_scorer import NORMAL, RISKY

client = TestClient(app)

def test_health():
    r = client.get("/health"); assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_score_endpoint():
    r = client.post("/score", json=RISKY); assert r.status_code == 200
    body = r.json()
    assert body["decision"] in {"approve", "review", "block"}
    assert 0 <= body["risk_score"] <= 1

def test_score_batch_endpoint():
    r = client.post("/score/batch", json=[NORMAL, RISKY])
    assert r.status_code == 200 and len(r.json()["results"]) == 2

def test_model_info_and_metrics():
    assert client.get("/model/info").status_code == 200
    m = client.get("/metrics"); assert m.status_code == 200
    assert "test_metrics" in m.json()

def test_invalid_amount_rejected():
    bad = dict(NORMAL, amount=-5)
    assert client.post("/score", json=bad).status_code == 422

def test_unknown_merchant_and_bad_timestamp_rejected_422():
    assert client.post(
        "/score", json=dict(NORMAL, merchant_category="nope")
    ).status_code == 422
    assert client.post(
        "/score", json=dict(NORMAL, timestamp="not-a-time")
    ).status_code == 422
