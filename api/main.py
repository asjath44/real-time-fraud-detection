"""FastAPI service: /health /score /score/batch /model/info /metrics."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fraud_detection.config import MODEL_CARD_PATH, PROJECT_ROOT
from fraud_detection.scorer import FraudScorer

app = FastAPI(title="Real-Time Fraud Detection API", version="1.0.0")
_scorer = None

def scorer() -> FraudScorer:
    global _scorer
    if _scorer is None:
        try:
            _scorer = FraudScorer.load()
        except FileNotFoundError:
            raise HTTPException(503, "Model not trained yet: run scripts/train.py")
    return _scorer

class Transaction(BaseModel):
    account_id: str = "acct_demo"
    amount: float = Field(gt=0)
    timestamp: str
    merchant_category: str
    channel: str
    country: str
    home_country: str
    device_match: bool
    account_age_days: int = Field(ge=0)

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _scorer is not None}

@app.post("/score")
def score(txn: Transaction):
    try:
        return scorer().score(txn.model_dump(), update_history=True)
    except ValueError as exc:  # unknown category/channel, bad timestamp...
        raise HTTPException(422, str(exc))

@app.post("/score/batch")
def score_batch(txns: list[Transaction]):
    try:
        return {"results": scorer().score_batch([t.model_dump() for t in txns])}
    except ValueError as exc:
        raise HTTPException(422, str(exc))

@app.get("/model/info")
def model_info():
    if not MODEL_CARD_PATH.exists():
        raise HTTPException(503, "Model card missing: run scripts/train.py")
    return json.loads(MODEL_CARD_PATH.read_text())

@app.get("/metrics")
def metrics():
    path = PROJECT_ROOT / "eval" / "results.json"
    if not path.exists():
        raise HTTPException(503, "No results yet: run scripts/train.py")
    return json.loads(path.read_text())
