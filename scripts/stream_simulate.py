"""Replay the held-out test period as a real-time stream and summarise."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from fraud_detection.config import PROJECT_ROOT, STORAGE_DIR
from fraud_detection.data import generate_transactions
from fraud_detection.scorer import FraudScorer
from fraud_detection.streaming import replay

if __name__ == "__main__":
    cached = STORAGE_DIR / "transactions.csv"
    df = (pd.read_csv(cached, parse_dates=["timestamp"]) if cached.exists()
          else generate_transactions())
    test = df.iloc[int(len(df) * 0.8):]
    summary = replay(FraudScorer.load(), test)
    alerts = summary.pop("sample_alerts")
    print(json.dumps(summary, indent=2))
    print("\nFirst alerts:")
    for a in alerts[:5]:
        print(json.dumps(a))
    (PROJECT_ROOT / "eval" / "streaming_results.json").write_text(
        json.dumps({**summary, "sample_alerts": alerts}, indent=2))
