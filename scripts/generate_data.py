"""Generate the synthetic dataset into storage/ (gitignored) + a small sample."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud_detection.config import PROJECT_ROOT, STORAGE_DIR
from fraud_detection.data import generate_transactions

if __name__ == "__main__":
    df = generate_transactions()
    STORAGE_DIR.mkdir(exist_ok=True)
    df.to_csv(STORAGE_DIR / "transactions.csv", index=False)
    sample = df.sample(500, random_state=42).sort_values("timestamp")
    sample.to_csv(PROJECT_ROOT / "data" / "sample_transactions.csv", index=False)
    print(f"{len(df)} transactions, fraud rate {df.is_fraud.mean():.4f} "
          f"-> storage/transactions.csv (+ 500-row sample in data/)")
