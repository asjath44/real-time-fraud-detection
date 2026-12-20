"""Train, compare models, choose cost-based threshold, evaluate on test.

Writes models/fraud_model.joblib, models/model_card.json,
eval/results.json, eval/results.csv, eval/curves.json and latency numbers.
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from fraud_detection.config import PROJECT_ROOT, STORAGE_DIR
from fraud_detection.data import generate_transactions
from fraud_detection.features import build_features
from fraud_detection.model import train_and_evaluate
from fraud_detection.scorer import FraudScorer, benchmark_latency

if __name__ == "__main__":
    cached = STORAGE_DIR / "transactions.csv"
    if cached.exists():
        df = pd.read_csv(cached, parse_dates=["timestamp"])
    else:
        df = generate_transactions()
        STORAGE_DIR.mkdir(exist_ok=True)
        df.to_csv(cached, index=False)
    X = build_features(df)
    out = train_and_evaluate(df, X)
    results = out["results"]
    scorer = FraudScorer.load()
    bench_txns = out["test_frame"].head(300).to_dict("records")
    for t in bench_txns:
        t["timestamp"] = str(t["timestamp"])
    results["latency"] = benchmark_latency(scorer, bench_txns)
    (PROJECT_ROOT / "eval" / "results.json").write_text(json.dumps(results, indent=2))
    (PROJECT_ROOT / "eval" / "curves.json").write_text(json.dumps(out["curves"]))
    tm = results["test_metrics"]
    pd.DataFrame([{"metric": k, "value": v} for k, v in tm.items()
                  if not isinstance(v, dict)]).to_csv(
        PROJECT_ROOT / "eval" / "results.csv", index=False)
    print(f"selected={results['selected_model']} "
          f"review_threshold={results['thresholds']['review']:.3f} "
          f"block_threshold={results['thresholds']['block']:.3f}")
    print(f"TEST n={tm['n']} fraud={tm['n_fraud']} PR-AUC={tm['pr_auc']:.4f} "
          f"ROC-AUC={tm['roc_auc']:.4f} precision={tm['precision']:.4f} "
          f"recall={tm['recall']:.4f} F1={tm['f1']:.4f} "
          f"FPR={tm['false_positive_rate']:.4f}")
    print(f"cost saved vs approve-all: ${tm['cost_saved_usd']:,.0f} "
          f"({tm['cost_saved_pct']:.1f}%) | latency mean "
          f"{results['latency']['mean_ms']:.2f} ms p95 "
          f"{results['latency']['p95_ms']:.2f} ms")
