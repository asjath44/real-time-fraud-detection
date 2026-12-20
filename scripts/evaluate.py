"""Print the measured evaluation summary from eval/results.json."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud_detection.config import PROJECT_ROOT

if __name__ == "__main__":
    r = json.loads((PROJECT_ROOT / "eval" / "results.json").read_text())
    print(json.dumps({k: r[k] for k in
                      ["data", "model_comparison_validation", "selected_model",
                       "thresholds", "test_metrics", "latency"]}, indent=2))
