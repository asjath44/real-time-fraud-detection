import numpy as np
from fraud_detection.model import business_cost, choose_threshold, metrics_at

def test_business_cost_components():
    y = np.array([1, 1, 0, 0]); amounts = np.array([100.0, 50.0, 10.0, 10.0])
    flagged = np.array([True, False, True, False])
    # TP review $8 + FN $50 + FP $8
    assert business_cost(y, amounts, flagged) == 66.0

def test_threshold_prefers_catching_expensive_fraud():
    y = np.array([1, 0, 0, 0]); amounts = np.array([1000.0, 5, 5, 5])
    scores = np.array([0.4, 0.1, 0.2, 0.3])
    t, _ = choose_threshold(y, amounts, scores)
    assert t <= 0.4

def test_metrics_at_perfect():
    y = np.array([1, 1, 0, 0]); amounts = np.array([10.0] * 4)
    m = metrics_at(y, amounts, np.array([0.9, 0.8, 0.1, 0.2]), 0.5)
    assert m["precision"] == 1.0 and m["recall"] == 1.0
    assert m["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}

def test_training_smoke_and_selection(trained):
    r = trained["results"]
    assert r["selected_model"] in r["model_comparison_validation"]
    assert 0 < r["thresholds"]["review"] <= r["thresholds"]["block"] <= 1
    tm = r["test_metrics"]
    assert tm["n"] > 0 and 0 <= tm["pr_auc"] <= 1
    assert tm["confusion_matrix"]["tp"] + tm["confusion_matrix"]["fn"] == tm["n_fraud"]
