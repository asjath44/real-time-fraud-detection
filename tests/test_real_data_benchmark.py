"""Tests for the real-data benchmark logic (tiny fixture, no network)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

SPEC = importlib.util.spec_from_file_location(
    "benchmark_real_data",
    Path(__file__).resolve().parents[1] / "scripts" / "benchmark_real_data.py")
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)


def tiny_df(n=3000, seed=0):
    """Synthetic stand-in with the real dataset's schema (not real data)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.02).astype(int)
    data = {"Time": np.sort(rng.uniform(0, 172800, n)),
            "Amount": rng.lognormal(3, 1, n), "Class": y}
    for i in range(1, 29):
        # V14/V17 carry signal, like the real PCA components do.
        shift = -2.0 if i in (14, 17) else 0.0
        data[f"V{i}"] = rng.normal(shift * y, 1, n)
    return pd.DataFrame(data)


def test_time_split_is_ordered_and_sized():
    df = tiny_df()
    train, val, test = bench.time_split(df)
    assert (len(train), len(val), len(test)) == (1800, 600, 600)
    assert train["Time"].max() <= val["Time"].min() <= test["Time"].max()


def test_features_exclude_time_and_class():
    X = bench.build_features(tiny_df(10))
    assert list(X.columns) == bench.FEATURES
    assert "Time" not in X.columns and "Class" not in X.columns
    assert np.allclose(X["log_amount"], np.log1p(tiny_df(10)["Amount"]))


def test_metrics_at_known_values():
    y = np.array([1, 1, 0, 0])
    amounts = np.array([100.0, 50.0, 10.0, 10.0])
    m = bench.metrics_at(y, amounts, np.array([0.9, 0.1, 0.8, 0.2]), 0.5)
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    # FN 50 + 8*(FP+TP) = 66; approve-all = 150
    assert m["system_cost_currency_units"] == 66.0
    assert m["approve_all_cost_currency_units"] == 150.0


def test_run_benchmark_end_to_end_on_fixture():
    results, curves = bench.run_benchmark(tiny_df())
    assert set(results["models"]) == {"logistic_regression",
                                       "hist_gradient_boosting"}
    assert results["dataset"]["committed_to_repo"] is False
    for name, m in results["models"].items():
        tm = m["test_metrics"]
        assert 0 <= tm["pr_auc"] <= 1 and 0 <= tm["roc_auc"] <= 1
        cm = tm["confusion_matrix"]
        assert cm["tp"] + cm["fn"] == tm["n_fraud"]
        assert cm["tp"] + cm["fp"] + cm["tn"] + cm["fn"] == tm["n"]
        assert name in curves
    # Signal-bearing fixture: both models should beat prevalence PR-AUC.
    prevalence = results["splits"]["test"]["prevalence"]
    for m in results["models"].values():
        assert m["test_metrics"]["pr_auc"] > prevalence
