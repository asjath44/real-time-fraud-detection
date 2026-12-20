"""Benchmark the fraud pipeline's model family on REAL public data.

Dataset: ULB Credit Card Fraud — 284,807 real European card transactions
from two days in September 2013, 492 frauds (0.172%), collected by
Worldline and the Machine Learning Group of ULB (Université Libre de
Bruxelles). Features V1-V28 are PCA-anonymised; only Time and Amount are
untransformed.

Source: OpenML dataset 1597 ("creditcard"), licence listed by OpenML as
"Public": https://www.openml.org/d/1597
Please cite: Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and
Gianluca Bontempi. "Calibrating Probability with Undersampling for
Unbalanced Classification." Symposium on Computational Intelligence and
Data Mining (CIDM), IEEE, 2015.

The raw file is downloaded to gitignored storage/ and is never committed.
No account or API key is needed (unlike IEEE-CIS, which requires Kaggle
authentication). Note: sklearn's fetch_openml drops the Time column
(OpenML marks it as the row id), so this script downloads the ARFF file
directly from OpenML and parses it with scipy to keep Time for the
time-ordered split.

Methodology mirrors the synthetic pipeline: time-ordered 60/20/20 split,
Logistic Regression baseline vs class-weighted HistGradientBoosting,
review threshold chosen on validation by business cost (missed fraud =
transaction amount; false alarm / review = 8 currency units, the same
stated assumption as the synthetic system), frozen, then applied once to
the held-out test period. Time is used only for splitting, never as a
feature.

Usage:
    PYTHONPATH=src python scripts/benchmark_real_data.py
    PYTHONPATH=src python scripts/benchmark_real_data.py --data path/to/creditcard.arff
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud_detection.config import FALSE_POSITIVE_COST_USD, RANDOM_SEED  # noqa: E402
from fraud_detection.model import choose_threshold  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OPENML_DATA_ID = 1597
OPENML_URL = "https://www.openml.org/d/1597"
# Direct ARFF download for OpenML dataset 1597 (file id 1673544).
DOWNLOAD_URL = "https://openml.org/data/v1/download/1673544/creditcard.arff"
DEFAULT_DATA_PATH = PROJECT_ROOT / "storage" / "creditcard.arff"
RESULTS_JSON = PROJECT_ROOT / "reports" / "real_data_benchmark.json"
RESULTS_MD = PROJECT_ROOT / "reports" / "REAL_DATA_BENCHMARK.md"
FIGURE_PNG = PROJECT_ROOT / "reports" / "figures" / "real_data_pr_curve.png"
FIGURE_SVG = PROJECT_ROOT / "reports" / "figures" / "real_data_pr_curve.svg"

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURES = PCA_FEATURES + ["log_amount"]


def download_dataset(path: Path = DEFAULT_DATA_PATH) -> Path:
    """Download the OpenML ARFF file to gitignored storage/ (once)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"Downloading OpenML dataset {OPENML_DATA_ID} -> {path} ...")
        urllib.request.urlretrieve(DOWNLOAD_URL, path)
    return path


def load_dataset(path: Path) -> pd.DataFrame:
    """Load the ARFF file into a DataFrame sorted by Time."""
    data, _meta = arff.loadarff(path)
    df = pd.DataFrame({name: np.asarray(data[name]) for name in data.dtype.names})
    if df["Class"].dtype == object:  # ARFF nominal labels arrive as bytes
        df["Class"] = df["Class"].map(
            lambda v: int(v.decode() if isinstance(v, bytes) else v))
    df["Class"] = df["Class"].astype(int)
    for col in ["Time", "Amount", *PCA_FEATURES]:
        df[col] = df[col].astype(float)
    return df.sort_values("Time", kind="mergesort").reset_index(drop=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """V1-V28 (PCA) + log1p(Amount). Time is split-only, never a feature."""
    X = df[PCA_FEATURES].copy()
    X["log_amount"] = np.log1p(df["Amount"].clip(lower=0))
    return X[FEATURES]


def time_split(df: pd.DataFrame):
    """Time-ordered 60/20/20 split (df must already be sorted by Time)."""
    n = len(df)
    i, j = int(n * 0.6), int(n * 0.8)
    return df.iloc[:i], df.iloc[i:j], df.iloc[j:]


def make_models() -> dict[str, Pipeline]:
    """Same model family and hyperparameters as the synthetic pipeline."""
    return {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                       random_state=RANDOM_SEED))]),
        "hist_gradient_boosting": Pipeline([
            ("clf", HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                class_weight="balanced", random_state=RANDOM_SEED))]),
    }


def metrics_at(y: np.ndarray, amounts: np.ndarray, scores: np.ndarray,
               threshold: float) -> dict:
    """Test metrics at a frozen threshold, with the stated cost model.

    Amounts are in the dataset's own currency units (the source does not
    name the currency); the 8-unit review/false-alarm cost is the same
    documented assumption as the synthetic system, not a measured price.
    """
    flagged = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, flagged, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    system_cost = float(amounts[(y == 1) & ~flagged].sum()
                        + FALSE_POSITIVE_COST_USD * (fp + tp))
    approve_all = float(amounts[y == 1].sum())
    return {
        "n": int(len(y)), "n_fraud": int(y.sum()),
        "prevalence": float(y.mean()),
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "threshold": float(threshold),
        "precision": float(precision), "recall": float(recall),
        "f1": float(2 * precision * recall / (precision + recall))
        if precision + recall else 0.0,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "alert_rate": float(flagged.mean()),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp),
                             "fn": int(fn), "tp": int(tp)},
        "system_cost_currency_units": system_cost,
        "approve_all_cost_currency_units": approve_all,
        "cost_saved_currency_units": approve_all - system_cost,
        "cost_saved_pct": float((approve_all - system_cost) / approve_all * 100)
        if approve_all else 0.0,
    }


def run_benchmark(df: pd.DataFrame) -> tuple[dict, dict]:
    """Train both models, freeze threshold on validation, evaluate test."""
    train, val, test = time_split(df)
    splits = {}
    for name, part in [("train", train), ("validation", val), ("test", test)]:
        splits[name] = {
            "n": int(len(part)), "n_fraud": int(part["Class"].sum()),
            "prevalence": float(part["Class"].mean()),
            "time_min_seconds": float(part["Time"].min()),
            "time_max_seconds": float(part["Time"].max()),
        }
    Xtr, ytr = build_features(train), train["Class"].to_numpy()
    Xva, yva = build_features(val), val["Class"].to_numpy()
    Xte, yte = build_features(test), test["Class"].to_numpy()
    amt_va, amt_te = val["Amount"].to_numpy(), test["Amount"].to_numpy()

    models, curves = {}, {}
    for name, model in make_models().items():
        model.fit(Xtr, ytr)
        va_scores = model.predict_proba(Xva)[:, 1]
        te_scores = model.predict_proba(Xte)[:, 1]
        # Threshold chosen on validation business cost, frozen for test.
        threshold, _ = choose_threshold(yva, amt_va, va_scores)
        models[name] = {
            "validation_pr_auc": float(average_precision_score(yva, va_scores)),
            "validation_roc_auc": float(roc_auc_score(yva, va_scores)),
            "threshold_chosen_on_validation": float(threshold),
            "test_metrics": metrics_at(yte, amt_te, te_scores, threshold),
        }
        prec, rec, _ = precision_recall_curve(yte, te_scores)
        curves[name] = (rec, prec)
    selected = max(models, key=lambda k: models[k]["validation_pr_auc"])
    results = {
        "dataset": {
            "name": "ULB Credit Card Fraud (OpenML 1597 'creditcard')",
            "source_url": OPENML_URL,
            "download_url": DOWNLOAD_URL,
            "licence_as_listed_by_openml": "Public",
            "creators": ["Andrea Dal Pozzolo", "Olivier Caelen",
                         "Gianluca Bontempi"],
            "citation": ("Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson "
                         "and Gianluca Bontempi. Calibrating Probability with "
                         "Undersampling for Unbalanced Classification. "
                         "Symposium on Computational Intelligence and Data "
                         "Mining (CIDM), IEEE, 2015."),
            "description": ("284,807 real European card transactions over two "
                            "days in September 2013, 492 frauds (0.172%); "
                            "collected by Worldline and the Machine Learning "
                            "Group of ULB. V1-V28 are PCA-anonymised; only "
                            "Time and Amount are untransformed."),
            "n_total": int(len(df)), "n_fraud": int(df["Class"].sum()),
            "prevalence": float(df["Class"].mean()),
            "committed_to_repo": False,
        },
        "methodology": {
            "split": "time-ordered 60/20/20 by Time (seconds since first "
                     "transaction); Time used for splitting only, not a feature",
            "features": FEATURES,
            "models": "Logistic Regression baseline vs class-weighted "
                      "HistGradientBoosting (same hyperparameters as the "
                      "synthetic pipeline)",
            "threshold": "chosen on validation by minimising business cost "
                         "(missed fraud = amount; false alarm/review = 8 "
                         "currency units, stated assumption), frozen for test",
            "seed": RANDOM_SEED,
        },
        "splits": splits,
        "models": models,
        "selected_model_by_validation_pr_auc": selected,
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return results, curves


def make_figure(curves: dict, results: dict) -> None:
    prevalence = results["splits"]["test"]["prevalence"]
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = {"logistic_regression": "Logistic Regression",
              "hist_gradient_boosting": "HistGradientBoosting"}
    for name, (rec, prec) in curves.items():
        pr = results["models"][name]["test_metrics"]["pr_auc"]
        ax.plot(rec, prec, label=f"{labels[name]} (PR-AUC {pr:.3f})")
    ax.axhline(prevalence, linestyle="--", color="grey",
               label=f"Random baseline (prevalence {prevalence:.4f})")
    ax.set_xlabel("Recall (held-out test period)")
    ax.set_ylabel("Precision")
    ax.set_title("Real-data benchmark: precision-recall\n"
                 "ULB Credit Card Fraud (OpenML 1597), time-ordered test split")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    FIGURE_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PNG, dpi=150)
    fig.savefig(FIGURE_SVG)
    plt.close(fig)


def _row(name: str, m: dict) -> str:
    cm = m["confusion_matrix"]
    return (f"| {name} | {m['pr_auc']:.3f} | {m['roc_auc']:.3f} | "
            f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
            f"{m['false_positive_rate'] * 100:.3f}% | "
            f"TP {cm['tp']} · FP {cm['fp']} · FN {cm['fn']} · TN {cm['tn']:,} |")


def write_markdown(results: dict) -> None:
    ds, sp, models = results["dataset"], results["splits"], results["models"]
    sel = results["selected_model_by_validation_pr_auc"]
    tm = models[sel]["test_metrics"]
    lines = [
        "# Real-data benchmark — ULB Credit Card Fraud",
        "",
        "The synthetic pipeline in this repository validates methodology on "
        "authored patterns. This benchmark checks the **same model family and "
        "methodology on real, messy public data**, so the numbers below are "
        "not comparable to the synthetic headline metrics — they answer a "
        "different question: *does the approach hold up on real fraud?*",
        "",
        "## Dataset",
        "",
        f"- **{ds['name']}** — [{ds['source_url']}]({ds['source_url']}), "
        f"licence as listed by OpenML: **{ds['licence_as_listed_by_openml']}**. "
        "Downloaded by `scripts/benchmark_real_data.py` into gitignored "
        "`storage/`; the dataset itself is **not committed** to this repo.",
        f"- {ds['description']}",
        f"- Creators: {', '.join(ds['creators'])}. Please cite: "
        f"*{ds['citation']}*",
        "- IEEE-CIS Fraud Detection was considered but requires a Kaggle "
        "account/authentication, so this openly downloadable dataset was "
        "used instead.",
        "",
        "## Methodology",
        "",
        f"- {results['methodology']['split']}.",
        "- Features: V1–V28 (PCA components) + log1p(Amount). No causal "
        "velocity/geo/device features are possible here — the anonymisation "
        "removes account identity, which is itself a real-world limitation.",
        f"- {results['methodology']['models']}.",
        f"- Threshold: {results['methodology']['threshold']}.",
        "",
        "## Splits (time-ordered)",
        "",
        "| Split | Transactions | Fraud | Prevalence | Time window (s) |",
        "|---|---|---|---|---|",
    ]
    for name in ["train", "validation", "test"]:
        s = sp[name]
        lines.append(
            f"| {name} | {s['n']:,} | {s['n_fraud']} | "
            f"{s['prevalence'] * 100:.3f}% | "
            f"{s['time_min_seconds']:,.0f}–{s['time_max_seconds']:,.0f} |")
    lines += [
        "",
        "## Held-out test results (threshold frozen from validation)",
        "",
        "| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | FPR | Confusion |",
        "|---|---|---|---|---|---|---|---|",
        _row("Logistic Regression",
             models["logistic_regression"]["test_metrics"]),
        _row("HistGradientBoosting",
             models["hist_gradient_boosting"]["test_metrics"]),
        "",
        "Note the honest nuance: Logistic Regression edges validation PR-AUC "
        "(0.756 vs 0.754) and catches more fraud at its cost-chosen threshold, "
        "while HistGradientBoosting is far more precise on test (0.846 vs "
        "0.504, only 10 false alarms) with higher F1. On real data the two "
        "models are close — unlike the synthetic set, where the gap was "
        "clear. With only 57 validation and 75 test frauds, small ranking "
        "differences are within noise.",
        "",
        f"Selected by validation PR-AUC: **{sel}** "
        f"(validation PR-AUC {models[sel]['validation_pr_auc']:.3f}, "
        f"threshold {models[sel]['threshold_chosen_on_validation']:.3f}). "
        f"Under the stated cost model it saves "
        f"{tm['cost_saved_currency_units']:,.0f} of "
        f"{tm['approve_all_cost_currency_units']:,.0f} currency units of "
        f"fraud loss vs approve-all ({tm['cost_saved_pct']:.1f}%). Amounts are "
        "in the dataset's own currency units (the source does not name the "
        "currency) and the 8-unit review cost is a stated assumption, not a "
        "measured price.",
        "",
        "![Real-data precision-recall curve](figures/real_data_pr_curve.png)",
        "",
        "## Honest limitations",
        "",
        "- **PCA-anonymised features**: V1–V28 have no business meaning, so "
        "per-transaction risk-factor explanations (a headline feature of the "
        "synthetic system) are impossible on this data.",
        "- **Two days in September 2013, European cardholders**: not "
        "representative of India/Sri Lanka/Middle East payment fraud today, "
        "and too short to measure drift, seasonality or adversarial "
        "adaptation. It is a reality check, not a regional benchmark.",
        "- Prevalence here is 0.172% overall vs 0.80% in the synthetic data, "
        "so precision at a given recall is naturally lower; PR-AUC values "
        "across the two datasets are not directly comparable.",
        "- Labels are as provided; chargeback delay and label noise in the "
        "original collection are unknown.",
        "",
        "Raw measurements: [`real_data_benchmark.json`](real_data_benchmark.json). "
        "Reproduce with `PYTHONPATH=src python scripts/benchmark_real_data.py` "
        "(downloads ~150 MB ARFF from OpenML on first run; no account needed).",
        "",
    ]
    RESULTS_MD.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH,
                        help="path to creditcard.arff (downloaded if absent)")
    args = parser.parse_args()
    path = download_dataset(args.data)
    df = load_dataset(path)
    print(f"Loaded {len(df):,} transactions, {int(df['Class'].sum())} fraud "
          f"({df['Class'].mean() * 100:.3f}%)")
    results, curves = run_benchmark(df)
    RESULTS_JSON.write_text(json.dumps(results, indent=2))
    write_markdown(results)
    make_figure(curves, results)
    for name, m in results["models"].items():
        tm = m["test_metrics"]
        print(f"{name}: val PR-AUC {m['validation_pr_auc']:.4f} | "
              f"test PR-AUC {tm['pr_auc']:.4f} ROC-AUC {tm['roc_auc']:.4f} "
              f"P {tm['precision']:.3f} R {tm['recall']:.3f} "
              f"F1 {tm['f1']:.3f} FPR {tm['false_positive_rate'] * 100:.3f}% "
              f"CM {tm['confusion_matrix']}")
    print(f"Wrote {RESULTS_JSON}, {RESULTS_MD}, {FIGURE_PNG}, {FIGURE_SVG}")


if __name__ == "__main__":
    main()
