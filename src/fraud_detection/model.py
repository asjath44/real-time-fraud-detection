"""Training, model comparison, cost-based thresholding, evaluation.

Methodology:
- Time-based split (train 60% / validation 20% / test 20% by timestamp):
  the model is always evaluated on the future relative to training,
  matching production and preventing look-ahead leakage.
- Two models compared on validation PR-AUC (the right headline metric at
  ~0.8% prevalence, where ROC-AUC flatters): Logistic Regression baseline
  vs HistGradientBoosting, both with class-imbalance weighting.
- Decision threshold chosen on VALIDATION by minimising business cost
  (missed fraud = transaction amount; false alarm = $8 review cost),
  then frozen and applied once to the held-out test set.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (FALSE_POSITIVE_COST_USD, MODEL_CARD_PATH, MODEL_PATH,
                     RANDOM_SEED, REVIEW_COST_USD)
from .features import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES


def time_split(df: pd.DataFrame, X: pd.DataFrame):
    n = len(df)
    i, j = int(n * 0.6), int(n * 0.8)
    return ((X.iloc[:i], df["is_fraud"].iloc[:i], df.iloc[:i]),
            (X.iloc[i:j], df["is_fraud"].iloc[i:j], df.iloc[i:j]),
            (X.iloc[j:], df["is_fraud"].iloc[j:], df.iloc[j:]))


def make_models() -> dict[str, Pipeline]:
    pre_lr = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)])
    pre_hgb = ColumnTransformer([
        ("num", "passthrough", NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)])
    return {
        "logistic_regression": Pipeline([
            ("pre", pre_lr),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                       random_state=RANDOM_SEED))]),
        "hist_gradient_boosting": Pipeline([
            ("pre", pre_hgb),
            ("clf", HistGradientBoostingClassifier(
                max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                class_weight="balanced", random_state=RANDOM_SEED))]),
    }


def business_cost(y: np.ndarray, amounts: np.ndarray, flagged: np.ndarray) -> float:
    fn = (y == 1) & ~flagged
    fp = (y == 0) & flagged
    tp = (y == 1) & flagged
    return float(amounts[fn].sum() + FALSE_POSITIVE_COST_USD * fp.sum()
                 + REVIEW_COST_USD * tp.sum())


def choose_threshold(y: np.ndarray, amounts: np.ndarray,
                     scores: np.ndarray) -> tuple[float, list[dict]]:
    """Threshold minimising validation business cost (grid search)."""
    curve = []
    best_t, best_cost = 0.5, float("inf")
    for t in np.concatenate([[0.001], np.linspace(0.01, 0.99, 199)]):
        cost = business_cost(y, amounts, scores >= t)
        curve.append({"threshold": float(t), "cost_usd": cost})
        if cost < best_cost:
            best_t, best_cost = float(t), cost
    return best_t, curve


# Sentinel above the maximum possible score: auto-block disabled.
# JSON-serialisable (unlike inf) and unambiguous in the model card/API.
BLOCK_THRESHOLD_DISABLED = 1.01


def choose_block_threshold(y: np.ndarray, scores: np.ndarray,
                           review_t: float) -> float:
    """Lowest threshold above review_t with validation precision >= 0.90.

    If no threshold meets the criterion (too few flagged, or precision
    never reaches 0.90), auto-block is disabled rather than falling
    back to an unevidenced cut-off such as 0.95: flagged transactions
    then go to human review instead of being blocked on a guess.
    """
    for t in np.linspace(max(review_t, 0.05), 0.99, 200):
        flagged = scores >= t
        if flagged.sum() >= 10 and y[flagged].mean() >= 0.90:
            return float(t)
    return BLOCK_THRESHOLD_DISABLED


def metrics_at(y: np.ndarray, amounts: np.ndarray, scores: np.ndarray,
               threshold: float) -> dict:
    flagged = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, flagged, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    cost = business_cost(y, amounts, flagged)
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
        "system_cost_usd": cost,
        "approve_all_cost_usd": approve_all,
        "cost_saved_usd": approve_all - cost,
        "cost_saved_pct": float((approve_all - cost) / approve_all * 100)
        if approve_all else 0.0,
    }


def train_and_evaluate(df: pd.DataFrame, X: pd.DataFrame, save: bool = True) -> dict:
    (Xtr, ytr, dtr), (Xva, yva, dva), (Xte, yte, dte) = time_split(df, X)
    comparison, fitted = {}, {}
    for name, model in make_models().items():
        model.fit(Xtr, ytr)
        va_scores = model.predict_proba(Xva)[:, 1]
        comparison[name] = {
            "validation_pr_auc": float(average_precision_score(yva, va_scores)),
            "validation_roc_auc": float(roc_auc_score(yva, va_scores)),
        }
        fitted[name] = (model, va_scores)
    best_name = max(comparison, key=lambda k: comparison[k]["validation_pr_auc"])
    model, va_scores = fitted[best_name]

    yva_a, amt_va = yva.to_numpy(), dva["amount"].to_numpy()
    threshold, cost_curve = choose_threshold(yva_a, amt_va, va_scores)
    block_t = choose_block_threshold(yva_a, va_scores, threshold)

    te_scores = model.predict_proba(Xte)[:, 1]
    test_metrics = metrics_at(yte.to_numpy(), dte["amount"].to_numpy(),
                              te_scores, threshold)

    # Global explanation: permutation importance on a validation sample.
    sample = Xva.sample(min(4000, len(Xva)), random_state=RANDOM_SEED)
    perm = permutation_importance(
        model, sample, yva.loc[sample.index], n_repeats=3,
        random_state=RANDOM_SEED, scoring="average_precision")
    importance = sorted(
        ({"feature": f, "importance": float(v)}
         for f, v in zip(FEATURES, perm.importances_mean)),
        key=lambda d: -d["importance"])

    prec, rec, _ = precision_recall_curve(yte, te_scores)
    fpr, tpr, _ = roc_curve(yte, te_scores)
    step = max(1, len(prec) // 200)
    curves = {
        "pr_curve": {"precision": prec[::step].tolist(),
                     "recall": rec[::step].tolist()},
        "roc_curve": {"fpr": fpr[::max(1, len(fpr) // 200)].tolist(),
                      "tpr": tpr[::max(1, len(tpr) // 200)].tolist()},
        "cost_curve_validation": cost_curve[::4],
        "score_distribution": {
            "legit": np.histogram(te_scores[yte.to_numpy() == 0],
                                  bins=20, range=(0, 1))[0].tolist(),
            "fraud": np.histogram(te_scores[yte.to_numpy() == 1],
                                  bins=20, range=(0, 1))[0].tolist(),
            "bin_edges": np.linspace(0, 1, 21).tolist()},
    }
    results = {
        "data": {"synthetic": True, "seed": RANDOM_SEED, "n_total": int(len(df)),
                 "fraud_rate": float(df["is_fraud"].mean()),
                 "split": "time-based 60/20/20",
                 "n_train": int(len(dtr)), "n_validation": int(len(dva)),
                 "n_test": int(len(dte))},
        "model_comparison_validation": comparison,
        "selected_model": best_name,
        "thresholds": {"review": threshold, "block": block_t,
                       "chosen_on": "validation business cost "
                       f"(FN=amount, FP=${FALSE_POSITIVE_COST_USD:.0f})"},
        "test_metrics": test_metrics,
        "permutation_importance": importance,
    }
    card = {
        "model": best_name, "features": FEATURES,
        "review_threshold": threshold, "block_threshold": block_t,
        "test_metrics": test_metrics, "data_seed": RANDOM_SEED,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "synthetic_data": True,
    }
    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "review_threshold": threshold,
                     "block_threshold": block_t}, MODEL_PATH)
        MODEL_CARD_PATH.write_text(json.dumps(card, indent=2))
    return {"results": results, "curves": curves, "model": model,
            "test_frame": dte, "test_scores": te_scores}
