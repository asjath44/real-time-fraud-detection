"""Generate all figures (PNG + SVG) from measured eval results."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
RESULTS = json.loads((ROOT / "eval" / "results.json").read_text())
CURVES = json.loads((ROOT / "eval" / "curves.json").read_text())
TM = RESULTS["test_metrics"]
plt.rcParams.update({"figure.dpi": 150, "font.size": 10})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def architecture():
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.6); ax.axis("off")
    boxes = [
        (0.2, "Transactions\nCLI · API · UI · stream", "#dbeafe"),
        (2.1, "Causal features\nvelocity · geo/device\namount anomaly", "#fef3c7"),
        (4.0, "Model\nHistGradientBoosting\n(class-weighted)", "#dcfce7"),
        (5.9, "Decision bands\napprove / review\n/ block", "#fee2e2"),
        (7.8, "Alerts + risk\nfactors + audit", "#e9d5ff"),
    ]
    for x, label, color in boxes:
        ax.add_patch(FancyBboxPatch((x, 1.3), 1.7, 1.4,
                                    boxstyle="round,pad=0.08",
                                    facecolor=color, edgecolor="#334155"))
        ax.text(x + 0.85, 2.0, label, ha="center", va="center", fontsize=8.5)
    for x in [1.9, 3.8, 5.7, 7.6]:
        ax.annotate("", xy=(x + 0.18, 2.0), xytext=(x, 2.0),
                    arrowprops=dict(arrowstyle="->", lw=1.6))
    ax.text(5, 3.35, "Real-Time Fraud Detection — architecture",
            ha="center", fontsize=13, weight="bold")
    ax.text(5, 0.75, "Training: time-based split · validation cost-based threshold "
            f"(review ≥ {RESULTS['thresholds']['review']:.2f}, "
            f"block ≥ {RESULTS['thresholds']['block']:.2f}) · test once",
            ha="center", fontsize=8.5, style="italic")
    ax.text(5, 0.35, "Synthetic data (seed 42) · offline · no API key",
            ha="center", fontsize=8.5)
    save(fig, "architecture")


def pr_roc():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    pr, roc = CURVES["pr_curve"], CURVES["roc_curve"]
    axes[0].plot(pr["recall"], pr["precision"], color="#dc2626", lw=2)
    axes[0].axhline(TM["prevalence"], ls="--", color="grey",
                    label=f"prevalence {TM['prevalence']:.3f}")
    axes[0].set(title=f"Precision–Recall (PR-AUC {TM['pr_auc']:.3f})",
                xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(roc["fpr"], roc["tpr"], color="#2563eb", lw=2)
    axes[1].plot([0, 1], [0, 1], ls="--", color="grey")
    axes[1].set(title=f"ROC (AUC {TM['roc_auc']:.3f})",
                xlabel="False positive rate", ylabel="True positive rate",
                xlim=(0, 1), ylim=(0, 1.02))
    axes[1].grid(alpha=0.3)
    fig.suptitle("Held-out test set performance", weight="bold")
    save(fig, "pr_roc_curves")


def confusion():
    cm = TM["confusion_matrix"]
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(np.log1p(mat), cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{mat[i, j]:,}", ha="center", va="center",
                    fontsize=15, weight="bold",
                    color="white" if mat[i, j] > 1000 else "#1e3a8a")
    ax.set_xticks([0, 1], ["Approve", "Flag (review/block)"])
    ax.set_yticks([0, 1], ["Legitimate", "Fraud"])
    ax.set_title(f"Confusion matrix — test (n={TM['n']:,})\n"
                 f"precision {TM['precision']:.3f} · recall {TM['recall']:.3f}")
    save(fig, "confusion_matrix")


def importance():
    top = RESULTS["permutation_importance"][:10][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh([d["feature"] for d in top], [d["importance"] for d in top],
            color="#7c3aed")
    ax.set_xlabel("Permutation importance (drop in validation PR-AUC)")
    ax.set_title("Global feature importance (permutation, validation sample)")
    ax.grid(axis="x", alpha=0.3)
    save(fig, "feature_importance")


def score_distribution():
    d = CURVES["score_distribution"]
    edges = np.array(d["bin_edges"]); centres = (edges[:-1] + edges[1:]) / 2
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(centres, np.array(d["legit"]) / max(sum(d["legit"]), 1),
           width=0.045, label="Legitimate", color="#2563eb", alpha=0.75)
    ax.bar(centres, np.array(d["fraud"]) / max(sum(d["fraud"]), 1),
           width=0.045, label="Fraud", color="#dc2626", alpha=0.75)
    ax.axvline(RESULTS["thresholds"]["review"], ls="--", color="#d97706",
               label="review threshold")
    ax.axvline(RESULTS["thresholds"]["block"], ls="--", color="#991b1b",
               label="block threshold")
    ax.set(title="Risk-score distribution by class (test, normalised)",
           xlabel="Risk score", ylabel="Share of class")
    ax.legend(); ax.grid(alpha=0.3)
    save(fig, "score_distribution")


def cost_curve():
    curve = CURVES["cost_curve_validation"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot([c["threshold"] for c in curve], [c["cost_usd"] for c in curve],
            color="#059669", lw=2)
    ax.axvline(RESULTS["thresholds"]["review"], ls="--", color="#d97706",
               label=f"chosen review threshold "
                     f"{RESULTS['thresholds']['review']:.3f}")
    ax.set(title="Validation business cost vs threshold\n"
                 "(missed fraud = amount, false alarm = $8)",
           xlabel="Threshold", ylabel="Total cost (USD)")
    ax.legend(); ax.grid(alpha=0.3)
    save(fig, "threshold_cost")


if __name__ == "__main__":
    architecture(); pr_roc(); confusion(); importance()
    score_distribution(); cost_curve()
