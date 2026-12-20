"""Generate REPORT.md + PDF report from measured eval/results.json.

All numbers are read from results at generation time, so the report can
never drift from the measured evaluation.
"""
import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "eval" / "results.json").read_text())
TM, TH, LAT = R["test_metrics"], R["thresholds"], R["latency"]
CMP = R["model_comparison_validation"]
STREAM = {}
sp = ROOT / "eval" / "streaming_results.json"
if sp.exists():
    STREAM = json.loads(sp.read_text())

SECTIONS = [
    ("1. Problem", f"""Payment fraud must be stopped in the milliseconds before a
transaction completes, at a fraud prevalence near {TM['prevalence']*100:.2f}% in this
dataset. At that imbalance, accuracy is meaningless (approving everything is
{(1-TM['prevalence'])*100:.1f}% accurate and catches nothing), so the system is optimised
and judged on PR-AUC, precision/recall at a business-cost-chosen threshold,
false-positive rate, and expected cost versus approving everything."""),
    ("2. Data (synthetic)", f"""All data is synthetic, generated with seed 42:
{R['data']['n_total']:,} transactions over 90 simulated days for 2,500 accounts,
{R['data']['fraud_rate']*100:.2f}% fraud. Fraud is injected as four labelled patterns —
account takeover, card testing, velocity bursts, high-risk merchant abuse —
while legitimate behaviour includes travel, new devices and large purchases
so classes overlap. This validates methodology and engineering; it does not
estimate production performance."""),
    ("3. Features and leakage controls", """Features are causal / point-in-time:
velocity counts and sums (1h/24h), time since last transaction, and amount
ratio to the account's recent median use only earlier transactions of the
same account. Geo/device mismatch, merchant risk, hour, account age and
amount transforms complete the set. The identical feature builder serves
training, API, CLI and streaming, eliminating train/serve skew. Splits are
time-based (60/20/20), so evaluation is always on the future."""),
    ("4. Models compared", f"""Logistic Regression (scaled, class-weighted) reached
validation PR-AUC {CMP['logistic_regression']['validation_pr_auc']:.4f}; HistGradientBoosting
(class-weighted) reached {CMP['hist_gradient_boosting']['validation_pr_auc']:.4f} and was
selected. Both handle the ~0.8% prevalence with class weighting; PR-AUC is
the selection metric because ROC-AUC flatters at low prevalence."""),
    ("5. Threshold and business cost", f"""The review threshold ({TH['review']:.3f}) was
chosen on validation data by minimising business cost: a missed fraud costs
its transaction amount, a false alarm costs $8 of review/friction. The block
threshold ({TH['block']:.3f}) is the lowest score with validation precision at least
90%. Thresholds were frozen before touching the test set. Decisions are
approve / review / block, each with inspectable risk factors."""),
    ("6. Held-out test results", f"""Test set: n={TM['n']:,}, fraud={TM['n_fraud']}
(prevalence {TM['prevalence']*100:.2f}%). PR-AUC {TM['pr_auc']:.4f}, ROC-AUC
{TM['roc_auc']:.4f}, precision {TM['precision']:.4f}, recall {TM['recall']:.4f}, F1
{TM['f1']:.4f}, false-positive rate {TM['false_positive_rate']*100:.3f}%, alert rate
{TM['alert_rate']*100:.2f}%. Confusion matrix: TP={TM['confusion_matrix']['tp']},
FP={TM['confusion_matrix']['fp']}, FN={TM['confusion_matrix']['fn']},
TN={TM['confusion_matrix']['tn']:,}. Expected cost ${TM['system_cost_usd']:,.0f} versus
${TM['approve_all_cost_usd']:,.0f} for approving everything — a saving of
${TM['cost_saved_usd']:,.0f} ({TM['cost_saved_pct']:.1f}%) under the stated cost model.
Note many injected frauds are micro-amount card tests, which caps the dollar
saving even at high recall."""),
    ("7. Real-time performance", f"""Single-transaction scoring latency measured over
{LAT['n']} transactions in this environment: mean {LAT['mean_ms']:.2f} ms, p50
{LAT['p50_ms']:.2f} ms, p95 {LAT['p95_ms']:.2f} ms (shared-CPU environment; p95 includes
scheduling spikes). """ + (f"""Streaming replay of the {STREAM['n_transactions']:,}
test transactions in timestamp order, with cold-start per-account state,
flagged {STREAM['alerts_review_or_block']} alerts at precision
{STREAM['precision']:.3f} / recall {STREAM['recall']:.3f} and
{STREAM['throughput_tps']:.0f} transactions/second single-threaded. Streaming recall is
slightly below batch recall because account history starts empty at replay
start — an honest cold-start effect.""" if STREAM else "")),
    ("8. Explainability", """Global drivers are measured by permutation importance
(drop in validation PR-AUC). Per transaction, the scorer returns a plain
risk-factor list derived from that transaction's own feature values (geo
mismatch, unknown device, velocity, amount anomaly, night hour, high-risk
merchant, card-testing pattern). This is an inspectable explanation, not a
claim of exact model attribution; SHAP would be the production upgrade."""),
    ("9. Limitations", """Synthetic authored patterns are cleaner than real fraud;
absolute metrics will not transfer. No real labels, chargeback delay, concept
drift, adversarial adaptation, or network/graph features are modelled.
Probabilities from a class-weighted model are ranking scores, not calibrated
probabilities. The $8 false-alarm cost is an assumption; real thresholding
needs the operator's true review capacity and loss data."""),
    ("10. Future work", """Calibrated probabilities (isotonic/Platt on validation),
graph features (shared devices/IPs across accounts), sequence models over
account history, drift monitoring with scheduled retraining, champion/
challenger shadow deployment, and analyst feedback loops for label
correction."""),
    ("11. Interview talking points", """Why PR-AUC over accuracy/ROC at 0.8%
prevalence; causal velocity features and time-based splits as leakage
controls; threshold as a business-cost decision, not 0.5; approve/review/
block bands matched to review capacity; cold-start effects in streaming;
train/serve skew avoided by one shared feature builder; honest synthetic
data caveats."""),
]


def write_markdown():
    lines = ["# Project 3 — Real-Time Fraud Detection: Report", "",
             "> Synthetic data (seed 42). All metrics measured by "
             "`scripts/train.py`; see `eval/results.json`.", ""]
    for title, body in SECTIONS:
        lines += [f"## {title}", "", body.replace("\n", " "), ""]
    lines += ["## Figures", ""]
    for name in ["architecture", "pr_roc_curves", "confusion_matrix",
                 "feature_importance", "score_distribution", "threshold_cost"]:
        lines.append(f"![{name}](figures/{name}.png)")
        lines.append("")
    (ROOT / "reports" / "REPORT.md").write_text("\n".join(lines))


def write_pdf():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    out = ROOT / "reports" / "Project_3_Fraud_Detection_Report.pdf"
    with PdfPages(out) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69)); fig.patch.set_facecolor("#0f172a")
        fig.text(0.5, 0.72, "Real-Time Fraud\nDetection System", ha="center",
                 fontsize=30, weight="bold", color="white")
        fig.text(0.5, 0.58, "Project 3 of 10 — AI/ML Engineer portfolio",
                 ha="center", fontsize=13, color="#93c5fd")
        fig.text(0.5, 0.47, f"Test PR-AUC {TM['pr_auc']:.3f} · precision "
                 f"{TM['precision']:.3f} · recall {TM['recall']:.3f}\n"
                 f"n={TM['n']:,} held-out · prevalence {TM['prevalence']*100:.2f}%",
                 ha="center", fontsize=12, color="white")
        fig.text(0.5, 0.36, "Synthetic data · causal features · cost-based\n"
                 "thresholding · streaming simulation", ha="center",
                 fontsize=11, color="#cbd5e1")
        fig.text(0.5, 0.12, "Asjath Ahamed · github.com/asjath44",
                 ha="center", fontsize=10, color="#94a3b8")
        pdf.savefig(fig); plt.close(fig)
        for title, body in SECTIONS:
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.08, 0.93, title, fontsize=16, weight="bold",
                     color="#0f172a")
            wrapped = "\n".join(textwrap.wrap(body.replace("\n", " "), 92))
            fig.text(0.08, 0.88, wrapped, fontsize=10.5, va="top",
                     color="#1e293b", linespacing=1.55)
            pdf.savefig(fig); plt.close(fig)
        for name in ["architecture", "pr_roc_curves", "confusion_matrix",
                     "feature_importance", "score_distribution",
                     "threshold_cost"]:
            img = plt.imread(ROOT / "reports" / "figures" / f"{name}.png")
            fig = plt.figure(figsize=(8.27, 11.69))
            ax = fig.add_axes([0.05, 0.25, 0.9, 0.55]); ax.imshow(img)
            ax.axis("off")
            fig.text(0.5, 0.88, name.replace("_", " ").title(),
                     ha="center", fontsize=15, weight="bold")
            pdf.savefig(fig); plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    write_markdown(); write_pdf()
