"""Step 4: three simple figures from the small result tables (pandas + matplotlib)."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RESULTS

BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e6e6", "axes.axisbelow": True})
daily = pd.read_csv(f"{RESULTS}/daily_summary.csv")
gate = pd.read_csv(f"{RESULTS}/model_gate.csv")
days = pd.to_datetime(daily.date).dt.strftime("%m-%d")

# 1) daily messages and daily alerts (two panels, one y-axis each)
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
a1.bar(days, daily.messages, color=BLUE, width=0.6)
a1.set_title("Messages per day", loc="left")
a2.bar(days, daily.alerts, color=BLUE, width=0.6)
a2.set_title("Fraud alerts per day (fraud_score ≥ 0.5)", loc="left")
a2.set_xlabel("simulated day (2026)")
fig.tight_layout(); fig.savefig(f"{RESULTS}/fig1_daily_messages_alerts.png", dpi=150)

# 2) share of low-confidence predictions per day
fig, ax = plt.subplots(figsize=(9, 3.5))
ax.plot(days, daily.low_conf_share, color=BLUE, lw=2, marker="o", ms=6)
ax.set_ylim(0, max(0.05, daily.low_conf_share.max() * 1.2))
ax.set_title("Share of messages with max probability < 0.5", loc="left")
ax.set_xlabel("simulated day (2026)")
fig.tight_layout(); fig.savefig(f"{RESULTS}/fig2_low_confidence.png", dpi=150)

# 3) model gate: live model vs retrained candidate on orig_test
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
x, w = range(len(gate)), 0.38
for ax, metric, title in [(axes[0], "accuracy", "Accuracy on orig_test"),
                          (axes[1], "fraud_recall", "Fraud recall on orig_test")]:
    ax.bar([i - w / 2 for i in x], gate[f"current_{metric}"], w, color=BLUE, label="live model")
    ax.bar([i + w / 2 for i in x], gate[f"candidate_{metric}"], w, color=ORANGE, label="candidate")
    ax.set_xticks(list(x), [f"day {d}" for d in gate.day], rotation=45)
    ax.set_ylim(0, 1); ax.set_title(title, loc="left")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(f"{RESULTS}/fig3_model_gate.png", dpi=150)
print("figures saved to", RESULTS)
