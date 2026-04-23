"""
Plots.py
========
Generates all report-ready plots from your training and experiment results.
Run from your project root:
    python Plots.py

Output: ./plots/ folder containing PNG files ready to drop into your report.
"""

import os
import pickle
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

os.makedirs("./plots", exist_ok=True)
plt.rcParams.update({
    "font.family":  "serif",
    "font.size":    12,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

# ── Load data ──────────────────────────────────────────────────────────────

with open("./checkpoints/training_history.pkl", "rb") as f:
    train_data = pickle.load(f)

with open("./experiments/results.pkl", "rb") as f:
    exp_results = pickle.load(f)

history      = train_data["history"]       # list of dicts per eval epoch
test_metrics = train_data["test_metrics"]  # final test scores

epochs   = [h["epoch"]      for h in history]
loss     = [h["loss"]       for h in history]
ndcg10   = [h["NDCG@10"]    for h in history]
ndcg20   = [h["NDCG@20"]    for h in history]
recall10 = [h["Recall@10"]  for h in history]
recall20 = [h["Recall@20"]  for h in history]

best_epoch = max(history, key=lambda h: h["NDCG@10"])["epoch"]


# ══════════════════════════════════════════════════════════════════════════
# Plot 1 — Training Loss Curve
# ══════════════════════════════════════════════════════════════════════════

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(epochs, loss, color="#2E4057", linewidth=2, label="Training Loss")
ax.axvline(best_epoch, color="#E84855", linestyle="--", linewidth=1.2,
           label=f"Best epoch ({best_epoch})")
ax.set_xlabel("Epoch")
ax.set_ylabel("BCE Loss")
ax.set_title("Training Loss over Epochs")
ax.legend()
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
plt.tight_layout()
plt.savefig("./plots/01_training_loss.png", dpi=150)
plt.close()
print("Saved: 01_training_loss.png")


# ══════════════════════════════════════════════════════════════════════════
# Plot 2 — Validation Metrics over Epochs (NDCG + Recall)
# ══════════════════════════════════════════════════════════════════════════

fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)

# NDCG
axes[0].plot(epochs, ndcg10, color="#2E4057", linewidth=2, label="NDCG@10")
axes[0].plot(epochs, ndcg20, color="#048A81", linewidth=2, linestyle="--", label="NDCG@20")
axes[0].axvline(best_epoch, color="#E84855", linestyle=":", linewidth=1.2,
                label=f"Best epoch ({best_epoch})")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Score")
axes[0].set_title("Validation NDCG over Epochs")
axes[0].legend()

# Recall
axes[1].plot(epochs, recall10, color="#2E4057", linewidth=2, label="Recall@10")
axes[1].plot(epochs, recall20, color="#048A81", linewidth=2, linestyle="--", label="Recall@20")
axes[1].axvline(best_epoch, color="#E84855", linestyle=":", linewidth=1.2,
                label=f"Best epoch ({best_epoch})")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Score")
axes[1].set_title("Validation Recall over Epochs")
axes[1].legend()

plt.suptitle("Validation Metrics over Epochs (Baseline Model)", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("./plots/02_validation_metrics.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved: 02_validation_metrics.png")


# ══════════════════════════════════════════════════════════════════════════
# Plot 3 — Ablation: grouped bar charts (one per hyperparameter axis)
# ══════════════════════════════════════════════════════════════════════════

# Filter out Baseline from ablation — it used a different training setup
ablation = [r for r in exp_results if r["name"] != "Baseline"]

groups = {
    "num_blocks":  ("Number of Attention Blocks", "num_blocks"),
    "hidden_size": ("Hidden Size (d)",             "hidden_size"),
    "num_heads":   ("Number of Attention Heads",   "num_heads"),
    "max_seq_len": ("Maximum Sequence Length",     "max_seq_len"),
}

colors = {"NDCG@10": "#2E4057", "NDCG@20": "#048A81",
          "Recall@10": "#E84855", "Recall@20": "#F4A261"}
metrics = ["Recall@10", "Recall@20", "NDCG@10", "NDCG@20"]

for group_key, (title, x_param) in groups.items():
    subset = sorted(
        [r for r in ablation if r["group"] == group_key],
        key=lambda r: int(r[x_param])
    )
    if not subset:
        continue

    x_labels = [str(r[x_param]) for r in subset]
    x        = np.arange(len(x_labels))
    width    = 0.18
    offsets  = [-1.5, -0.5, 0.5, 1.5]

    fig, ax = plt.subplots(figsize=(8, 5))

    for i, metric in enumerate(metrics):
        key    = f"test_{metric}"
        values = [float(r[key]) for r in subset]
        bars   = ax.bar(x + offsets[i] * width, values, width,
                        label=metric, color=colors[metric], alpha=0.88)
        # Value labels on bars
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.001,
                f"{bar.get_height():.3f}",
                ha="center", va="bottom", fontsize=7.5, rotation=0
            )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel(title)
    ax.set_ylabel("Score")
    ax.set_title(f"Ablation: Varying {title}")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(0, max(
        float(r[f"test_{m}"]) for r in subset for m in metrics
    ) * 1.25)

    fname = f"./plots/03_ablation_{group_key}.png"
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"Saved: {fname}")


# ══════════════════════════════════════════════════════════════════════════
# Plot 4 — Summary bar chart: best config per group vs baseline
# ══════════════════════════════════════════════════════════════════════════

# Best config per ablation group (by NDCG@10)
group_bests = {}
for group_key in groups:
    subset = [r for r in ablation if r["group"] == group_key]
    if subset:
        best = max(subset, key=lambda r: float(r["test_NDCG@10"]))
        group_bests[group_key] = best

# Add baseline from Train.py separately
baseline_entry = {
    "name": "Baseline\n(full train)",
    "test_Recall@10": test_metrics["Recall@10"],
    "test_Recall@20": test_metrics["Recall@20"],
    "test_NDCG@10":   test_metrics["NDCG@10"],
    "test_NDCG@20":   test_metrics["NDCG@20"],
}

summary_entries = [baseline_entry] + [
    {"name": f"Best\n{groups[g][0].split('(')[0].strip()}", **r}
    for g, r in group_bests.items()
]

x_labels = [e["name"] for e in summary_entries]
x        = np.arange(len(x_labels))
width    = 0.18
offsets  = [-1.5, -0.5, 0.5, 1.5]

fig, ax = plt.subplots(figsize=(11, 5))

for i, metric in enumerate(metrics):
    key    = f"test_{metric}"
    values = [float(e[key]) for e in summary_entries]
    bars   = ax.bar(x + offsets[i] * width, values, width,
                    label=metric, color=colors[metric], alpha=0.88)
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.001,
            f"{bar.get_height():.3f}",
            ha="center", va="bottom", fontsize=7, rotation=0
        )

ax.set_xticks(x)
ax.set_xticklabels(x_labels, fontsize=10)
ax.set_ylabel("Score")
ax.set_title("Summary: Baseline vs Best Config per Hyperparameter Group")
ax.legend(loc="upper right", fontsize=9)
ax.set_ylim(0, max(
    float(e[f"test_{m}"]) for e in summary_entries for m in metrics
) * 1.3)

plt.tight_layout()
plt.savefig("./plots/04_summary_comparison.png", dpi=150)
plt.close()
print("Saved: 04_summary_comparison.png")

print("\n✓  All plots saved to ./plots/")