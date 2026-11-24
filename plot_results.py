"""Rebuild the README figures from the recorded CSV files."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


reports = Path(__file__).resolve().parent / "reports"
figures = reports / "figures"
figures.mkdir(exist_ok=True)
sizes = [10_000, 30_000, 100_000, 200_000, 428_319]
colors = ["#64748b", "#9333ea", "#0284c7", "#0f766e", "#c2410c"]
histories = {size: pd.read_csv(reports / "history" / f"history_{size}.csv") for size in sizes}
updated = pd.concat(
    [pd.read_csv(reports / "detokenized" / f"result_detokenized_{size}.csv") for size in sizes],
    ignore_index=True,
)
times = pd.read_csv(reports / "training_times.csv").set_index("train_size")

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": "#334155",
    "axes.titleweight": "bold",
    "grid.color": "#cbd5e1",
})


def plot_scale(filename, title, ylabel, values, precision):
    fig, ax = plt.subplots(figsize=(7.1, 3.65), layout="constrained")
    ax.plot(sizes, values, marker="o", markersize=6, linewidth=2, color="#0369a1")
    ax.set(title=title, ylabel=ylabel, xlabel="Training pairs (log scale)", xscale="log")
    ax.set_xticks(sizes, ["10K", "30K", "100K", "200K", "428K"])
    ax.minorticks_off()
    ax.margins(x=.12, y=.22)
    ax.grid(axis="y", alpha=.55)
    for size, value in zip(sizes, values):
        ax.annotate(f"{value:.{precision}f}", (size, value), xytext=(0, 9),
                    textcoords="offset points", ha="center", color="#0f172a")
    fig.savefig(figures / filename, dpi=160)
    plt.close(fig)


plot_scale("bleu.png", "BLEU by training corpus size", "BLEU (1,000 test pairs)",
           updated["bleu"], 2)
plot_scale("chrf.png", "chrF by training corpus size", "chrF (1,000 test pairs)",
           updated["chrf"], 2)
plot_scale("validation-loss.png", "Final validation loss by training corpus size",
           "Cross-entropy at epoch 5", [histories[size]["val_loss"].iloc[-1] for size in sizes], 3)
plot_scale("training-time.png", "Time for five training epochs", "Minutes (RTX 2070)",
           times.loc[sizes, "training_minutes"], 2)

fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.2, 4), layout="constrained")
for ax, column, title in zip(axes, ["train_loss", "val_loss"], ["Training", "Validation"]):
    for size, color in zip(sizes, colors):
        history = histories[size]
        ax.plot(history["epoch"], history[column], marker="o", markersize=4,
                label=f"{size:,}", linewidth=1.6, color=color)
    ax.set(title=title, xlabel="Epoch", xticks=range(1, 6))
    ax.grid(axis="y", alpha=.55)
axes[0].set_ylabel("Cross-entropy")
axes[0].legend(title="Training pairs", fontsize=8)
fig.suptitle("Training and validation loss across all five runs", fontweight="bold")
fig.savefig(figures / "loss-by-epoch.png", dpi=160)
plt.close(fig)
