"""Draw reports/results.png from reports/study.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f2328", "#667080", "#e4e7eb"


def stats(runs, name, key):
    values = [r[name][key] * 100 for r in runs]
    return np.mean(values), np.std(values, ddof=1)


def bars(ax, title, names, labels, values, colors):
    where = np.arange(len(names))[::-1]
    means, spreads = zip(*values, strict=True)
    ax.barh(where, means, xerr=spreads, color=colors, height=0.62, error_kw={"ecolor": INK, "lw": 1})
    for y, (mean, spread) in zip(where, values, strict=True):
        ax.text(mean + spread + 1, y, f"{mean:.0f}", va="center", color=INK, fontsize=10)
    ax.set_yticks(where, labels, color=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=11.5, pad=10)
    ax.set_xlim(0, 75)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor=INK)
    ax.set_xlabel("Balanced accuracy on test images (%)", color=MUTED)
    ax.spines[:].set_visible(False)


def main():
    study = json.loads(Path("reports/study.json").read_text())
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [2, 6, 4]})
    leak = ["published split", "clean split"]
    bars(left, "Same model, two test sets", leak, ["Published\nsplit", "Clean\nsplit"],
         [stats(study["leak"], n, "balanced_accuracy") for n in leak], [BLUE] * 2)
    order = ["Each hospital alone", "FedProx", "FedAvg", "SCAFFOLD", "Pooled", "FedAvg + adjusted",
             "SCAFFOLD + adjusted", "Pooled + adjusted"]
    adjusted = [ORANGE if "adjusted" in n else BLUE for n in order]
    bars(middle, "Ways of training, clean split (orange: adjusted for class mix)", order, order,
         [stats(study["methods"], n, "balanced_accuracy") for n in order], adjusted)
    budgets = ["no limit", "epsilon 8", "epsilon 3", "epsilon 1"]
    bars(right, "Stronger privacy, lower accuracy", budgets,
         ["No noise", "ε = 8", "ε = 3", "ε = 1 (strongest)"],
         [stats(study["privacy"], n, "balanced_accuracy") for n in budgets], [BLUE] * 4)
    fig.tight_layout(w_pad=2.5)
    fig.savefig("reports/results.png", dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
