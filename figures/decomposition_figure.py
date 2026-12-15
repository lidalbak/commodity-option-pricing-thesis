"""Build the figure in Results Section 5.1 that splits the LSTM-MLP's gain over the tree into two steps:
from the tree to the MLP-RV (same realized volatility, pricing function learned from settlement prices) and
from the MLP-RV to the LSTM-MLP (return history instead of realized volatility).

Usage: python figures/decomposition_figure.py TABLES OUTPUT

Writes Images/results_decomposition.pdf. MAE values are those of Table results-overall (mean over the three
seeds) and the significance marks follow the Avg. columns of Table results-tests (|t| > 1.96: 5 percent level,
|t| > 2.64: after the Bonferroni correction), 9 December 2026.
"""

from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import tables

MARKETS = ["Copper", "Corn", "Crude oil", "Gold", "Lean hogs", "Wheat"]
TABLES, OUTPUT = tables.arguments()
MAE = tables.overall(TABLES)  # (tree, MLP-RV, LSTM-MLP), Table results-overall
T = tables.tests(TABLES)  # (MLP-RV against tree, LSTM-MLP against MLP-RV), Avg. columns of Table results-tests

LIGHT, DARK, RED, INK = "#6da7ec", "#184f95", "#c8403e", "#1a1a19"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})


def stars(t: float) -> str:
    """Significance of a gain (negative t favours the more advanced model)."""
    if t < -2.64:
        return "**"
    if t < -1.96:
        return "*"
    return ""


def main() -> None:
    fig, ax = plt.subplots(figsize=(5.2, 2.5))
    for i, m in enumerate(MARKETS):
        tree, rv, lstm = MAE[m]
        step1 = 100 * (tree - rv) / tree  # MLP-RV over tree, in percent of the tree's MAE
        total = 100 * (tree - lstm) / tree  # LSTM-MLP over tree
        step2 = total - step1  # LSTM-MLP over MLP-RV, same units
        y = len(MARKETS) - 1 - i
        ax.barh(y, step1, color=LIGHT, height=0.6)
        ax.text(step1 / 2, y, stars(T[m][0]), ha="center", va="center", color=INK, fontsize=8)
        if step2 >= 0:
            ax.barh(y, step2, left=step1, color=DARK, height=0.6)
            ax.text(step1 + step2 / 2, y, stars(T[m][1]), ha="center", va="center", color="white", fontsize=8)
            end = total
        else:
            # The LSTM-MLP is less accurate than the MLP-RV: mark in red the part of the MLP-RV's gain it does not reach.
            ax.barh(y, -step2, left=total, color=RED, height=0.6)
            end = step1
        ax.text(end + 0.8, y, f"{total:.0f}%", ha="left", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(MARKETS)))
    ax.set_yticklabels(MARKETS[::-1])
    ax.set_xlim(0, 62)
    ax.set_xlabel("Lower MAE than the tree (% of the tree's MAE)")
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.legend(
        handles=[
            Patch(color=LIGHT, label="MLP-RV over tree"),
            Patch(color=DARK, label="LSTM–MLP over MLP-RV"),
            Patch(color=RED, label="LSTM–MLP behind MLP-RV"),
        ],
        loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, fontsize=7.5,
        handlelength=1.2, columnspacing=1.2,
    )
    fig.tight_layout()
    out = OUTPUT / "results_decomposition.pdf"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
