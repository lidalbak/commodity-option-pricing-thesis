"""Build the two figures of Results Section 5.4 (economic evaluation), in the heatmap style of
make_results_heatmap.py and make_tft_groups_figure.py (blue: better / profit, red: worse / loss).

Usage: python figures/economic_figures.py TABLES OUTPUT

Writes Images/results_hedging_markets.pdf and Images/results_trading_groups.pdf. The values are those of
Table results-overall (MAE, mean over the three seeds), Table results-hedging in Appendix D (hedging gains over one
session, LSTM-MLP mean over the three seeds, from thesis-final/traded-only/seedmean/main/gains_h1.csv) and Table results-where
(closed trading positions by group, mean over the three seeds, from where/roundtrips.parquet), 7 December 2026.
"""

from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize

MARKETS = ["Copper", "Corn", "Crude oil", "Gold", "Lean hogs", "Wheat"]
import tables

TABLES, OUTPUT = tables.arguments()
MAE = {m: (v[0], v[2]) for m, v in tables.overall(TABLES).items()}  # (tree, LSTM-MLP), Table results-overall
GAIN = tables.hedging(TABLES)  # one-session gains (tree_rv, LSTM-MLP mean over seeds, tree_iv)
GROUPS = {r["key"]: r for r in tables.rows(TABLES, "groups_economics")}


def pair(key):
    return float(GROUPS[key]["trading_tree"]), float(GROUPS[key]["trading_lstm"])


ORDER = ["deep_otm_far", "deep_otm", "otm", "atm", "itm"]
# Result of closed positions in percent of the starting cash (tree, LSTM-MLP), Table results-where.
TRADING = [
    ("Moneyness", ["Far OTM", "Deep OTM", "OTM", "ATM", "ITM"], [pair(k) for k in ORDER]),
    ("Liquidity", ["Traded", "Not traded"], [pair("traded"), pair("untraded")]),
    ("All options", [""], [tuple(map(sum, zip(*[pair(k) for k in ORDER])))]),
]

DIV = LinearSegmentedColormap.from_list("div", ["#184f95", "#6da7ec", "#f0efec", "#ec8f8e", "#b8302f"])
plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})


def cells(ax, values, colours, cmap, norm, fmt, dark):
    ax.imshow(colours, cmap=cmap, norm=norm, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, fmt(values[i, j]), ha="center", va="center", fontsize=7.5,
                    color="white" if dark(colours[i, j]) else "#1a1a19")
    ax.set_xticks(np.arange(-0.5, values.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, values.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def colorbar(fig, rect, cmap, norm, ticks, labels, text):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_ticks(ticks)
    cb.set_ticklabels(labels)
    cb.minorticks_off()
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, length=2)
    cb.set_label(text, fontsize=7.5)


def hedging(out: Path) -> None:
    """LSTM-MLP relative to the RV tree (realized volatility): pricing error and hedging error left, by market."""
    v = np.array([[MAE[m][1] / MAE[m][0], (1 - GAIN[m][1]) / (1 - GAIN[m][0])] for m in MARKETS])
    norm = LogNorm(vmin=0.5, vmax=2.0)
    fig = plt.figure(figsize=(3.6, 2.75))
    ax = fig.add_axes([0.25, 0.25, 0.72, 0.52])
    cells(ax, v, v, DIV, norm, lambda x: f"{x:.2f}", lambda c: abs(np.log2(c)) > 0.6)
    ax.set_xticks(range(2), ["Pricing error\n(MAE)", "Risk left\nafter hedging"], fontsize=7.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(MARKETS)), MARKETS, fontsize=8)
    ax.set_title("LSTM–MLP relative to the RV tree", fontsize=8.5, pad=30)
    colorbar(fig, [0.25, 0.12, 0.72, 0.035], DIV, norm, [0.5, 0.67, 1, 1.5, 2], ["0.5", "0.67", "1", "1.5", "2"],
             "below one: LSTM–MLP better,  above one: worse")
    fig.savefig(out)
    print("wrote", out, v.round(2).tolist())


def trading(out: Path) -> None:
    """Result of closed trading positions by option group."""
    norm = Normalize(vmin=-4, vmax=4)
    cmap = DIV.reversed()
    dark = lambda v: abs(v) > 2.4
    fig = plt.figure(figsize=(6.1, 2.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[5, 2, 1], wspace=0.06, left=0.12, right=0.99, top=0.7, bottom=0.42)
    for k, (title, cols, pairs) in enumerate(TRADING):
        v = np.array(pairs).T
        ax = fig.add_subplot(gs[0, k])
        cells(ax, v, v, cmap, norm, lambda x: f"{x:.2f}".replace("-", "−"), dark)
        ax.set_xticks(range(len(cols)), cols, fontsize=7.5)
        ax.xaxis.tick_top()
        ax.set_yticks(range(2), ["RV tree", "LSTM–MLP"] if k == 0 else [], fontsize=8)
        ax.set_title(title, fontsize=8.5, pad=16)
    colorbar(fig, [0.3, 0.2, 0.45, 0.045], cmap, norm, [-4, -2, 0, 2, 4], ["−4", "−2", "0", "2", "4"],
             "loss   ←   result in percent of the starting cash   →   profit")
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    hedging(OUTPUT / "results_hedging_markets.pdf")
    trading(OUTPUT / "results_trading_groups.pdf")
