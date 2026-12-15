"""Build results_tft_groups.pdf: the transformer (TFT) against the LSTM-MLP by group of options.
(a) MAE of the TFT relative to the LSTM-MLP by market; (b) one-session hedge gain of the tree, the LSTM-MLP and
the TFT, mean over the six markets; networks are the mean over seeds 17, 29 and 43. Moneyness groups as in
Table results-where.

Usage: python figures/tft_groups_figure.py TABLES OUTPUT (reads transformer_groups.csv, hedging_groups.csv and
hedging_groups_tft.csv)"""
import csv, sys

import tables
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize

MARKETS = ["Copper", "Corn", "Crude oil", "Gold", "Lean hogs", "Wheat"]
KEYS = ["copper", "corn", "crudeoil", "gold", "leanhogs", "wheat"]
# column groups: (title, labels, pricing groups of tft_check.py, hedging groups of the report)
GROUPS = [("All options", ["All"], ["all"], ["all"]),
          ("Moneyness $x$", ["Far\nOTM", "Deep\nOTM", "OTM", "ATM", "ITM"], ["deep_otm_far", "deep_otm", "otm", "atm", "itm"],
           ["deep_otm_far", "deep_otm", "otm", "atm", "itm"]),
          ("Days to expiry", ["0–30", "31–90", "91–180", ">180"], ["<=30", "31-90", "91-180", ">180"],
           ["<= 30d", "31-90d", "91-180d", "> 180d"])]

TABLES, OUTPUT = tables.arguments()
out = OUTPUT / "results_tft_groups.pdf"
ratio = {(r["commodity"], r["group"]): float(r["tft"]) / float(r["lstm"]) for r in tables.rows(TABLES, "transformer_groups")}


def gains(name, col):
    """Gains by group of one hedging table (mean over seeds and markets)."""
    return {r["group"]: float(r[col]) for r in tables.rows(TABLES, name) if r["dim"] in ("all", "moneyness", "maturity")}


tree = gains("hedging_groups", "tree_rv")
hedge = [("Tree", tree), ("LSTM–MLP", gains("hedging_groups", "network")), ("TFT", gains("hedging_groups_tft", "network"))]

div = LinearSegmentedColormap.from_list("div", ["#184f95", "#6da7ec", "#f0efec", "#ec8f8e", "#b8302f"])
dnorm = LogNorm(vmin=0.5, vmax=2.0)        # (a): below one (blue), the TFT is more accurate
hnorm = Normalize(vmin=-0.2, vmax=0.2)     # (b): colour = gain minus the tree's gain; above zero (blue), a better hedge
plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
fig = plt.figure(figsize=(6.1, 5.0))
widths = [len(g[1]) for g in GROUPS]
gs = fig.add_gridspec(3, 3, width_ratios=[1.25] + widths[1:], height_ratios=[6, 1.0, 3],
                      hspace=0.0, wspace=0.08, left=0.13, right=0.99, top=0.83, bottom=0.165)


def panel(row, values, colours, ylabels, cmap, norm, white, top):
    for k, (title, cols, _, _) in enumerate(GROUPS):
        ax = fig.add_subplot(gs[row, k])
        v, c = np.array(values[k]), np.array(colours[k])
        ax.imshow(c, cmap=cmap, norm=norm, aspect="auto")
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                ax.text(j, i, f"{v[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color="white" if white(c[i, j]) else "#1a1a19")
        if top:
            ax.set_xticks(range(len(cols)), cols, fontsize=7.2); ax.xaxis.tick_top()
            ax.set_title(title, fontsize=8.5, pad=24)
        else:
            ax.set_xticks([])
        ax.tick_params(length=0)
        ax.set_yticks(range(len(ylabels)), ylabels if k == 0 else [], fontsize=8)
        ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True); ax.set_yticks(np.arange(-0.5, len(ylabels), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="minor", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        if k == 0:
            first = ax
    return first


def colorbar(x, cmap, norm, ticks, labels, text):
    cax = fig.add_axes((x, 0.085, 0.36, 0.016))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_ticks(ticks); cb.set_ticklabels(labels); cb.minorticks_off(); cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, length=2); cb.set_label(text, fontsize=7.2)


pricing = [[[ratio[(c, g)] for g in grp[2]] for c in KEYS] for grp in GROUPS]
a = panel(0, pricing, pricing, MARKETS, div, dnorm, lambda v: abs(np.log2(v)) > 0.6, True)
hedging = [[[h[g] for g in grp[3]] for _, h in hedge] for grp in GROUPS]
diff = [[[h[g] - tree[g] for g in grp[3]] for _, h in hedge] for grp in GROUPS]
b = panel(2, hedging, diff, [lab for lab, _ in hedge], div.reversed(), hnorm, lambda v: abs(v) > 0.13, False)
fig.text(0.01, 0.975, "(a) Pricing: MAE of the TFT relative to the LSTM–MLP", fontsize=8.5, ha="left", va="top")
fig.text(0.01, b.get_position().y1 + 0.012, "(b) Hedging: one-session hedge gain, mean over the six markets", fontsize=8.5, ha="left", va="bottom")
colorbar(0.15, div, dnorm, [0.5, 0.71, 1, 1.41, 2], ["0.5", "0.71", "1", "1.41", "2"], "(a) Below one: the TFT is more accurate")
colorbar(0.61, div.reversed(), hnorm, [-0.2, -0.1, 0, 0.1, 0.2], ["−20", "−10", "0", "+10", "+20"], "(b) Gain minus the tree's, percentage points")
fig.savefig(str(out))
print("wrote", out)
