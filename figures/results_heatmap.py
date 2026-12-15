"""Build Images/results_groups.pdf: LSTM-MLP MAE relative to the American tree by group of options.
Seed-mean bucket MAEs of the LSTM-MLP (three seeds) from the full-month predictions.
Usage: python figures/results_heatmap.py TABLES OUTPUT (reads groups.csv and overall.csv)
(7 December 2026: lars-paper-lstm-search/thesis-final/floor-spmax-common/paper/buckets_mean.csv on the flobak pod)."""
import csv, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm

rows = ["Copper", "Corn", "Crude oil", "Gold", "Lean hogs", "Wheat"]
KEYS = ["copper", "corn", "crudeoil", "gold", "leanhogs", "wheat"]
import tables

TABLES, OUTPUT = tables.arguments()
overall = [(v[0], v[2]) for v in tables.overall(TABLES).values()]  # (tree, LSTM-MLP) MAE per market
src = TABLES / "groups.csv"
cells = {(r["commodity"], r["dim"], r["bucket"]): (float(r["tree"]), float(r["lstm"])) for r in csv.DictReader(src.open())}
pick = lambda dim, buckets: [[cells[(c, dim, b)] for b in buckets] for c in KEYS]
maturity = pick("maturity", ["<=30", "31-90", "91-180", ">180"])
moneyness = pick("moneyness", ["deep_otm_far", "deep_otm", "otm", "atm", "itm"])
side = pick("side", ["call", "put"])
groups = [("All options", ["All"], [[r] for r in overall]),
          ("Days to expiry", ["≤30", "31–90", "91–180", ">180"], maturity),
          ("Moneyness", ["Far\nOTM", "Deep\nOTM", "OTM", "ATM", "ITM"], moneyness),
          ("Option type", ["Calls", "Puts"], side)]

cmap = LinearSegmentedColormap.from_list("div", ["#184f95", "#6da7ec", "#f0efec", "#ec8f8e", "#b8302f"])
norm = LogNorm(vmin=0.25, vmax=4.0)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
fig = plt.figure(figsize=(6.1, 2.95))
gs = fig.add_gridspec(2, 4, width_ratios=[1.15, 4, 5, 2], height_ratios=[1, 0.07], hspace=0.28, wspace=0.08,
                      left=0.115, right=0.99, top=0.80, bottom=0.13)
for k, (title, cols, data) in enumerate(groups):
    ax = fig.add_subplot(gs[0, k])
    r = np.array([[l / t for (t, l) in row] for row in data])
    ax.imshow(r, cmap=cmap, norm=norm, aspect="auto")
    for i in range(r.shape[0]):
        for j in range(r.shape[1]):
            v = r[i, j]
            dark = abs(np.log2(v)) > 1.0
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if dark else "#1a1a19")
    ax.set_xticks(range(len(cols)), cols, fontsize=7.5)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.set_yticks(range(len(rows)), rows if k == 0 else [], fontsize=8)
    ax.set_title(title, fontsize=8.5, pad=24)
    # white gaps between cells
    ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True); ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
cax = fig.add_subplot(gs[1, 1:3])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
cb.set_ticks([0.25, 0.5, 1, 2, 4]); cb.set_ticklabels(["0.25", "0.5", "1", "2", "4"])
cb.minorticks_off(); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7, length=2)
cb.set_label("LSTM–MLP more accurate   ←   MAE relative to the tree   →   tree more accurate", fontsize=7.5)
fig.savefig(str(OUTPUT / "results_groups.pdf"))

print("ok")
