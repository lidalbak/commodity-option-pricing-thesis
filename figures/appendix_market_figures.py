"""Build the appendix figures of pricing, hedging and trading by market, against moneyness and days to expiry.

Usage: python figures/appendix_market_figures.py TABLES OUTPUT

Reads pricing_bins.csv (MAE of the tree and the LSTM-MLP), hedging_bins.csv (one-session hedge gain) and
trading_bins.csv (result of closed positions by the option's bin at opening, percent of the starting cash);
the LSTM-MLP is the mean over three seeds. Moneyness x = ln(F/K) for calls and ln(K/F) for puts, bins of
width 0.05 from -0.40 to 0.20 (the end bins pool the tails); days to expiry in seven bins.
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TREE, NET = "#1f3b5c", "#c0392b"
MARKETS = [("copper", "Copper"), ("corn", "Corn"), ("crudeoil", "Crude oil"), ("gold", "Gold"), ("leanhogs", "Lean hogs"), ("wheat", "Wheat")]
DLAB = ["0-14", "15-30", "31-60", "61-90", "91-180", "181-365", "366+"]
SPEC = {
    "pricing": ("app_market_pricing.pdf", "MAE", None),
    "hedging": ("app_market_hedging.pdf", "Hedge gain", (-0.5, 1.0)),
    "trading": ("app_market_trading.pdf", "P&L (%)", None),
}


def series(rows, c, dim, key):
    r = {x["bin"]: x for x in rows if x["commodity"] == c and x["dim"] == dim}
    if dim == "moneyness":
        ks = sorted(r, key=float)
        return [float(k) for k in ks], [float(r[k][key]) for k in ks]
    ks = [k for k in DLAB if k in r]
    return [DLAB.index(k) for k in ks], [float(r[k][key]) for k in ks]


def draw(ax, x, y, color, marker, lim):
    if lim is None:
        ax.plot(x, y, color=color, lw=1.3, marker=marker, ms=3)
        return
    lo, hi = lim
    ax.plot(x, [min(max(v, lo), hi) for v in y], color=color, lw=1.3, marker=marker, ms=3)
    for xx, v in zip(x, y):
        if v < lo:
            ax.annotate(f"{v:.1f}", (xx, lo), xytext=(3, 2), textcoords="offset points", fontsize=5.5, color=color)


def figure(kind, rows, out):
    name, ylabel, lim = SPEC[kind]
    fig, axes = plt.subplots(6, 2, figsize=(6.3, 8.6), gridspec_kw={"width_ratios": [1.15, 1]})
    for i, (c, lab) in enumerate(MARKETS):
        for j, dim in enumerate(("moneyness", "maturity")):
            ax = axes[i, j]
            for key, color, marker in (("tree", TREE, "o"), ("net", NET, "s")):
                x, y = series(rows, c, dim, key)
                draw(ax, x, y, color, marker, lim)
            if lim is not None:
                ax.set_ylim(*lim)
            if kind == "trading":
                ax.axhline(0, color="0.3", lw=0.6)
            ax.tick_params(labelsize=6.5)
            ax.grid(alpha=0.25, lw=0.4)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if dim == "moneyness":
                ax.axvline(0, color="0.6", lw=0.6, ls=":")
                ax.set_xticks([-0.3, -0.2, -0.1, 0.0, 0.1])
                ax.set_xticklabels(["−0.3", "−0.2", "−0.1", "0", "0.1"] if i == 5 else [])
                ax.set_ylabel(f"{lab}\n{ylabel}", fontsize=7.5)
            else:
                ax.set_xticks(range(len(DLAB)))
                ax.set_xticklabels([d.replace("-", "–") for d in DLAB] if i == 5 else [], rotation=30, ha="right")
            if i == 0:
                ax.set_title("By moneyness $x$" if dim == "moneyness" else "By days to expiry", fontsize=8.5)
                if dim == "moneyness":
                    ax.text(0.02, 1.0, "OTM", transform=ax.transAxes, fontsize=6, color="0.45", va="bottom")
                    ax.text(0.98, 1.0, "ITM", transform=ax.transAxes, fontsize=6, color="0.45", va="bottom", ha="right")
    axes[5, 0].set_xlabel("Moneyness $x$", fontsize=7.5)
    axes[5, 1].set_xlabel("Days to expiry", fontsize=7.5)
    handles = [Line2D([], [], color=TREE, lw=1.3, marker="o", ms=3, label="Tree"),
               Line2D([], [], color=NET, lw=1.3, marker="s", ms=3, label="LSTM–MLP")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.025, 1, 1), h_pad=0.6, w_pad=1.0)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


def main(d: Path, img: Path) -> None:
    for kind in SPEC:
        figure(kind, list(csv.DictReader((d / f"{kind}_bins.csv").open())), img / SPEC[kind][0])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
