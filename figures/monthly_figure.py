"""Build results_monthly_mae.pdf: monthly MAE of the tree, the MLP-RV and the LSTM-MLP, networks
as the mean over seeds 17, 29 and 43 of each month's MAE.

Usage: python figures/monthly_figure.py TABLES OUTPUT (reads monthly.csv)
"""

from datetime import date

import matplotlib

matplotlib.use("pdf")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import polars as pl

import tables

UNITS = {"copper": "cents/lb", "corn": "cents/bu", "crudeoil": "USD/bbl", "gold": "USD/oz", "leanhogs": "cents/lb", "wheat": "cents/bu"}
SERIES = [("tree", "American tree (RV)", "#8c8c8a", "--", 0.9), ("mlp_rv", "MLP-RV", "#eb6834", "-", 1.0),
          ("lstm_mlp", "LSTM–MLP", "#2a78d6", "-", 1.15)]


def main(source, output):
    monthly = pl.read_csv(source / "monthly.csv")
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": "#9a9a98", "axes.linewidth": 0.6,
                         "xtick.color": "#444", "ytick.color": "#444", "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 2, figsize=(6.1, 6.6), sharex=True)
    for ax, key in zip(axes.flat, tables.KEYS):
        rows = monthly.filter(pl.col("commodity") == key).sort("month")
        days = [date(int(m[:4]), int(m[5:]), 15) for m in rows["month"]]
        for column, label, colour, line, width in SERIES:
            ax.plot(days, rows[column].to_numpy(), color=colour, lw=width, ls=line, label=label)
        ax.set_title(tables.NAME[key], fontsize=9, loc="left")
        ax.set_ylabel(f"MAE ({UNITS[key]})", fontsize=7.5)
        ax.grid(axis="y", color="#e6e6e3", lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output / "results_monthly_mae.pdf")


if __name__ == "__main__":
    main(*tables.arguments())
