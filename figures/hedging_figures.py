"""Build Images/results_hedging.pdf (Appendix D): one-session hedge gain of the IV tree and the
LSTM-MLP minus that of the RV tree, by calendar year, equal-weighted mean over the six markets.

Usage: python figures/hedging_figures.py TABLES OUTPUT (reads hedging_groups.csv)
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl

import tables

METHODS = [
    ("tree_rv", "RV tree", "#1f3b5c", "-", "o"),
    ("tree_iv", "IV tree", "#7f8c9a", "--", "s"),
    ("network", "LSTM–MLP", "#c0392b", "-", "^"),
]


def main(source, output):
    years = (pl.read_csv(source / "hedging_groups.csv").filter(pl.col("dim") == "year")
             .with_columns(pl.col("group").cast(pl.Int64).alias("year")).sort("year"))
    fig, ax = plt.subplots(1, 1, figsize=(4.6, 2.9))
    for column, label, colour, line, marker in METHODS:
        if column == "tree_rv":
            ax.axhline(0.0, color=colour, lw=0.9, label=label)
            continue
        ax.plot(years["year"], years[column] - years["tree_rv"], color=colour, ls=line,
                marker=marker, ms=3.5, lw=1.1, label=label)
    ax.set_xticks(years["year"].to_list())
    ax.set_title("Gain relative to the RV tree", fontsize=9)
    ax.set_xlabel("Year", fontsize=8)
    ax.set_ylabel("Gain minus RV tree gain", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, lw=0.4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=3, fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(output / "results_hedging.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main(*tables.arguments())
