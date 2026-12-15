"""Build the figures in the Data chapter.

Usage: python figures/data_figures.py DATA OUTPUT

Reads the 140-return option samples that the LSTM--MLP uses (DATA/<commodity>-140) and
writes three figures to OUTPUT:

futures_paths.pdf
    For each trading day, the futures price of the nearest delivery contract
    with eligible options (line) and the range of prices across all contracts
    with eligible options that day (band). The nearest-contract line is a
    display device only; the models use the contract underlying each option.
sample_distribution.pdf
    Share of each market's observations by moneyness and days to expiry.
    Moneyness is F/K, except for crude oil, where it is F - K in USD/bbl.
realized_volatility.pdf
    30-day realized volatility of the nearest contract on each trading day,
    from the last 30 of the 140 stored returns (the stored realized_volatility
    column of these datasets uses all 140). Crude oil volatility is absolute,
    in USD/bbl per year.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LogNorm

LINE = "#1f3b5c"
BAND = "#9fb3c8"
CRUDE = "Crude oil (WTI)"
CRUDE_SCALE = 100.0  # S in USD/bbl; returns and volatility are stored in units of S

MARKETS = [
    ("Gold", "gold-140", "USD/oz"),
    ("Copper", "copper-140", "cents/lb"),
    ("Crude oil (WTI)", "crudeoil-140", "USD/bbl"),
    ("Corn", "corn-140", "cents/bu"),
    ("Wheat (Chicago SRW)", "wheat-140", "cents/bu"),
    ("Lean hogs", "leanhogs-140", "cents/lb"),
]


def scan(processed: Path, matched: str) -> pl.LazyFrame:
    return pl.scan_parquet(processed / matched / "samples" / "*.parquet")


def rv30(processed: Path, matched: str) -> pl.LazyFrame:
    """Annualized standard deviation of the last 30 returns of each history."""
    return pl.scan_parquet(processed / matched / "sequences.parquet").select(
        pl.col("sequence_id").cast(pl.UInt32),
        (pl.col("returns").list.slice(-30, 30).list.std(ddof=1) * np.sqrt(252)).alias(
            "realized_volatility"
        ),
    )


def style(ax, title: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, lw=0.4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def daily_curve(samples_glob: Path) -> pl.DataFrame:
    """Nearest-contract price and cross-contract range for each trading day."""
    by_contract = (
        pl.scan_parquet(samples_glob)
        .group_by("date", "contract_id")
        .agg(pl.col("futures_price").first())
    )
    return (
        by_contract.sort("date", "contract_id")
        .group_by("date", maintain_order=True)
        .agg(
            pl.col("futures_price").first().alias("nearest"),
            pl.col("futures_price").min().alias("low"),
            pl.col("futures_price").max().alias("high"),
        )
        .sort("date")
        .collect()
    )


def futures_figure(processed: Path, out: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(6.3, 7.2), sharex=True)
    for ax, (title, matched, unit) in zip(axes.flat, MARKETS):
        curve = daily_curve(processed / matched / "samples" / "*.parquet")
        ax.fill_between(
            curve["date"], curve["low"], curve["high"],
            color=BAND, alpha=0.55, lw=0, label="Range across contracts",
        )
        ax.plot(curve["date"], curve["nearest"], color=LINE, lw=0.6, label="Nearest contract")
        style(ax, title, unit)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(out / "futures_paths.pdf")
    plt.close(fig)


def distribution_figure(processed: Path, out: Path) -> None:
    days_edges = np.linspace(7, 730, 42)
    norm = LogNorm(vmin=1e-5, vmax=5e-2)
    fig, axes = plt.subplots(3, 2, figsize=(6.3, 7.4))
    for ax, (title, matched, _) in zip(axes.flat, MARKETS):
        frame = scan(processed, matched).select("futures_price", "strike", "tau").collect()
        days = (frame["tau"] * 365).to_numpy()
        if title == CRUDE:
            x = (frame["futures_price"] - frame["strike"]).to_numpy()
            x_edges = np.linspace(-80, 60, 42)
            xlabel = "$F - K$ (USD/bbl)"
        else:
            x = (frame["futures_price"] / frame["strike"]).to_numpy()
            x_edges = np.linspace(0.5, 1.5, 42)
            xlabel = "$F / K$"
        counts, _, _ = np.histogram2d(x, days, bins=(x_edges, days_edges))
        share = np.where(counts > 0, counts / len(x), np.nan)
        mesh = ax.pcolormesh(x_edges, days_edges, share.T, cmap="Blues", norm=norm, rasterized=True)
        style(ax, title, "Days to expiry")
        ax.grid(False)
        ax.set_xlabel(xlabel, fontsize=8)
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    cax = fig.add_axes((0.25, 0.05, 0.5, 0.012))
    bar = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    bar.set_label("Share of the market's observations per cell", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    fig.savefig(out / "sample_distribution.pdf", dpi=300)
    plt.close(fig)


def volatility_figure(processed: Path, out: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(6.3, 6.6), sharex=True)
    for ax, (title, matched, unit) in zip(axes.flat, MARKETS):
        nearest = (
            scan(processed, matched)
            .select("date", "contract_id", pl.col("sequence_id").cast(pl.UInt32))
            .join(rv30(processed, matched), on="sequence_id")
            .group_by("date", "contract_id")
            .agg(pl.col("realized_volatility").first())
            .sort("date", "contract_id")
            .group_by("date", maintain_order=True)
            .agg(pl.col("realized_volatility").first())
            .sort("date")
            .collect()
        )
        if title == CRUDE:
            values, ylabel = nearest["realized_volatility"] * CRUDE_SCALE, f"{unit} per year"
        else:
            values, ylabel = nearest["realized_volatility"] * 100, "Percent per year"
        ax.plot(nearest["date"], values, color=LINE, lw=0.6)
        style(ax, title, ylabel)
        ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(out / "realized_volatility.pdf")
    plt.close(fig)


def main(processed: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm"})
    futures_figure(processed, out)
    distribution_figure(processed, out)
    volatility_figure(processed, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
