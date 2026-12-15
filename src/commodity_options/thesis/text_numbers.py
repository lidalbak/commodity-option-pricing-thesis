"""Numbers that the thesis gives only in its text, not in a table or figure.

    python -m commodity_options.thesis.text_numbers --data data/datasets --results results --output tables

Writes text_numbers.csv with one row per number (item, commodity, value), from the 140-return
samples of the Data chapter, the split rows of the stored runs and the error cube of
thesis.pricing (errors.parquet in the output folder):

  futures_band_width_pct   Figure data-futures: median width of the band across contracts,
                           relative to the nearest contract
  rate_min_pct, rate_max_pct  Section 3: range of the risk-free rates
  nonpositive_strikes      Section 3: crude oil observations with a strike at or below zero, by contract
  outside_plot_pct         Figure data-distribution: crude oil observations outside the plotted range
  traded_share_min/max_pct Results 5.5: training rows left when training only on traded options,
                           per window, relative to the main network's training rows (seed 17)
  cap_removed_pct          Appendix B: training rows removed by the cap of 250,000 rows, mean over windows
  window_seed_spread_pct   Appendix A: median over windows of the largest MAE of seeds 17, 29 and 43
                           relative to the smallest

The wheat sessions of Appendix D are in the hedging report (largest_sessions.csv), and the
transformer search in the search report (plans select).
"""

import argparse
from pathlib import Path

import polars as pl

from .common import COMMODITIES, MAIN_SEEDS, runs, write

CAP = 250_000
CRUDE_RANGE = (-80, 60)  # F - K range plotted in figures/data_figures.py


def samples(data, commodity):
    return pl.scan_parquet(str(Path(data) / f"{commodity}-140" / "samples/*.parquet"))


def data_numbers(data):
    rows = []
    for c in COMMODITIES:
        by_contract = samples(data, c).group_by("date", "contract_id").agg(pl.col("futures_price").first())
        curve = (by_contract.sort("date", "contract_id").group_by("date", maintain_order=True)
                 .agg(pl.col("futures_price").first().alias("nearest"), pl.col("futures_price").min().alias("low"),
                      pl.col("futures_price").max().alias("high")).collect())
        width = ((curve["high"] - curve["low"]) / curve["nearest"]).median()
        rows.append({"item": "futures_band_width_pct", "commodity": c, "value": 100 * width})
    rates = pl.concat([samples(data, c).select("rate").collect() for c in COMMODITIES])["rate"]
    rows += [{"item": "rate_min_pct", "commodity": "all", "value": 100 * rates.min()},
             {"item": "rate_max_pct", "commodity": "all", "value": 100 * rates.max()}]
    crude = samples(data, "crudeoil").select("contract_id", "futures_price", "strike").collect()
    nonpositive = crude.filter(pl.col("strike") <= 0).group_by("contract_id").len().sort("contract_id")
    rows += [{"item": "nonpositive_strikes", "commodity": r["contract_id"], "value": r["len"]} for r in nonpositive.iter_rows(named=True)]
    x = crude["futures_price"] - crude["strike"]
    rows.append({"item": "outside_plot_pct", "commodity": "crudeoil",
                 "value": 100 * float(((x < CRUDE_RANGE[0]) | (x > CRUDE_RANGE[1])).mean())})
    return rows


def train_rows(run):
    return pl.scan_parquet(run / "split_rows.parquet").filter(pl.col("split") == "train").select(pl.len()).collect().item()


def training_numbers(results):
    rows = []
    for c in COMMODITIES:
        main, traded = runs(Path(results) / "lstm-main", c, 17), runs(Path(results) / "lstm-traded-only", c, 17)
        windows = pl.DataFrame([{"main": train_rows(main[m]), "traded": train_rows(traded[m])} for m in main if m in traded])
        share = windows["traded"] / windows["main"]
        removed = (1 - CAP / windows["main"]).clip(lower_bound=0)
        rows += [{"item": "traded_share_min_pct", "commodity": c, "value": 100 * share.min()},
                 {"item": "traded_share_max_pct", "commodity": c, "value": 100 * share.max()},
                 {"item": "cap_removed_pct", "commodity": c, "value": 100 * removed.mean()}]
    return rows


def seed_numbers(errors):
    monthly = (errors.filter((pl.col("source") == "lstm-main") & pl.col("seed").is_in(list(MAIN_SEEDS)))
               .group_by("commodity", "month", "seed").agg((pl.col("abs").sum() / pl.col("n").sum()).alias("mae")))
    spread = monthly.group_by("commodity", "month").agg((pl.col("mae").max() / pl.col("mae").min() - 1).alias("spread"))
    return [{"item": "window_seed_spread_pct", "commodity": "all", "value": 100 * spread["spread"].median()}]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="folder of the datasets")
    parser.add_argument("--results", type=Path, required=True, help="folder of merged studies")
    parser.add_argument("--output", type=Path, required=True, help="table folder (with errors.parquet)")
    args = parser.parse_args()
    rows = data_numbers(args.data) + training_numbers(args.results)
    rows += seed_numbers(pl.read_parquet(args.output / "errors.parquet"))
    table = pl.DataFrame(rows, schema={"item": pl.String, "commodity": pl.String, "value": pl.Float64})
    with pl.Config(tbl_rows=-1, tbl_width_chars=120, float_precision=2):
        print(write(table, args.output, "text_numbers"))


if __name__ == "__main__":
    main()
