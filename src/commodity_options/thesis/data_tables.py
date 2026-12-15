"""Tables of the Data chapter, computed from the datasets.

    python -m commodity_options.thesis.data_tables --data data/datasets --output tables

  data_cleaning     Table data-cleaning: each excluded observation counted under the first
                    condition it fails, in the order of the chapter
  data_descriptive  Table data-descriptive: the final 140-return samples
  data_liquidity    Table data-liquidity: options per day, traded share and gaps, test period
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from .common import COMMODITIES, write

# Builder rejection reasons by condition, in the order of the Data chapter.
CONDITIONS = [
    ("contract_identification", ["invalid_source_expiry", "conflicting_source_expiry", "unsupported_mapping_regime"]),
    ("maturity", ["expiry_outside_sample"]),
    ("invalid_premium", ["nonpositive_or_invalid_premium", "invalid_premium_encoding"]),
    ("no_futures_price", ["missing_futures_settlement"]),
    ("moneyness", ["moneyness_outside_sample"]),
    ("price_bounds", ["below_american_intrinsic", "above_nonnegative_rate_bound"]),
    ("incomplete_history", ["missing_lagged_history"]),
    ("interest_rate", []),  # no observation lacked a lagged Treasury rate
]


def base_dataset(data, commodity):
    """The matched dataset the training data were derived from (crude oil: the corrected one)."""
    return Path(data) / ("crudeoil-matched-v2" if commodity == "crudeoil" else f"{commodity}-matched")


def cleaning(data):
    rows = []
    for commodity in COMMODITIES:
        parent, final = base_dataset(data, commodity), Path(data) / f"{commodity}-140"
        selected = pl.read_parquet(parent / "run.parquet")["selected_rows"][0]
        reasons = pl.read_parquet(parent / "rejections.parquet", columns=["reasons"])["reasons"].str.split(";")
        first = pl.Series([None] * len(reasons), dtype=pl.String)
        for name, codes in reversed(CONDITIONS):
            first = pl.select(pl.when(reasons.list.eval(pl.element().is_in(codes)).list.any()).then(pl.lit(name))
                              .otherwise(first)).to_series()
        counts = dict(first.value_counts().iter_rows())
        kept = pl.scan_parquet(str(final / "samples/*.parquet")).select(pl.len()).collect().item()
        matched = pl.scan_parquet(str(parent / "samples/*.parquet")).select(pl.len()).collect().item()
        # Rows with 30 but not 140 earlier returns are dropped when the history is extended.
        counts["incomplete_history"] = counts.get("incomplete_history", 0) + matched - kept
        rows.append({"commodity": commodity, "observations": selected,
                     **{name: counts.get(name, 0) for name, _ in CONDITIONS},
                     "final": kept, "retained_pct": 100 * kept / selected})
    return pl.DataFrame(rows)


def descriptive(data):
    rows = []
    for commodity in COMMODITIES:
        path = Path(data) / f"{commodity}-140"
        samples = pl.scan_parquet(str(path / "samples/*.parquet")).select(
            "date", "contract_id", "is_call", "strike", "futures_price", "tau", "option_price", "sequence_id",
            "representation" if commodity == "crudeoil" else pl.lit("lognormal").alias("representation")).collect()
        normal = commodity == "crudeoil"
        moneyness = (samples["futures_price"] - samples["strike"]) if normal else samples["futures_price"] / samples["strike"]
        sequences = pl.read_parquet(path / "sequences.parquet").sort("sequence_id")
        returns = np.asarray(sequences["returns"].to_list(), dtype=np.float64)[:, -30:]
        scale = 100.0 if normal else 1.0
        volatility = pl.Series(returns.std(axis=1, ddof=1) * np.sqrt(252) * scale)[samples["sequence_id"].to_numpy()]
        days = samples["tau"] * 365
        rows.append({
            "commodity": commodity, "observations": samples.height, "trading_days": samples["date"].n_unique(),
            "futures_contracts": samples["contract_id"].n_unique(), "return_histories": samples["sequence_id"].n_unique(),
            "calls_pct": 100 * float(samples["is_call"].mean()),
            "moneyness_p10": float(moneyness.quantile(0.1)), "moneyness_median": float(moneyness.median()),
            "moneyness_p90": float(moneyness.quantile(0.9)),
            "days_p10": float(days.quantile(0.1)), "days_median": float(days.median()), "days_p90": float(days.quantile(0.9)),
            "price_over_futures_median_pct": 100 * float((samples["option_price"] / samples["futures_price"].abs()).median()),
            "realized_volatility_median": float(volatility.median()),
            "first_date": samples["date"].min(), "last_date": samples["date"].max(),
        })
    return pl.DataFrame(rows)


def liquidity(data):
    rows = []
    for commodity in COMMODITIES:
        samples = pl.scan_parquet(str(Path(data) / f"{commodity}-140" / "samples/*.parquet")).select(
            "date", "contract_id", "expiry", "is_call", "strike", "volume").collect()
        samples = samples.filter(pl.col("date") >= pl.date(2015, 1, 1))
        day = samples.group_by("date").agg(pl.len().alias("options"), (pl.col("volume") > 0).sum().alias("traded"))
        calendar = day.select("date").sort("date").with_row_index("t")
        series = samples.join(calendar, on="date").group_by("contract_id", "expiry", "is_call", "strike").agg(
            pl.col("t").min().alias("first"), pl.col("t").max().alias("last"), pl.len().alias("days"))
        missing = series["last"] - series["first"] + 1 - series["days"]
        rows.append({"commodity": commodity, "options_median": float(day["options"].median()),
                     "traded_median": float(day["traded"].median()),
                     "untraded_pct": 100 * (1 - float(day["traded"].sum() / day["options"].sum())),
                     "missing_pct": 100 * float(missing.sum() / (series["days"].sum() + missing.sum()))})
    return pl.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name, table in (("data_cleaning", cleaning), ("data_descriptive", descriptive), ("data_liquidity", liquidity)):
        with pl.Config(tbl_cols=-1, tbl_width_chars=250, float_precision=2):
            print(write(table(args.data), args.output, name))


if __name__ == "__main__":
    main()
