"""Read a supplier option file (CSV) into a typed table, without dropping or rescaling rows.

    python -m commodity_options.intake data/raw/copper.csv data/options/copper/normalized.parquet

Every CSV cell is parsed as text and typed column by column; "NA" and empty cells become
null. Rows are kept in source order with source_file_id (the SHA-256 of the CSV) and
source_row_id (the zero-based data-row index). Problems are listed in quality_flags; the
matched-dataset builder (preprocess/) decides which rows it can use.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .io import file_hash

COLUMNS = [
    "",
    "Trade.Date",
    "Put.Call",
    "Strike.Price",
    "Contract.Year",
    "Contract.Month",
    "Contract.Day",
    "Settlement",
    "Open.Interest",
    "Total.Volume",
    "Delta",
    "Implied.Volatility",
    "Last.Trade.Date",
    "ttm",
]
NUMBERS = {
    "Strike.Price": ("source_strike", pl.Float64),
    "Contract.Year": ("option_year", pl.Int32),
    "Contract.Month": ("option_month", pl.Int16),
    "Contract.Day": ("contract_day", pl.Int16),
    "Settlement": ("source_settlement", pl.Float64),
    "Open.Interest": ("source_open_interest", pl.Float64),
    "Total.Volume": ("source_volume", pl.Float64),
    "Delta": ("source_delta", pl.Float64),
    "Implied.Volatility": ("source_iv", pl.Float64),
    "ttm": ("source_ttm", pl.Float64),
}


def token(name):
    return pl.col(name).replace(["NA", ""], None)


def raw_frame(table):
    # Polars assigns column_0 to Arrow's empty header; restore the source name.
    frame = pl.from_arrow(table)
    if table.column_names[0] == "" and frame.columns[0] == "column_0":
        frame = frame.rename({"column_0": ""})
    return frame


def normalize_batch(raw):
    """Typed columns and quality flags; no rescaling, dropping or expiry inference."""
    result = raw.select(
        "source_file_id",
        "source_row_id",
        pl.col("").alias("source_export_index"),
        token("Trade.Date").str.to_date("%Y-%m-%d", strict=False).alias("date"),
        pl.col("Put.Call").alias("side"),
        *[
            token(name).cast(dtype, strict=False).alias(target)
            for name, (target, dtype) in NUMBERS.items()
        ],
        token("Last.Trade.Date")
        .str.to_date("%Y%m%d", strict=False)
        .fill_null(token("Last.Trade.Date").str.to_date("%Y-%m-%d", strict=False))
        .alias("supplied_expiry"),
    ).with_columns(
        (pl.col("supplied_expiry") - pl.col("date"))
        .dt.total_days()
        .alias("supplied_days_to_expiry")
    )
    invalid_numbers = raw.select(
        pl.concat_list(
            [
                pl.when(token(name).is_not_null() & token(name).cast(dtype, strict=False).is_null())
                .then(pl.lit(name))
                .otherwise(pl.lit(None, dtype=pl.String))
                for name, (_, dtype) in NUMBERS.items()
            ]
        )
        .list.drop_nulls()
        .alias("invalid_numeric_fields")
    )["invalid_numeric_fields"]
    result = result.with_columns(invalid_numbers)
    flags = {
        "missing_or_invalid_date": pl.col("date").is_null(),
        "invalid_side": ~pl.col("side").is_in(["C", "P"]),
        "invalid_option_year": ~pl.col("option_year").is_between(1900, 2200).fill_null(False),
        "invalid_option_month": ~pl.col("option_month").is_between(1, 12).fill_null(False),
        "non_monthly_or_missing_contract_day": (pl.col("contract_day") != 0).fill_null(True),
        "missing_or_invalid_expiry": pl.col("supplied_expiry").is_null(),
        "after_supplied_expiry": pl.col("supplied_days_to_expiry") < 0,
        "missing_strike": pl.col("source_strike").is_null(),
        "nonpositive_strike": pl.col("source_strike") <= 0,
        "missing_settlement": pl.col("source_settlement").is_null(),
        "zero_settlement": pl.col("source_settlement") == 0,
        "negative_settlement": pl.col("source_settlement") < 0,
        "negative_open_interest": pl.col("source_open_interest") < 0,
        "negative_volume": pl.col("source_volume") < 0,
        "nonfinite_numeric": pl.any_horizontal(
            [
                pl.col(target).is_not_null() & ~pl.col(target).is_finite()
                for target, dtype in NUMBERS.values()
                if dtype == pl.Float64
            ]
        ),
        "invalid_numeric_token": pl.col("invalid_numeric_fields").list.len() > 0,
    }
    return result.with_columns(
        pl.concat_list(
            [
                pl.when(condition.fill_null(False))
                .then(pl.lit(name))
                .otherwise(pl.lit(None, dtype=pl.String))
                for name, condition in flags.items()
            ]
        )
        .list.drop_nulls()
        .alias("quality_flags")
    )


def raw_frame(table):
    # Polars names Arrow's empty header "column_0"; restore the source name.
    frame = pl.from_arrow(table)
    if table.column_names[0] == "" and frame.columns[0] == "column_0":
        frame = frame.rename({"column_0": ""})
    return frame


def normalize(source, output, block_size=8 * 1024 * 1024):
    """Write the typed rows of a supplier CSV to `output` (a Parquet file)."""
    source, output = Path(source), Path(output)
    with source.open("r", encoding="utf-8", newline="") as stream:
        if next(csv.reader(stream, strict=True)) != COLUMNS:
            raise ValueError("Unexpected CSV columns")
    source_id = file_hash(source)
    reader = pacsv.open_csv(
        source,
        read_options=pacsv.ReadOptions(block_size=block_size, use_threads=False),
        parse_options=pacsv.ParseOptions(newlines_in_values=True),
        convert_options=pacsv.ConvertOptions(
            column_types={name: pa.string() for name in COLUMNS},
            strings_can_be_null=False,
            null_values=[],
        ),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    writer, rows = None, 0
    for batch in reader:
        table = pa.Table.from_batches([batch])
        table = table.append_column("source_file_id", pa.array([source_id] * batch.num_rows))
        table = table.append_column(
            "source_row_id", pa.array(np.arange(rows, rows + batch.num_rows, dtype=np.uint64))
        )
        typed = normalize_batch(raw_frame(table)).to_arrow()
        if writer is None:
            writer = pq.ParquetWriter(output, typed.schema, compression="zstd")
        writer.write_table(typed)
        rows += batch.num_rows
    writer.close()
    print(f"{source.name}: {rows} rows -> {output}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="supplier CSV")
    parser.add_argument("output", type=Path, help="normalized.parquet")
    args = parser.parse_args()
    normalize(args.source, args.output)


if __name__ == "__main__":
    main()
