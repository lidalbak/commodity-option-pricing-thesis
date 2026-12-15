"""Corrections of the daily futures settlement files before the matched datasets are built.

A futures file (futures_daily.parquet) has one row per contract and day with the LSEG fields
ric, date, SETTLE, TRDPRC_1, ACVOL_UNS, OPINT_1 and contract_id (see README, Data).

    python -m commodity_options.futures units configs/preprocessing/copper-futures-units.json \\
        data/futures/copper-native/futures_daily.parquet data/futures/copper/futures_daily.parquet
    python -m commodity_options.futures drop data/futures/crudeoil-v1/futures_daily.parquet \\
        data/futures/crudeoil/futures_daily.parquet --record "CLK5^1 2015-04-03" ...

`units` converts SETTLE to one quote unit by date regimes: LSEG quotes COMEX copper (HG) in
cents per pound until 27 May 2013 and in dollars per pound from 28 May 2013, so later
settlements are multiplied by 100. `drop` removes named records, here the stale crude oil
settlements dated Good Friday, 3 April 2015, when NYMEX was closed. The matched builder uses
the union of all futures dates as the session calendar, so such a record would otherwise
add a session that every other contract misses.
"""

import argparse
from datetime import date
import json
from pathlib import Path

import polars as pl


def convert_units(frame, regimes, price_unit):
    """Multiply SETTLE by each regime's multiplier; the regimes must cover every row once."""
    pieces = []
    for regime in regimes:
        start, end = date.fromisoformat(regime["start"]), date.fromisoformat(regime["end"])
        part = frame.filter(pl.col("ric").is_in(regime["rics"]) & pl.col("date").is_between(start, end))
        pieces.append(part.with_columns(pl.col("SETTLE").alias("SETTLE_NATIVE")).with_columns(
            (pl.col("SETTLE") * regime["multiplier"]).alias("SETTLE"),
            pl.lit(float(regime["multiplier"])).alias("unit_multiplier"),
            pl.lit(regime["id"]).alias("unit_regime_id"),
            pl.lit(regime["native_price_unit"]).alias("native_price_unit"),
            pl.lit(regime["evidence_status"]).alias("unit_evidence_status"),
            pl.lit(price_unit).alias("price_unit"),
        ))
    result = pl.concat(pieces).sort("contract_id", "date")
    if result.height != frame.height or result.select(pl.struct("contract_id", "date").n_unique()).item() != frame.height:
        raise ValueError("Unit regimes overlap or leave rows uncovered")
    return result


def drop_records(frame, records):
    """The futures rows without the named (ric, date) records."""
    drop = pl.lit(False)
    for ric, day in records:
        drop = drop | ((pl.col("ric") == ric) & (pl.col("date") == date.fromisoformat(day)))
    if frame.filter(drop).height != len(records):
        raise ValueError("Every named record must exist exactly once")
    return frame.filter(~drop)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    units = commands.add_parser("units", help="convert settlements to one quote unit")
    units.add_argument("config", type=Path)
    units.add_argument("source", type=Path)
    units.add_argument("output", type=Path)
    drop = commands.add_parser("drop", help="remove named records")
    drop.add_argument("source", type=Path)
    drop.add_argument("output", type=Path)
    drop.add_argument("--record", nargs="+", required=True, help='"RIC YYYY-MM-DD"')
    args = parser.parse_args()
    frame = pl.read_parquet(args.source)
    if args.command == "units":
        config = json.loads(args.config.read_text())
        result = convert_units(frame, config["regimes"], config["price_unit"])
    else:
        result = drop_records(frame, [item.split() for item in args.record])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.write_parquet(args.output, compression="zstd")
    print(f"{args.output}: {result.height} rows")


if __name__ == "__main__":
    main()
