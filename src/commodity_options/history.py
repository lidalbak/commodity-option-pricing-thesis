"""Longer and shorter return histories for a matched dataset (preprocess/ builds those).

    python -m commodity_options.history extend data/datasets/copper-matched \\
        data/futures/copper/futures_daily.parquet data/datasets/copper-140
    python -m commodity_options.history shorten data/datasets/copper-140 60 data/datasets/copper-60

`extend` rebuilds each row's window of 140 strictly earlier futures returns from the futures
file the matched dataset was built from, on the same session calendar as the Rust builder
(the union of all futures dates; a window with a missing session is rejected), and keeps
the rows that have one. `shorten` keeps the last N returns of every window. Both recompute
the stored realized volatility from the kept returns; option rows and row_ids are unchanged.
"""

import argparse
from bisect import bisect_left
import json
from pathlib import Path
import shutil

import numpy as np
import polars as pl

from .data import read_sequences
from .io import canonical_sha256, file_hash, now


def contract_histories(futures):
    """Session calendar (all futures dates) and the settlement prices of every contract."""
    selected = futures.select("date", "contract_id", "SETTLE")
    if selected.select("date", "contract_id").is_duplicated().any():
        raise ValueError("Duplicate futures record")
    calendar = sorted(selected["date"].unique().to_list())
    contracts = {}
    for day, contract, price in selected.iter_rows():
        contracts.setdefault(contract, {})[day] = price
    return calendar, contracts


def window(history, calendar, valuation, length, representation, scale):
    """The `length` returns of the sessions strictly before the valuation date, or None."""
    end = bisect_left(calendar, valuation)
    if end < length + 1:
        return None
    dates = calendar[end - length - 1 : end]
    levels = np.array([history.get(d, np.nan) for d in dates], dtype=float)
    if not np.isfinite(levels).all() or (representation == "lognormal" and (levels <= 0).any()):
        return None
    values = np.diff(np.log(levels)) if representation == "lognormal" else np.diff(levels) / scale
    return values, dates[0], dates[-1]


def extend(parent, futures, output, length=140):
    parent, futures, output = Path(parent), Path(futures), Path(output)
    if output.exists():
        raise FileExistsError(output)
    record = pl.read_parquet(parent / "run.parquet").row(0, named=True)
    config = json.loads(record["config_json"])
    representation = record.get("representation") or "lognormal"
    scale = record.get("normalization_scale")
    if file_hash(futures) != record["futures_sha256"]:
        raise ValueError("The futures file differs from the one the matched dataset was built from")
    old, _ = read_sequences(parent)
    calendar, contracts = contract_histories(pl.read_parquet(futures))
    rows, links = [], []
    for row in old.iter_rows(named=True):
        history = contracts.get(row["contract_id"], {})
        short = window(history, calendar, row["date"], config["lookback"], representation, scale)
        if short is None or not np.allclose(short[0], row["returns"], rtol=1e-9, atol=1e-12):
            raise ValueError("The futures file does not reproduce the matched return windows")
        longer = window(history, calendar, row["date"], length, representation, scale)
        if longer is None:
            continue
        returns, first, last = longer
        links.append((row["sequence_id"], len(rows),
                      float(returns.std(ddof=1) * np.sqrt(config["annual_sessions"]))))
        rows.append({**row, "sequence_id": len(rows), "returns": returns.tolist(),
                     "first_price_date": first, "last_price_date": last})
    sequences = pl.DataFrame(rows, schema=old.schema)
    links = pl.DataFrame(links, schema={"old_id": pl.UInt32, "sequence_id": pl.UInt32,
                                        "realized_volatility": pl.Float64}, orient="row")
    (output / "samples").mkdir(parents=True)
    sequences.write_parquet(output / "sequences.parquet")
    total = kept = 0
    for source in sorted((parent / "samples").glob("*.parquet")):
        frame = pl.read_parquet(source)
        total += frame.height
        frame = (
            frame.drop("realized_volatility")
            .rename({"sequence_id": "old_id"})
            .join(links, on="old_id", how="inner", validate="m:1")
            .drop("old_id")
            .sort("date", "row_id")
        )
        if frame.height:
            kept += frame.height
            frame.write_parquet(output / "samples" / source.name)
    config.update(lookback=length, derived_from=str(parent))
    record.update(config_json=json.dumps(config, sort_keys=True), config_sha256=canonical_sha256(config),
                  eligible_rows=kept, created_at_utc=now(), preprocessor_version="history-extension")
    pl.DataFrame([record]).write_parquet(output / "run.parquet")
    print(f"{output.name}: {kept} of {total} rows have {length} prior returns")


def shorten(parent, lookback, output):
    parent, output = Path(parent), Path(output)
    if output.exists():
        raise FileExistsError(output)
    run = pl.read_parquet(parent / "run.parquet")
    config = json.loads(run["config_json"][0])
    if not 2 <= lookback < config["lookback"]:
        raise ValueError("The lookback must be shorter than the parent's")
    kept = pl.read_parquet(parent / "sequences.parquet").with_columns(pl.col("returns").list.tail(lookback))
    ordered = kept.sort("sequence_id")
    returns = np.asarray(ordered["returns"].to_list(), dtype=np.float64)
    volatility = pl.DataFrame({
        "sequence_id": ordered["sequence_id"],
        "volatility": returns.std(axis=1, ddof=1) * np.sqrt(config["annual_sessions"]),
    })
    (output / "samples").mkdir(parents=True)
    for part in sorted((parent / "samples").glob("*.parquet")):
        frame = pl.read_parquet(part)
        frame = (
            frame.join(volatility, on="sequence_id", how="left", validate="m:1")
            .with_columns(pl.col("volatility").cast(frame.schema["realized_volatility"]).alias("realized_volatility"))
            .select(frame.columns)
        )
        frame.write_parquet(output / "samples" / part.name)
    kept.write_parquet(output / "sequences.parquet")
    for path in parent.iterdir():
        if path.name not in {"samples", "sequences.parquet", "run.parquet", "derivation.json"}:
            (shutil.copytree if path.is_dir() else shutil.copy2)(path, output / path.name)
    config["lookback"] = lookback
    run.with_columns(
        pl.lit(json.dumps(config, indent=2, sort_keys=True)).alias("config_json"),
        pl.lit(now()).alias("created_at_utc"),
        pl.lit(f"lookback-suffix-{lookback}").alias("preprocessor_version"),
    ).write_parquet(output / "run.parquet")
    print(f"{output.name}: {kept.height} windows of {lookback} returns")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    longer = commands.add_parser("extend")
    longer.add_argument("parent", type=Path)
    longer.add_argument("futures", type=Path)
    longer.add_argument("output", type=Path)
    longer.add_argument("--lookback", type=int, default=140)
    shorter = commands.add_parser("shorten")
    shorter.add_argument("parent", type=Path)
    shorter.add_argument("lookback", type=int)
    shorter.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "extend":
        extend(args.parent, args.futures, args.output, args.lookback)
    else:
        shorten(args.parent, args.lookback, args.output)


if __name__ == "__main__":
    main()
