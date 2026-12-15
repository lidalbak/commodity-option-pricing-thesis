"""The threshold trading strategy of Vinje et al. (2025) on settlement prices.

Each session, a model's price is compared with the option's settlement price (the mid).
If the model price is more than `mispricing_threshold` above the mid the strategy buys,
if it is that much below it sells; each new position costs `position_fraction` of the
cash. Positions are closed when the signal reverses, at the close date (the last session
at least seven days before expiry), on a short stop or at the end of the test period.
Trades pay an assumed proxy spread of `proxy_half_spread_bps` around the settlement and
a fee; cash earns the 1-month Treasury rate.

    python -m commodity_options.trading bundle --runs results/lstm-main --seed 17 \
        --commodity copper --market data/datasets/copper-matched --h15 data/h15.parquet \
        --raw data/raw/copper.csv --output econ/lstm-main/bundles/copper-17
    python -m commodity_options.trading evaluate econ/lstm-main/bundles/copper-17 \
        --output econ/lstm-main/trading/copper-17

With --naive, the naive reference is traded as a further model: its price of an option is the
option's settlement on the previous trading day (Appendix D).
"""

import argparse
from dataclasses import asdict, dataclass
from datetime import date, timedelta
import json
import math
from pathlib import Path

import numpy as np
import polars as pl

from .io import code_revision, file_hash, load_json, now, write_parquet

CONTRACTS = {
    "gold": ("USD/troy ounce", 100.0, "COMEX GC: 100 troy ounces, USD/oz"),
    "copper": ("cents/lb", 250.0, "COMEX HG: 25,000 lb, cents/lb / 100"),
    "corn": ("cents/bushel", 50.0, "CBOT ZC: 5,000 bushels, cents/bu / 100"),
    "wheat": ("cents/bushel", 50.0, "CBOT ZW: 5,000 bushels, cents/bu / 100"),
    "leanhogs": ("cents/lb", 400.0, "CME HE: 40,000 lb, cents/lb / 100"),
    "crudeoil": ("USD/barrel", 1000.0, "NYMEX CL: 1,000 barrels, USD/bbl"),
}
MIN_DAYS_TO_EXPIRY = 7
# Premium decoders of the study regimes (configs/products/*.json for 2011-01-01 to
# 2022-08-03; gold: premium_multiplier in configs/preprocessing/gold-matched.json).
# raw_marks() verifies them against every panel row before adding a valuation row.
PREMIUM_DECODERS = {
    "gold": ("linear", 1.0),
    "copper": ("linear", 100.0),
    "corn": ("packed_eighths", 1.0),
    "wheat": ("packed_eighths", 1.0),
    "leanhogs": ("linear", 1.0),
    "crudeoil": ("linear", 1.0),
}
# Vendor option identity, compared as the exact CSV strings.
RAW_KEY = [
    "Put.Call",
    "Strike.Price",
    "Contract.Year",
    "Contract.Month",
    "Contract.Day",
    "Last.Trade.Date",
]


@dataclass(frozen=True)
class TradingConfig:
    """Strategy settings; configs/trading.json holds the thesis values."""

    initial_cash: float = 1_000_000.0
    mispricing_threshold: float = 0.15
    position_fraction: float = 0.00005
    fee_rate: float = 0.005
    minimum_mid: float = 0.5
    short_stop_increase: float = 5.0
    imbalance_limit: float = 0.10
    fractional_contracts: bool = True
    annual_sessions: int = 252
    proxy_half_spread_bps: float = 50.0
    # "stale_close" exits a held option at its last settlement on the first session it is
    # missing from the data (and has no valuation-only mark).
    missing_quote_policy: str = "stale_close"


def prepare_observations(predictions, market, config):
    """One row per model, option and session, with proxy bid and ask around the settlement.

    Valuation-only rows (mark_only) carry settlements of held options on sessions they are
    missing from the model rows; they have no prediction, so they give no signal.
    """
    if (predictions["trained_through"] >= predictions["date"]).any():
        raise ValueError("A model was fitted or selected on data from its prediction date")
    if ((market["date"] > market["close_date"]) | (market["close_date"] >= market["expiry"])).any():
        raise ValueError("Require date <= close_date < expiry")
    spread = config.proxy_half_spread_bps / 10_000
    market = market.with_columns(
        (pl.col("settlement") * (1 - spread)).alias("bid"),
        (pl.col("settlement") * (1 + spread)).alias("ask"),
    )
    counts = predictions.group_by("row_id", "date").len()
    if (counts["len"] != predictions["model"].n_unique()).any():
        raise ValueError("Models must price exactly the same rows")
    marked = "mark_only" in market.columns
    quoted = market.filter(~pl.col("mark_only")) if marked else market
    keys = predictions.select("row_id", "date").unique()
    if keys.height != quoted.height or not keys.join(quoted, on=["row_id", "date"], how="anti").is_empty():
        raise ValueError("Predictions and market rows must match")
    predictions = predictions.select("date", "model", "prediction", "row_id", "trained_through")
    columns = ["ask", "bid", "close_date", "date", "expiry", "multiplier", "option_id", "rate", "row_id", "settlement"]
    observations = predictions.join(quoted.select(columns), on=["row_id", "date"], validate="m:1")
    if marked and market["mark_only"].any():
        marks = (
            predictions.select("model")
            .unique()
            .join(market.filter(pl.col("mark_only")).select(*columns, "mark_only"), how="cross")
            .with_columns(
                pl.lit(None, pl.Float64).alias("prediction"),
                pl.lit(None, pl.Date).alias("trained_through"),
            )
        )
        observations = pl.concat([observations, marks], how="diagonal_relaxed")
    return observations.sort("model", "date", "option_id")


TRADE_SCHEMA = {
    "model": pl.String,
    "date": pl.Date,
    "option_id": pl.String,
    "reason": pl.String,
    "quantity": pl.Float64,
    "price": pl.Float64,
    "multiplier": pl.Float64,
    "fee": pl.Float64,
    "cash_flow": pl.Float64,
    "cash_after": pl.Float64,
    "realized_pnl": pl.Float64,
}


def performance(daily, config):
    """Observed-session annualization; undefined risk ratios are null, never infinity."""
    records = []
    for (model,), rows in daily.partition_by("model", as_dict=True).items():
        returns = rows["return"].to_numpy()
        excess = returns - rows["risk_free_return"].to_numpy()
        volatility = np.std(excess, ddof=1) if len(excess) > 1 else 0.0
        downside = np.sqrt(np.mean(np.minimum(excess, 0) ** 2))
        values = np.r_[config.initial_cash, rows["equity"].to_numpy()]
        records.append(
            {
                "model": model,
                "sessions": len(returns),
                "total_return": values[-1] / config.initial_cash - 1,
                "sharpe": float(np.mean(excess) / volatility * math.sqrt(config.annual_sessions))
                if volatility > 1e-12
                else None,
                "sortino": float(np.mean(excess) / downside * math.sqrt(config.annual_sessions))
                if downside > 1e-12
                else None,
                "max_drawdown": float(np.max(1 - values / np.maximum.accumulate(values))),
                "fees": rows["fees"].sum(),
                "trades": rows["trades"].sum(),
                "signals": rows["signals"].sum(),
                "skipped_size": rows["skipped_size"].sum(),
                "skipped_balance": rows["skipped_balance"].sum(),
                "stale_closes": rows["stale_closes"].sum(),
            }
        )
    return pl.DataFrame(records, schema_overrides={"sharpe": pl.Float64, "sortino": pl.Float64})


def simulate(predictions, market, config=TradingConfig()):
    observations = prepare_observations(predictions, market, config)
    daily, trades = [], []
    for (model,), frame in observations.partition_by("model", as_dict=True).items():
        cash, prior_equity = config.initial_cash, config.initial_cash
        positions = {}
        previous_date, previous_rate = None, 0.0
        final_date = frame["date"].max()
        for (day,), quotes in frame.partition_by("date", as_dict=True).items():
            by_id = {row["option_id"]: row for row in quotes.iter_rows(named=True)}
            missing = sorted(set(positions) - by_id.keys())
            if missing and config.missing_quote_policy == "fail":
                raise ValueError(
                    "Missing quote for an open option; never forward-fill or silently drop"
                )
            rf = (
                math.expm1(previous_rate * (day - previous_date).days / 365)
                if previous_date
                else 0.0
            )
            cash_interest = cash * rf
            cash += cash_interest
            day_trades, day_fees, signals, skipped_size, skipped_balance = 0, 0.0, 0, 0, 0
            stale_closes = 0

            def transact(row, quantity, reason, entry=None):
                nonlocal cash, day_trades, day_fees
                price = row["ask"] if quantity > 0 else row["bid"]
                gross = quantity * price * row["multiplier"]
                fee = abs(gross) * config.fee_rate
                cash_flow = -gross - fee
                cash += cash_flow
                pnl = None if entry is None else entry["entry_flow"] + cash_flow
                trades.append(
                    {
                        "model": model,
                        "date": day,
                        "option_id": row["option_id"],
                        "reason": reason,
                        "quantity": quantity,
                        "price": price,
                        "multiplier": row["multiplier"],
                        "fee": fee,
                        "cash_flow": cash_flow,
                        "cash_after": cash,
                        "realized_pnl": pnl,
                    }
                )
                day_trades += 1
                day_fees += fee
                return price, cash_flow

            # Without a quote today, exit at the last observed bid/ask; the stale price is
            # reported per trade, never carried forward as a mark.
            for option_id in missing:
                entry = positions.pop(option_id)
                transact(entry["last"], -entry["quantity"], "stale_close", entry)
                stale_closes += 1
            # Risk exits precede entries. Closing trades bypass entry restrictions.
            closed = set()
            for option_id, entry in list(positions.items()):
                row = by_id[option_id]
                mid = (row["bid"] + row["ask"]) / 2
                signal = _signal(row["prediction"], mid, config)
                reason = None
                if day == row["close_date"] or day == final_date:
                    reason = "horizon_close"
                elif entry["quantity"] < 0 and row["bid"] > entry["price"] * (
                    1 + config.short_stop_increase
                ):
                    reason = "short_stop"
                elif signal * entry["quantity"] < 0:
                    reason = "opposite_signal"
                if reason:
                    transact(row, -entry["quantity"], reason, entry)
                    del positions[option_id]
                    closed.add(option_id)
            for option_id, row in by_id.items():
                if (
                    option_id in positions
                    or option_id in closed
                    or day in {row["close_date"], final_date}
                ):
                    continue
                mid = (row["bid"] + row["ask"]) / 2
                direction = _signal(row["prediction"], mid, config)
                if direction == 0:
                    continue
                signals += 1
                count = len(positions)
                net = sum(1 if p["quantity"] > 0 else -1 for p in positions.values())
                # Permit one seed position; while outside the band, only reduce imbalance.
                if (
                    count
                    and abs(net) / count > config.imbalance_limit
                    and abs(net + direction) / (count + 1) >= abs(net) / count
                ):
                    skipped_balance += 1
                    continue
                price = row["ask"] if direction > 0 else row["bid"]
                if price <= 0 or cash <= 0:
                    skipped_size += 1
                    continue
                size = (
                    cash
                    * config.position_fraction
                    / (price * row["multiplier"] * (1 + config.fee_rate))
                )
                size = size if config.fractional_contracts else math.floor(size)
                if size <= 0:
                    skipped_size += 1
                    continue
                quantity = direction * size
                entry_price, entry_flow = transact(row, quantity, "entry")
                positions[option_id] = {
                    "quantity": quantity,
                    "price": entry_price,
                    "entry_flow": entry_flow,
                }
            for option_id, entry in positions.items():
                entry["last"] = by_id[option_id]
            liquidation_value = sum(
                entry["quantity"]
                * by_id[key]["multiplier"]
                * (by_id[key]["bid"] if entry["quantity"] > 0 else by_id[key]["ask"])
                for key, entry in positions.items()
            )
            equity = cash + liquidation_value
            if not math.isfinite(equity) or equity <= 0:
                raise ValueError("Portfolio insolvent or nonfinite; simulation cannot continue")
            daily.append(
                {
                    "model": model,
                    "date": day,
                    "cash": cash,
                    "option_value": liquidation_value,
                    "equity": equity,
                    "return": equity / prior_equity - 1,
                    "risk_free_return": rf,
                    "cash_interest": cash_interest,
                    "open_positions": len(positions),
                    "trades": day_trades,
                    "fees": day_fees,
                    "signals": signals,
                    "skipped_size": skipped_size,
                    "skipped_balance": skipped_balance,
                    "stale_closes": stale_closes,
                }
            )
            prior_equity, previous_date, previous_rate = (
                equity,
                day,
                by_id[next(iter(by_id))]["rate"],
            )
    daily = pl.DataFrame(daily).sort("model", "date")
    ledger = pl.DataFrame(trades, schema=TRADE_SCHEMA)
    return {"daily": daily, "trades": ledger, "metrics": performance(daily, config)}


def _signal(prediction, mid, config):
    if prediction is None or mid <= 0 or mid < config.minimum_mid:
        return 0
    if prediction > mid * (1 + config.mispricing_threshold):
        return 1
    if prediction < mid * (1 - config.mispricing_threshold):
        return -1
    return 0


def cash_rates(h15, rate_dates):
    curve = pl.read_parquet(h15).select(
        pl.col("date").alias("rate_date"), (2 * (pl.col("dgs1mo") / 200).log1p()).alias("rate")
    )
    rates = rate_dates.join(curve, on="rate_date", how="left")
    if rates["rate"].null_count() or not rates["rate"].is_finite().all():
        raise ValueError("Missing 1-month Treasury quote for a dataset rate date")
    return rates


def build_market(reference, dataset, commodity, h15):
    """One panel row per prediction row, from the same matched source rows."""
    unit, multiplier, _ = CONTRACTS[commodity]
    scan = pl.scan_parquet(Path(dataset) / "samples/*.parquet")
    if "price_unit" in scan.collect_schema().names():
        units = scan.select("price_unit").unique().collect()["price_unit"].to_list()
        if units != [unit]:
            raise ValueError(f"Dataset quote unit {units} differs from {unit}")
    calendar = scan.select("date").unique().sort("date").collect()
    rows = (
        scan.select(
            "row_id",
            "date",
            "contract_id",
            "expiry",
            "strike",
            "is_call",
            "rate_date",
            "option_price",
        )
        .join(reference.lazy().select("row_id", "date"), on=["row_id", "date"], how="semi")
        .collect()
    )
    if rows.height != reference.height:
        raise ValueError("Dataset does not contain every prediction row")
    expiries = (
        rows.select("expiry")
        .unique()
        .with_columns((pl.col("expiry") - timedelta(days=MIN_DAYS_TO_EXPIRY)).alias("latest"))
        .sort("latest")
        .join_asof(
            calendar.rename({"date": "close_date"}),
            left_on="latest",
            right_on="close_date",
            strategy="backward",
        )
    )
    rates = cash_rates(h15, rows.select("rate_date").unique())
    return (
        rows.join(expiries.select("expiry", "close_date"), on="expiry")
        .join(rates, on="rate_date")
        .select(
            "row_id",
            "date",
            pl.format(
                "{}|{}|{}|{}",
                "contract_id",
                pl.col("expiry").cast(pl.String),
                pl.col("strike").cast(pl.String),
                pl.when("is_call").then(pl.lit("C")).otherwise(pl.lit("P")),
            ).alias("option_id"),
            "expiry",
            "close_date",
            pl.lit(multiplier).alias("multiplier"),
            "rate",
            pl.col("option_price").alias("settlement"),
        )
        .sort("date", "row_id")
    )


def decode_premium(raw, commodity):
    kind, multiplier = PREMIUM_DECODERS[commodity]
    if kind == "packed_eighths":
        valid = (raw >= 0) & (raw == raw.floor()) & (raw % 10 <= 7)
        raw = pl.when(valid).then((raw / 10).floor() + (raw % 10) / 8)
    return raw * multiplier


def raw_marks(market, dataset, raw_csv, commodity):
    """Valuation-only rows from the original vendor CSV for sessions a held series is absent.

    Every panel row resolves through its source record to one vendor identity, and
    the decoded raw settlement must equal the panel settlement on all of them.
    Marks are added only after a series' first panel session and up to its close
    date, on panel sessions; missing, negative or undecodable settlements are left
    out, so the simulator's missing-quote policy still applies there.
    """
    scan = pl.scan_parquet(Path(dataset) / "samples/*.parquet")
    names = scan.collect_schema().names()
    if "source_file_id" in names:
        sources = scan.select(pl.col("source_file_id").unique()).collect()["source_file_id"]
    else:  # Legacy gold: row_id is the source record; the CSV hash is in provenance.
        sources = pl.read_parquet(Path(dataset) / "provenance.parquet")["sha256"]
    if file_hash(raw_csv) not in sources.to_list():
        raise ValueError("Raw CSV is not this dataset's source file")
    record = "source_row_id" if "source_row_id" in names else "row_id"
    raw = (
        pl.scan_csv(raw_csv, null_values="NA", infer_schema=False)
        .with_row_index("record")
        .with_columns(pl.col("Trade.Date").str.to_date().alias("date"))
        .filter(pl.col("date").is_between(market["date"].min(), market["date"].max()))
        .select(
            pl.col("record").cast(pl.Int64),
            "date",
            pl.col("").cast(pl.Int64).alias("rowname"),
            *RAW_KEY,
            decode_premium(pl.col("Settlement").cast(pl.Float64), commodity).alias("settlement"),
        )
        .collect()
    )
    if (raw["rowname"] != raw["record"] + 1).any():
        raise ValueError("Raw record index disagrees with the CSV row names")
    present = (
        scan.select("row_id", "date", pl.col(record).cast(pl.Int64).alias("record"))
        .collect()
        .join(market.select("row_id", "date", "option_id", "settlement"), on=["row_id", "date"])
        .join(raw, on="record", how="left", suffix="_raw")
    )
    if present.height != market.height or (present["date"] != present["date_raw"]).any():
        raise ValueError("Panel rows do not resolve to raw records on the same date")
    gap = (present["settlement_raw"] - present["settlement"]).abs()
    if gap.null_count() or (gap > 1e-9 * (1 + present["settlement"].abs())).any():
        raise ValueError("Decoded raw settlements differ from panel settlements")
    identity = present.select("option_id", *RAW_KEY).unique()
    unique = identity.filter((pl.len().over("option_id") == 1) & (pl.len().over(RAW_KEY) == 1))
    spans = market.group_by("option_id").agg(
        pl.col("date").min().alias("first"),
        *(pl.col(key).first() for key in ("expiry", "close_date", "multiplier")),
    )
    candidates = (
        raw.join(unique, on=RAW_KEY)
        .join(spans, on="option_id")
        .filter((pl.col("date") > pl.col("first")) & (pl.col("date") <= pl.col("close_date")))
        .join(market.select("option_id", "date"), on=["option_id", "date"], how="anti")
        .join(market.select("date", "rate").unique(), on="date")
        .filter(pl.len().over("option_id", "date") == 1)
    )
    marks = candidates.filter(pl.col("settlement").is_finite() & (pl.col("settlement") >= 0))
    if not marks.join(market, left_on="record", right_on="row_id", how="semi").is_empty():
        raise ValueError("Raw record IDs collide with panel row IDs")
    stats = {
        "raw_sha256": file_hash(raw_csv),
        "panel_rows_verified": present.height,
        "series": spans.height,
        "series_with_unique_raw_identity": unique.height,
        "valuation_rows": marks.height,
        "unusable_raw_settlements": candidates.height - marks.height,
    }
    return (
        marks.select(
            pl.col("record").cast(market.schema["row_id"]).alias("row_id"),
            "date",
            "option_id",
            "expiry",
            "close_date",
            "multiplier",
            "rate",
            "settlement",
            pl.lit(True).alias("mark_only"),
        ).sort("date", "row_id"),
        stats,
    )


KEY = ["date", "contract_id", "is_call", "strike", "tau"]


def run_config(run):
    """Configuration of a training run (run.json, or run_manifest.json of the thesis runs)."""
    run = Path(run)
    receipt = run / "run.json" if (run / "run.json").exists() else run / "run_manifest.json"
    return load_json(receipt)["config"]


def window_predictions(runs, commodity, seed):
    """Test predictions of every network in `runs` and of the RV tree, one frame per model.

    `runs` are result folders (see `plans merge`) with trials/<commodity>/<month>/<name>-s<seed>.
    The tree is taken from the first folder; trained_through is the window's validation end.
    """
    frames = {}
    for index, root in enumerate(runs):
        for run in sorted(Path(root).glob(f"trials/{commodity}/*/*-s{seed}")):
            config = run_config(run)
            through = date.fromisoformat(config["validation_end"])
            models = [*config["models"], *(["american_tree_rv"] if index == 0 else [])]
            for model in models:
                frame = pl.read_parquet(run / f"{model}.predictions.parquet").with_columns(
                    pl.lit(model).alias("model"), pl.lit(through).alias("trained_through")
                )
                frames.setdefault(model, []).append(frame)
    return {model: pl.concat(parts) for model, parts in frames.items()}


def bundle(runs, seed, commodity, dataset, h15, raw=None):
    """Predictions and market rows of one market and seed.

    Every model is restricted to the rows all models priced that are also rows of the
    market dataset (matched by date, contract, call flag, strike and time to expiry), and
    takes the market dataset's row_id. For crude oil the market dataset of the thesis lacks
    58,848 option-days in April and May 2015 (see README), which are therefore not traded.
    """
    frames = window_predictions(runs, commodity, seed)
    rows = pl.scan_parquet(Path(dataset) / "samples/*.parquet").select(*KEY, "row_id", "option_price")
    rows = rows.filter(pl.col("date") >= min(f["date"].min() for f in frames.values())).collect()
    for frame in frames.values():
        rows = rows.join(frame.select(KEY), on=KEY, how="semi")
    predictions = []
    for model, frame in frames.items():
        joined = rows.join(frame.select(*KEY, "target", "prediction", "trained_through"), on=KEY)
        if joined.height != rows.height or (joined["target"] != joined["option_price"]).any():
            raise ValueError(f"{commodity}: {model} prices differ from the market dataset")
        predictions.append(
            joined.select(
                pl.lit(model).alias("model"),
                "row_id",
                "date",
                pl.col("prediction").cast(pl.Float64),
                "trained_through",
            )
        )
    predictions = pl.concat(predictions).sort("model", "date", "row_id")
    reference = predictions.filter(pl.col("model") == "american_tree_rv")
    market = build_market(reference, dataset, commodity, h15)
    marks = None
    if raw is not None:
        marks, _ = raw_marks(market, dataset, raw, commodity)
        market = pl.concat([market.with_columns(pl.lit(False).alias("mark_only")), marks])
    return predictions, market


_positive = (pl.col("futures_price") > 0) & (pl.col("strike") > 0)
_log_ratio = (pl.col("futures_price") / pl.col("strike")).log()
_moneyness = pl.when(pl.col("is_call")).then(_log_ratio).otherwise(-_log_ratio)
# Sets of options in which the strategy may open positions (Appendix: restricted trading sets).
UNIVERSES = {
    "traded": pl.col("volume") > 0,
    "no_deep_otm": _positive & (_moneyness >= -0.10),
    "calls_moneyness_80": _positive & pl.col("is_call") & (pl.col("futures_price") / pl.col("strike") >= 0.8),
    # The filter of Vinje et al. (2025) from the holder's side: moneyness 0.8 to 2.0, at most two years.
    "vinje_band": _positive & (_moneyness >= math.log(0.8)) & (_moneyness <= math.log(2.0)) & (pl.col("tau") * 365 <= 730),
}


def restrict(predictions, market, dataset, universe):
    """Keep entries to the options in `universe`: other rows lose their predictions and become
    valuation-only rows, so a position that leaves the set is still valued and closed by the rules."""
    if "mark_only" not in market.columns:
        market = market.with_columns(pl.lit(False).alias("mark_only"))
    quoted = market.filter(~pl.col("mark_only")).select("row_id", "date")
    inputs = (
        pl.scan_parquet(Path(dataset) / "samples/*.parquet")
        .select("row_id", "date", "futures_price", "strike", "is_call", "volume", "tau")
        .join(quoted.lazy(), on=["row_id", "date"], how="inner")
        .collect()
    )
    excluded = inputs.filter(~UNIVERSES[universe].fill_null(False)).select("row_id", "date")
    market = market.join(excluded.with_columns(pl.lit(True).alias("outside")), on=["row_id", "date"],
                         how="left", maintain_order="left").select(
        pl.exclude("mark_only", "outside"), (pl.col("mark_only") | pl.col("outside").fill_null(False)).alias("mark_only"))
    predictions = predictions.join(excluded, on=["row_id", "date"], how="anti", maintain_order="left")
    return predictions, market


def add_naive(predictions, market):
    """Add the naive reference as the model "naive": each option's settlement on the previous
    trading day, or today's settlement (so no signal) when it has none that day."""
    calendar = market.select("date").unique().sort("date").with_columns(pl.col("date").shift(1).alias("previous_day"))
    lagged = (
        market.sort("option_id", "date")
        .with_columns(
            pl.col("settlement").shift(1).over("option_id").alias("previous_settlement"),
            pl.col("date").shift(1).over("option_id").alias("previous_date"),
        )
        .join(calendar, on="date")
        .with_columns(
            pl.when(pl.col("previous_date") == pl.col("previous_day"))
            .then(pl.col("previous_settlement"))
            .otherwise(pl.col("settlement"))
            .alias("naive")
        )
    )
    reference = predictions.filter(pl.col("model") == "american_tree_rv")
    naive = reference.join(lagged.select("row_id", "date", "naive"), on=["row_id", "date"], how="left").with_columns(
        pl.col("naive").cast(pl.Float64).alias("prediction"), pl.lit("naive").alias("model")
    ).select(reference.columns)
    return pl.concat([predictions.filter(pl.col("model") != "naive"), naive]).sort("model", "date", "row_id")


def evaluate(predictions, market, config, output):
    """Simulate the strategy for every model and write daily.parquet, trades.parquet and metrics."""
    result = simulate(predictions, market, config)
    output = Path(output)
    for name, frame in result.items():
        write_parquet(output / f"{name}.parquet", frame)
    result["metrics"].write_csv(output / "metrics.csv")
    (output / "run.json").write_text(
        json.dumps({"created_at": now(), "config": asdict(config), **code_revision()}, indent=2) + "\n"
    )
    return result["metrics"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("bundle", help="join predictions and market data of one market")
    make.add_argument("--runs", type=Path, nargs="+", required=True, help="merged result folders")
    make.add_argument("--seed", type=int, required=True)
    make.add_argument("--commodity", choices=sorted(CONTRACTS), required=True)
    make.add_argument("--market", type=Path, required=True, help="matched (30-return) dataset")
    make.add_argument("--h15", type=Path, required=True, help="FRB H.15 table")
    make.add_argument("--raw", type=Path, help="supplier CSV, for settlements of held options")
    make.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("evaluate", help="run the strategy on a bundle")
    run.add_argument("bundle", type=Path)
    run.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[2] / "configs/trading.json")
    run.add_argument("--universe", choices=sorted(UNIVERSES), help="restrict entries to a set of options")
    run.add_argument("--market", type=Path, help="matched dataset (needed with --universe)")
    run.add_argument("--naive", action="store_true", help="also trade the naive reference")
    run.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "bundle":
        predictions, market = bundle(args.runs, args.seed, args.commodity, args.market, args.h15, args.raw)
        write_parquet(args.output / "predictions.parquet", predictions)
        write_parquet(args.output / "market.parquet", market)
        print(f"{args.commodity}: {predictions.height} predictions, {market.height} market rows")
    else:
        config = TradingConfig(**load_json(args.config))
        predictions = pl.read_parquet(args.bundle / "predictions.parquet")
        market = pl.read_parquet(args.bundle / "market.parquet")
        if args.naive:
            predictions = add_naive(predictions, market)
        if args.universe:
            predictions, market = restrict(predictions, market, args.market, args.universe)
        print(evaluate(predictions, market, config, args.output))


if __name__ == "__main__":
    main()
