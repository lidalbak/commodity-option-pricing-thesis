"""Pricing tables of the thesis (Results: pricing accuracy and robustness).

    python -m commodity_options.thesis.pricing --results results --data data/datasets --output tables

Step 1 (`errors.parquet`) prices nothing: it reads the test predictions of every study and
of the RV tree (from the lstm-main runs) and sums absolute and squared errors per market,
test month, model, seed and option group. Step 2 writes one CSV per table:

  overall            Table results-overall: MAE and RMSE of the tree, MLP-RV and LSTM-MLP, and the
                     number of test observations
  yearly             MAE of the tree and the LSTM-MLP over each calendar year (Results 5.2)
  tests              Table results-tests: Newey-West t (3 lags) of monthly MAE differences
  wins               Table results-wins: months in which one model has the lower MAE
  naive              Table results-naive: the previous day's settlement as the price
  monthly            Figure results-monthly: monthly MAE
  groups             Figure results-groups: MAE by days to expiry, moneyness and option type
  traded             Table results-traded: traded and untraded options
  seeds              per-seed MAE against the tree and the MLP-RV, nine seeds (Table app-seeds)
  per_commodity      Table results-percom: per-market configurations against the common one
  transformer        Table results-tft and the pricing panel of Figure results-tft-groups
  liquidity_pricing  Panel A of Table results-liquidity
  sensitivity        Table app-sens: one change at a time around the chosen configuration
  baw                Table app-baw: the Barone-Adesi-Whaley approximation against the RV tree
  relative_errors    median signed relative error by moneyness group (Appendix D, far out of the money)
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing
from pathlib import Path

import numpy as np
import polars as pl

from .common import (COMMODITIES, EXTRA_SEEDS, MAIN_SEEDS, STUDY_MODELS, moneyness_group, runs,
                     seeds_of, signed_moneyness, t_stat, write)

GROUPS = ["mny", "maturity", "side", "group", "days", "traded", "previous"]


def option_groups(frame):
    """Moneyness by F/K (ATM within 3 percent), days to expiry, option type, the moneyness groups
    of Table results-where, the day bands of the transformer figure and traded (volume > 0)."""
    ratio = pl.col("futures_price") / pl.col("strike")
    positive = (pl.col("futures_price") > 0) & (pl.col("strike") > 0)
    days = (pl.col("tau") * 365).round(0)
    return frame.with_columns(
        pl.when(~positive).then(pl.lit("undefined"))
        .when((ratio >= 0.97) & (ratio <= 1.03)).then(pl.lit("ATM"))
        .when(pl.col("is_call") & (ratio > 1.03)).then(pl.lit("ITM"))
        .when(~pl.col("is_call") & (ratio < 0.97)).then(pl.lit("ITM"))
        .otherwise(pl.lit("OTM")).alias("mny"),
        pl.when(days <= 30).then(pl.lit("0-30")).when(days <= 90).then(pl.lit("31-90"))
        .when(days <= 300).then(pl.lit("91-300")).otherwise(pl.lit("301-730")).alias("maturity"),
        pl.when(pl.col("is_call")).then(pl.lit("call")).otherwise(pl.lit("put")).alias("side"),
        moneyness_group(signed_moneyness()).alias("group"),
        pl.when(days <= 30).then(pl.lit("<=30")).when(days <= 90).then(pl.lit("31-90"))
        .when(days <= 180).then(pl.lit("91-180")).otherwise(pl.lit(">180")).alias("days"),
        (pl.col("volume").cast(pl.Float64).fill_null(0.0).fill_nan(0.0) > 0).alias("traded"),
    )


def previous_settlement(dataset):
    """Each option's settlement on the market's previous trading day, null if it had none."""
    rows = pl.scan_parquet(str(Path(dataset) / "samples/*.parquet")).select(
        "row_id", "date", "contract_id", "expiry", "is_call", "strike", "option_price", "volume").collect()
    calendar = rows.select("date").unique().sort("date").with_columns(pl.col("date").shift(1).alias("previous_day"))
    key = ["contract_id", "expiry", "is_call", "strike"]
    rows = rows.sort(*key, "date").with_columns(
        pl.col("option_price").shift(1).over(key).alias("previous_price"),
        pl.col("date").shift(1).over(key).alias("previous_date"),
    ).join(calendar, on="date")
    return rows.select("row_id", "volume", pl.when(pl.col("previous_date") == pl.col("previous_day"))
                       .then(pl.col("previous_price")).alias("naive"))


def market_errors(arguments):
    commodity, results, data = arguments
    results = Path(results)
    extra = previous_settlement(Path(data) / f"{commodity}-140")
    sources = {}
    for study in STUDY_MODELS:
        if (results / study).is_dir():
            for seed in seeds_of(results / study):
                sources[(study, seed)] = runs(results / study, commodity, seed)
    reference = sources[("lstm-main", 17)]
    columns = ["row_id", "date", "is_call", "tau", "strike", "futures_price", "target", "prediction"]
    parts = []
    for month, run in reference.items():
        base = pl.read_parquet(run / "american_tree_rv.predictions.parquet", columns=columns)
        base = option_groups(base.join(extra, on="row_id", how="left")).with_columns(
            pl.col("naive").is_not_null().alias("previous"))
        values = {("tree", 0): base["prediction"].cast(pl.Float64)}
        naive = base.filter(pl.col("previous"))
        for (study, seed), months in sources.items():
            if month not in months:
                continue
            model = STUDY_MODELS[study]
            frame = pl.read_parquet(months[month] / f"{model}.predictions.parquet", columns=["row_id", "prediction"])
            joined = base.select("row_id").join(frame, on="row_id", how="left")
            if joined["prediction"].null_count() or frame.height != base.height:
                raise ValueError(f"{commodity} {month} {study} s{seed}: rows differ from the tree's")
            values[(study, seed)] = joined["prediction"].cast(pl.Float64)
        frames = [base.select(*GROUPS, "target", (value - base["target"]).alias("error"))
                  .with_columns(pl.lit(source).alias("source"), pl.lit(seed).alias("seed"))
                  for (source, seed), value in values.items()]
        frames.append(naive.select(*GROUPS, "target", (pl.col("naive") - pl.col("target")).alias("error"))
                      .with_columns(pl.lit("naive").alias("source"), pl.lit(0).alias("seed")))
        # buy and sell: rows where the threshold strategy would see a signal (price 15 percent
        # above or below the settlement)
        parts.append(pl.concat(frames).group_by("source", "seed", *GROUPS).agg(
            pl.len().alias("n"), pl.col("error").abs().sum().alias("abs"), pl.col("error").pow(2).sum().alias("sq"),
            (pl.col("error") > 0.15 * pl.col("target")).sum().alias("buy"),
            (pl.col("error") < -0.15 * pl.col("target")).sum().alias("sell"),
        ).with_columns(pl.lit(commodity).alias("commodity"), pl.lit(month).alias("month")))
    return pl.concat(parts)


def collect(results, data, output):
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(6, mp_context=context) as pool:
        errors = pl.concat(pool.map(market_errors, [(c, results, data) for c in COMMODITIES]))
    errors.write_parquet(Path(output) / "errors.parquet")
    return errors


# ---------------------------------------------------------------- tables


def monthly(errors, source, seeds, where=None):
    """Monthly MAE per market (mean over the seeds of each seed's monthly MAE)."""
    frame = errors.filter((pl.col("source") == source) & pl.col("seed").is_in(list(seeds)))
    if where is not None:
        frame = frame.filter(where)
    return (frame.group_by("commodity", "month", "seed").agg((pl.col("abs").sum() / pl.col("n").sum()).alias("mae"))
            .group_by("commodity", "month").agg(pl.col("mae").mean()).sort("commodity", "month"))


def pooled(errors, source, seeds, where=None, by=("commodity",)):
    """MAE and RMSE over all test rows per seed, then the mean over the seeds."""
    frame = errors.filter((pl.col("source") == source) & pl.col("seed").is_in(list(seeds)))
    if where is not None:
        frame = frame.filter(where)
    return (frame.group_by(*by, "seed").agg(pl.col("n").sum(), (pl.col("abs").sum() / pl.col("n").sum()).alias("mae"),
                                            (pl.col("sq").sum() / pl.col("n").sum()).sqrt().alias("rmse"))
            .group_by(*by).agg(pl.col("n").first(), pl.col("mae").mean(), pl.col("rmse").mean()).sort(*by))


def difference_t(errors, first, second, lags=3, where=None):
    """Newey-West t of the monthly MAE difference first - second, per market."""
    a = monthly(errors, *first, where=where).rename({"mae": "a"})
    b = monthly(errors, *second, where=where).rename({"mae": "b"})
    joined = a.join(b, on=["commodity", "month"]).sort("commodity", "month")
    return {c: t_stat((g["a"] - g["b"]).to_numpy(), lags) for (c,), g in joined.group_by("commodity")}


TREE, LSTM, MLP = ("tree", [0]), ("lstm-main", MAIN_SEEDS), ("mlp-rv", MAIN_SEEDS)


def overall(errors):
    rows = []
    for name, source in (("tree", TREE), ("mlp_rv", MLP), ("lstm_mlp", LSTM)):
        rows.append(pooled(errors, *source).with_columns(pl.lit(name).alias("model")))
    table = pl.concat(rows).pivot(on="model", index="commodity", values=["mae", "rmse"])
    return table.with_columns(
        (100 * (pl.col("mae_lstm_mlp") / pl.col("mae_tree") - 1)).alias("lstm_vs_tree_pct"),
        (100 * (pl.col("mae_lstm_mlp") / pl.col("mae_mlp_rv") - 1)).alias("lstm_vs_mlp_rv_pct"),
        (100 * (pl.col("mae_mlp_rv") / pl.col("mae_tree") - 1)).alias("mlp_rv_vs_tree_pct"),
    ).join(pooled(errors, *TREE).select("commodity", pl.col("n").alias("observations")), on="commodity")


def yearly(errors):
    """MAE of the tree and the LSTM-MLP over each calendar year."""
    frame = errors.with_columns(pl.col("month").str.slice(0, 4).alias("year"))
    tree = pooled(frame, *TREE, by=("commodity", "year")).select("commodity", "year", pl.col("mae").alias("tree"))
    lstm = pooled(frame, *LSTM, by=("commodity", "year")).select("commodity", "year", pl.col("mae").alias("lstm_mlp"))
    return tree.join(lstm, on=["commodity", "year"]).with_columns(
        (100 * (pl.col("lstm_mlp") / pl.col("tree") - 1)).alias("lstm_vs_tree_pct")).sort("commodity", "year")


def tests(errors):
    rows = []
    for c in COMMODITIES:
        row = {"commodity": c}
        for seed in MAIN_SEEDS:
            row[f"lstm_tree_s{seed}"] = difference_t(errors, ("lstm-main", [seed]), TREE)[c]
            row[f"lstm_mlp_rv_s{seed}"] = difference_t(errors, ("lstm-main", [seed]), ("mlp-rv", [seed]))[c]
        row["lstm_tree_mean"] = difference_t(errors, LSTM, TREE)[c]
        row["lstm_mlp_rv_mean"] = difference_t(errors, LSTM, MLP)[c]
        row["mlp_rv_tree_mean"] = difference_t(errors, MLP, TREE)[c]
        rows.append(row)
    return pl.DataFrame(rows)


def wins(errors):
    tree = monthly(errors, *TREE).rename({"mae": "tree"})
    joined = tree.join(monthly(errors, *LSTM).rename({"mae": "lstm"}), on=["commodity", "month"]).join(
        monthly(errors, *MLP).rename({"mae": "mlp"}), on=["commodity", "month"])
    return joined.group_by("commodity").agg(
        pl.len().alias("months"), (pl.col("lstm") < pl.col("tree")).sum().alias("lstm_beats_tree"),
        (pl.col("lstm") < pl.col("mlp")).sum().alias("lstm_beats_mlp_rv"),
        (pl.col("mlp") < pl.col("tree")).sum().alias("mlp_rv_beats_tree"),
    ).sort("commodity")


def naive(errors):
    previous = pl.col("previous")
    table = pooled(errors, *TREE, where=previous).select("commodity", pl.col("mae").alias("tree")).join(
        pooled(errors, *LSTM, where=previous).select("commodity", pl.col("mae").alias("lstm_mlp")), on="commodity").join(
        pooled(errors, "naive", [0]).select("commodity", pl.col("mae").alias("naive"), "n"), on="commodity")
    # Monthly MAE of the LSTM-MLP on the rows with a previous price, against the naive reference.
    a = monthly(errors, *LSTM, where=previous).rename({"mae": "a"})
    b = monthly(errors, "naive", [0]).rename({"mae": "b"})
    joined = a.join(b, on=["commodity", "month"]).sort("commodity", "month")
    t = {c: t_stat((g["a"] - g["b"]).to_numpy(), 3) for (c,), g in joined.group_by("commodity")}
    return table.with_columns(pl.col("commodity").replace_strict(t, return_dtype=pl.Float64).alias("t_lstm_naive"))


def monthly_figure(errors):
    return monthly(errors, *TREE).rename({"mae": "tree"}).join(
        monthly(errors, *LSTM).rename({"mae": "lstm_mlp"}), on=["commodity", "month"]).join(
        monthly(errors, *MLP).rename({"mae": "mlp_rv"}), on=["commodity", "month"])


def groups(errors):
    """MAE of the tree, the MLP-RV and the LSTM-MLP (mean over seeds of each seed's group MAE) by
    days to expiry, moneyness group (those of Table results-where) and option type."""
    parts = []
    for dim, name in (("days", "maturity"), ("group", "moneyness"), ("side", "side")):
        # Options with a strike at or below zero have no moneyness.
        where = pl.col("mny") != "undefined" if dim == "group" else None
        tree = pooled(errors, *TREE, where=where, by=("commodity", dim)).select("commodity", pl.col(dim).alias("bucket"), "n", pl.col("mae").alias("tree"))
        lstm = pooled(errors, *LSTM, where=where, by=("commodity", dim)).select("commodity", pl.col(dim).alias("bucket"), pl.col("mae").alias("lstm"))
        mlp = pooled(errors, *MLP, where=where, by=("commodity", dim)).select("commodity", pl.col(dim).alias("bucket"), pl.col("mae").alias("mlp"))
        parts.append(tree.join(lstm, on=["commodity", "bucket"]).join(mlp, on=["commodity", "bucket"])
                     .with_columns(pl.lit(name).alias("dim")))
    return pl.concat(parts).select("commodity", "dim", "bucket", "n", "tree", "lstm", "mlp")


def traded(errors):
    rows = []
    for flag in (True, False):
        where = pl.col("traded") == flag
        tree = pooled(errors, *TREE, where=where).select("commodity", "n", pl.col("mae").alias("tree"))
        lstm = pooled(errors, *LSTM, where=where).select("commodity", pl.col("mae").alias("lstm_mlp"))
        t = difference_t(errors, LSTM, TREE, where=where)
        rows.append(tree.join(lstm, on="commodity").with_columns(
            pl.lit(flag).alias("traded"), (pl.col("lstm_mlp") / pl.col("tree")).alias("ratio"),
            pl.col("commodity").replace_strict(t, return_dtype=pl.Float64).alias("t")))
    table = pl.concat(rows)
    total = table.group_by("commodity").agg(pl.col("n").sum().alias("total"))
    return table.join(total, on="commodity").with_columns((100 * pl.col("n") / pl.col("total")).alias("share_pct")).sort("commodity", "traded")


def seeds(errors):
    tree = pooled(errors, *TREE).select("commodity", pl.col("mae").alias("tree"))
    rows = []
    for study, seed_list in (("lstm-main", MAIN_SEEDS), ("lstm-seeds", EXTRA_SEEDS)):
        for seed in seed_list:
            if errors.filter((pl.col("source") == study) & (pl.col("seed") == seed)).is_empty():
                continue
            mae = pooled(errors, study, [seed]).select("commodity", "mae").join(tree, on="commodity")
            if study == "lstm-main":
                mlp = pooled(errors, "mlp-rv", [seed]).select("commodity", pl.col("mae").alias("mlp_rv"))
                mae = mae.join(mlp, on="commodity")
            rows.append(mae.with_columns(pl.lit(seed).alias("seed"), (100 * (pl.col("mae") / pl.col("tree") - 1)).alias("vs_tree_pct")))
    return pl.concat(rows, how="diagonal")


def per_commodity(errors):
    common, percom = ("lstm-main", MAIN_SEEDS), ("lstm-per-commodity", MAIN_SEEDS)
    a = pooled(errors, *common).select("commodity", pl.col("mae").alias("common"))
    b = pooled(errors, *percom).select("commodity", pl.col("mae").alias("per_commodity"))
    t = difference_t(errors, percom, common)
    table = a.join(b, on="commodity").with_columns(
        (100 * (pl.col("per_commodity") / pl.col("common") - 1)).alias("change_pct"),
        pl.col("commodity").replace_strict(t, return_dtype=pl.Float64).alias("t"))
    # Mean row: mean log ratio of the seed-mean monthly MAE over the 546 market-months; t over
    # the monthly mean of the log ratios across markets.
    ratios = monthly(errors, *percom).rename({"mae": "b"}).join(monthly(errors, *common).rename({"mae": "a"}), on=["commodity", "month"]) \
        .with_columns((pl.col("b") / pl.col("a")).log().alias("log_ratio"))
    by_month = ratios.group_by("month").agg(pl.col("log_ratio").mean()).sort("month")["log_ratio"].to_numpy()
    mean = pl.DataFrame([{"commodity": "mean", "change_pct": 100 * (math.exp(ratios["log_ratio"].mean()) - 1),
                          "t": t_stat(by_month, 3), "better_share": float((ratios["log_ratio"] < 0).mean())}])
    return pl.concat([table, mean], how="diagonal")


def transformer(errors):
    tft = ("tft-main", MAIN_SEEDS)
    table = pooled(errors, *TREE).select("commodity", pl.col("mae").alias("tree")).join(
        pooled(errors, *LSTM).select("commodity", pl.col("mae").alias("lstm_mlp"), pl.col("rmse").alias("rmse_lstm")), on="commodity").join(
        pooled(errors, *tft).select("commodity", pl.col("mae").alias("tft"), pl.col("rmse").alias("rmse_tft")), on="commodity")
    vs_tree, vs_lstm = difference_t(errors, tft, TREE), difference_t(errors, tft, LSTM)
    table = table.with_columns(
        pl.col("commodity").replace_strict(vs_tree, return_dtype=pl.Float64).alias("t_tree"),
        pl.col("commodity").replace_strict(vs_lstm, return_dtype=pl.Float64).alias("t_lstm"))
    by_group = []
    for dim in ("group", "days"):
        where = pl.col("mny") != "undefined" if dim == "group" else None  # no moneyness for strikes <= 0
        a = pooled(errors, *LSTM, where=where, by=("commodity", dim)).select("commodity", pl.col(dim).alias("group"), pl.col("mae").alias("lstm"))
        b = pooled(errors, *tft, where=where, by=("commodity", dim)).select("commodity", pl.col(dim).alias("group"), pl.col("mae").alias("tft"))
        by_group.append(a.join(b, on=["commodity", "group"]).with_columns(pl.lit(dim).alias("dim")))
    everything = pooled(errors, *LSTM).select("commodity", pl.lit("all").alias("group"), pl.col("mae").alias("lstm")).join(
        pooled(errors, *tft).select("commodity", pl.lit("all").alias("group"), pl.col("mae").alias("tft")), on=["commodity", "group"]).with_columns(pl.lit("all").alias("dim"))
    return table, pl.concat([everything, *by_group])


def liquidity_pricing(errors):
    rows = []
    for study in ("lstm-main", "lstm-traded-only", "lstm-weighted"):
        if errors.filter(pl.col("source") == study).is_empty():
            continue
        for flag in (True, False):
            where = pl.col("traded") == flag
            ratio = pooled(errors, study, MAIN_SEEDS, where=where).select("commodity", "mae").join(
                pooled(errors, *TREE, where=where).select("commodity", pl.col("mae").alias("tree")), on="commodity")
            rows.append(ratio.with_columns(pl.lit(study).alias("study"), pl.lit(flag).alias("traded"),
                                           (pl.col("mae") / pl.col("tree")).alias("ratio")))
    table = pl.concat(rows)
    return table.group_by("study", "traded").agg(pl.col("ratio").mean().alias("mean_ratio")).join(
        table.pivot(on="commodity", index=["study", "traded"], values="ratio"), on=["study", "traded"]).sort("study", "traded")


def sensitivity(results, data_months=None):
    """Each variant of lstm-sensitivity against the lstm-main run of the same window and seed:
    change in MAE (geometric mean of the window ratios), Newey-West t (3 lags) of the monthly mean
    log ratio over the 16 months, share of windows where the variant is better, change by market.
    The seed rows compare seeds 29 and 43 with seed 17 of lstm-main in the same 96 windows."""
    results = Path(results)

    def maes(study, months=None):
        rows = []
        for path in (results / study / "trials").glob("*/*/*/lstm_mlp.predictions.parquet"):
            commodity, month, name = path.parts[-4], path.parts[-3], path.parts[-2]
            if months is not None and month not in months:
                continue
            p = pl.read_parquet(path, columns=["target", "prediction"])
            variant, seed = name.rsplit("-s", 1)
            rows.append({"commodity": commodity, "month": month, "variant": variant, "seed": int(seed),
                         "mae": float((p["prediction"].cast(pl.Float64) - p["target"]).abs().mean())})
        return pl.DataFrame(rows)

    def compare(frame, name):
        monthly_mean = frame.group_by("month").agg(pl.col("lr").mean()).sort("month")["lr"].to_numpy()
        by_market = frame.group_by("commodity").agg(pl.col("lr").mean()).sort("commodity")
        return {"variant": name, "windows": frame.height, "change_pct": 100 * (math.exp(float(frame["lr"].mean())) - 1),
                "t": t_stat(monthly_mean, 3), "better_share": float((frame["lr"] < 0).mean()),
                **{f"change_{c}": 100 * (math.exp(v) - 1) for c, v in by_market.iter_rows()}}

    variants = maes("lstm-sensitivity")
    months = set(variants["month"].unique().to_list())
    control = maes("lstm-main", months).select("commodity", "month", "seed", pl.col("mae").alias("control"))
    joined = variants.join(control, on=["commodity", "month", "seed"]).with_columns((pl.col("mae") / pl.col("control")).log().alias("lr"))
    rows = [compare(joined.filter(pl.col("variant") == v), v) for v in sorted(joined["variant"].unique())]
    first = control.filter(pl.col("seed") == 17).select("commodity", "month", pl.col("control").alias("first"))
    for seed in (29, 43):
        other = control.filter(pl.col("seed") == seed).join(first, on=["commodity", "month"]).with_columns(
            (pl.col("control") / pl.col("first")).log().alias("lr"))
        rows.append(compare(other, f"seed-{seed}-instead-of-17"))
    return pl.DataFrame(rows)


def market_bins(arguments):
    """MAE of the tree and the LSTM-MLP (mean over seeds of the absolute errors) by moneyness bin
    of width 0.05 and by days to expiry (Appendix: results by market)."""
    from ..hedging import days_bin, moneyness_bin

    commodity, results = arguments
    main = Path(results) / "lstm-main"
    seeds = {s: runs(main, commodity, s) for s in MAIN_SEEDS}
    frames = []
    for month, run in seeds[17].items():
        frame = pl.read_parquet(run / "american_tree_rv.predictions.parquet",
                                columns=["row_id", "is_call", "strike", "futures_price", "tau", "target", "prediction"])
        error = [(pl.col("prediction").cast(pl.Float64) - pl.col("target")).abs().alias("tree")]
        for s in MAIN_SEEDS:
            net = pl.read_parquet(seeds[s][month] / "lstm_mlp.predictions.parquet", columns=["row_id", "prediction"])
            frame = frame.join(net.rename({"prediction": f"n{s}"}), on="row_id")
        frames.append(frame.select(
            "row_id", "is_call", "strike", "futures_price", "tau", *error,
            pl.mean_horizontal([(pl.col(f"n{s}").cast(pl.Float64) - pl.col("target")).abs() for s in MAIN_SEEDS]).alias("net"),
        ))
    frame = pl.concat(frames).filter((pl.col("futures_price") > 0) & (pl.col("strike") > 0)).with_columns(
        moneyness_bin().alias("moneyness"), days_bin().alias("maturity"))
    return pl.concat([
        frame.group_by(dim).agg(pl.len().alias("n"), pl.col("tree").mean(), pl.col("net").mean())
        .rename({dim: "bin"}).with_columns(pl.col("bin").cast(pl.String), pl.lit(dim).alias("dim"), pl.lit(commodity).alias("commodity"))
        for dim in ("moneyness", "maturity")
    ])


def relative_errors(arguments):
    """Median signed relative error, price / settlement - 1, of the tree and of each seed of the
    LSTM-MLP by moneyness group of one market (options with a non-positive strike left out)."""
    commodity, results = arguments
    main = Path(results) / "lstm-main"
    seeds = {s: runs(main, commodity, s) for s in MAIN_SEEDS}
    frames = []
    for month, run in seeds[17].items():
        frame = pl.read_parquet(run / "american_tree_rv.predictions.parquet",
                                columns=["row_id", "is_call", "strike", "futures_price", "target", "prediction"])
        frame = frame.rename({"prediction": "tree"})
        for s in MAIN_SEEDS:
            net = pl.read_parquet(seeds[s][month] / "lstm_mlp.predictions.parquet", columns=["row_id", "prediction"])
            frame = frame.join(net.rename({"prediction": f"lstm_s{s}"}), on="row_id")
        frames.append(frame)
    frame = pl.concat(frames).with_columns(moneyness_group(signed_moneyness()).alias("group")).filter(
        pl.col("group").is_not_null())
    relative = lambda column: pl.col(column).cast(pl.Float64) / pl.col("target") - 1
    return frame.group_by("group").agg(
        pl.len().alias("n"), relative("tree").median().alias("tree"),
        *(relative(f"lstm_s{s}").median().alias(f"lstm_s{s}") for s in MAIN_SEEDS),
    ).with_columns(pl.lit(commodity).alias("commodity")).sort("group")


def market_baw(arguments):
    """BAW and RV tree errors of one market on the lstm-main test rows, with the tree's inputs."""
    from ..baw import barone_adesi_whaley_futures
    from ..data import dataset_info
    from ..tree import american_futures_tree

    commodity, results, data = arguments
    dataset = Path(data) / f"{commodity}-140"
    samples = pl.scan_parquet(str(dataset / "samples/*.parquet")).select("row_id", "rate", "sequence_id").collect()
    sequences = pl.read_parquet(dataset / "sequences.parquet").sort("sequence_id")
    returns = np.asarray(sequences["returns"].to_list(), dtype=np.float64)[:, -30:]
    volatility = pl.DataFrame({"sequence_id": sequences["sequence_id"],
                               "sigma": returns.std(axis=1, ddof=1) * np.sqrt(dataset_info(dataset)["annual_sessions"])})
    rows = samples.join(volatility, on="sequence_id")
    parts = []
    for month, run in runs(Path(results) / "lstm-main", commodity, 17).items():
        frame = pl.read_parquet(run / "american_tree_rv.predictions.parquet",
                                columns=["row_id", "is_call", "tau", "strike", "futures_price", "target", "prediction"]).join(rows, on="row_id")
        args = [frame[c].to_numpy() for c in ("futures_price", "strike", "tau", "rate", "sigma", "is_call")]
        if month.endswith("-01"):  # the tree's inputs are reproduced: same prices as the stored tree
            check = american_futures_tree(*[a[:200] for a in args], steps=256)
            if np.abs(check - frame["prediction"].to_numpy()[:200]).max() > 1e-9:
                raise ValueError(f"{commodity} {month}: tree inputs not reproduced")
        parts.append(frame.select("target", pl.col("prediction").cast(pl.Float64).alias("tree")).with_columns(
            pl.Series("baw", barone_adesi_whaley_futures(*args)), pl.lit(month).alias("month")))
    frame = pl.concat(parts)
    return pl.DataFrame([{
        "commodity": commodity, "n": frame.height,
        "mae_tree": float((frame["tree"] - frame["target"]).abs().mean()),
        "mae_baw": float((frame["baw"] - frame["target"]).abs().mean()),
        "rmse_tree": float(((frame["tree"] - frame["target"]) ** 2).mean() ** 0.5),
        "rmse_baw": float(((frame["baw"] - frame["target"]) ** 2).mean() ** 0.5),
        "mean_abs_difference": float((frame["baw"] - frame["tree"]).abs().mean()),
        "max_abs_difference": float((frame["baw"] - frame["tree"]).abs().max()),
    }])


def baw(results, data, errors):
    """Appendix: the Barone-Adesi-Whaley approximation against the RV tree (not crude oil, whose
    prices can be negative), with the LSTM-MLP's MAE for comparison."""
    markets = [c for c in COMMODITIES if c != "crudeoil"]
    with ProcessPoolExecutor(5, mp_context=multiprocessing.get_context("spawn")) as pool:
        table = pl.concat(pool.map(market_baw, [(c, results, data) for c in markets]))
    lstm = pooled(errors, *LSTM).select("commodity", pl.col("mae").alias("mae_lstm_mlp"))
    return table.join(lstm, on="commodity").with_columns(
        (100 * (pl.col("mae_baw") / pl.col("mae_tree") - 1)).alias("baw_vs_tree_pct"))


def tables(errors, results, output, data=None):
    write(overall(errors), output, "overall")
    write(yearly(errors), output, "yearly")
    write(tests(errors), output, "tests")
    write(wins(errors), output, "wins")
    write(naive(errors), output, "naive")
    write(monthly_figure(errors), output, "monthly")
    write(groups(errors), output, "groups")
    write(traded(errors), output, "traded")
    write(seeds(errors), output, "seeds")
    if not errors.filter(pl.col("source") == "lstm-per-commodity").is_empty():
        write(per_commodity(errors), output, "per_commodity")
    if not errors.filter(pl.col("source") == "tft-main").is_empty():
        table, by_group = transformer(errors)
        write(table, output, "transformer")
        write(by_group, output, "transformer_groups")
    write(liquidity_pricing(errors), output, "liquidity_pricing")
    if (Path(results) / "lstm-sensitivity").is_dir():
        write(sensitivity(results), output, "sensitivity")
    with ProcessPoolExecutor(6, mp_context=multiprocessing.get_context("spawn")) as pool:
        write(pl.concat(pool.map(market_bins, [(c, results) for c in COMMODITIES])), output, "pricing_bins")
        write(pl.concat(pool.map(relative_errors, [(c, results) for c in COMMODITIES])), output, "relative_errors")
    if data is not None:
        write(baw(results, data, errors), output, "baw")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True, help="folder of merged studies")
    parser.add_argument("--data", type=Path, required=True, help="folder of the datasets")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "errors.parquet"
    errors = pl.read_parquet(path) if path.exists() else collect(args.results, args.data, args.output)
    tables(errors, args.results, args.output, args.data)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, float_precision=3):
        print(pl.read_csv(args.output / "overall.csv"))


if __name__ == "__main__":
    main()
