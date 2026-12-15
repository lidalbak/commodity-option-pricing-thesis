"""Hedging and trading tables of the thesis (Results: economic evaluation; Appendix D).

    python -m commodity_options.thesis.economics --econ econ --data data/datasets --output tables

`econ/<study>` holds the outputs of scripts/run_economics.sh for one study:
  trading/<variant>/<commodity>-<seed>/  daily, trades and metrics of the threshold strategy
                                         (variants: all, all-nospread, traded, traded-nospread,
                                         no_deep_otm, calls_moneyness_80)
  bundles/<commodity>-<seed>/            the bundles the strategy was run on
  hedging-s<seed>/report/                the hedging report of one seed

Networks are averaged over seeds 17, 29 and 43. A gain of the mean over seeds is the mean of the
seeds' gains (the unhedged error is the same), and its test uses the mean over seeds of the daily
loss differentials. Trading tests use the mean over seeds of the daily returns.
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from ..hedging import days_bin, moneyness_bin
from .common import (COMMODITIES, EXTRA_SEEDS, MAIN_SEEDS, moneyness_group, signed_moneyness,
                     t_stat, write)

TREE = "american_tree_rv"


# ---------------------------------------------------------------- trading


def trading_runs(econ, variant, seeds):
    """{(commodity, seed): folder} of one trading variant."""
    root = Path(econ) / "trading" / variant
    return {(c, s): root / f"{c}-{s}" for c in COMMODITIES for s in seeds if (root / f"{c}-{s}" / "metrics.parquet").exists()}


def trading_table(econ, network, seeds=MAIN_SEEDS, variant="all"):
    """Total return (%) and Sharpe ratio of the tree and the network (mean over seeds), and the
    Newey-West t (7 lags) of the difference of their seed-mean daily returns."""
    rows = []
    folders = trading_runs(econ, variant, seeds)
    for c in COMMODITIES:
        metrics, daily = [], []
        for s in seeds:
            if (c, s) not in folders:
                continue
            metrics.append(pl.read_parquet(folders[(c, s)] / "metrics.parquet").with_columns(pl.lit(s).alias("seed")))
            daily.append(pl.read_parquet(folders[(c, s)] / "daily.parquet").with_columns(pl.lit(s).alias("seed")))
        if not metrics:
            continue
        m = pl.concat(metrics).group_by("model").agg(pl.col("total_return").mean() * 100, pl.col("sharpe").mean())
        d = pl.concat(daily).group_by("model", "date").agg(pl.col("return").mean(), pl.col("risk_free_return").first())
        tree = d.filter(pl.col("model") == TREE).sort("date")
        net = d.filter(pl.col("model") == network).sort("date")
        cash = float((1 + tree["risk_free_return"]).product() - 1) * 100
        get = dict(m.select("model", "total_return").iter_rows())
        sharpe = dict(m.select("model", "sharpe").iter_rows())
        rows.append({"commodity": c, "return_tree": get[TREE], "return_network": get[network],
                     "sharpe_tree": sharpe[TREE], "sharpe_network": sharpe[network],
                     "t_network_tree": t_stat((net["return"] - tree["return"]).to_numpy(), 7), "cash_return": cash})
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- hedging


def hedging_reports(econ, seeds):
    return {s: Path(econ) / f"hedging-s{s}" / "report" for s in seeds if (Path(econ) / f"hedging-s{s}" / "report" / "gains_h1.csv").exists()}


def network_of(report):
    columns = pl.read_csv(report / "gains_h1.csv").columns
    return [c for c in columns if c not in ("commodity", "pairs", "days", "tree_rv", "tree_iv")][0]


def seed_mean_t(reports, horizon, subset="all", lags=None):
    """t of the network against the RV tree on the mean over seeds of the daily differentials,
    per market and pooled (equal weight over markets on each date)."""
    lags = lags or max(5, horizon)
    frames = []
    for s, report in reports.items():
        network = network_of(report)
        frames.append(pl.read_parquet(report / "daily.parquet").filter(
            (pl.col("horizon") == horizon) & (pl.col("subset") == subset) & (pl.col("method") == network)))
    mean = pl.concat(frames).group_by("commodity", "date").agg(pl.col("value").mean()).sort("commodity", "date")
    result = {c: t_stat(g.sort("date")["value"].to_numpy(), lags) for (c,), g in mean.group_by("commodity")}
    pooled = mean.pivot(on="commodity", index="date", values="value").sort("date")
    result["pooled"] = t_stat(pooled.select(pl.mean_horizontal(pl.exclude("date"))).to_series().to_numpy(), lags)
    return result


def per_seed_t(report, horizon, subset="all"):
    return seed_mean_t({0: report}, horizon, subset)


def hedging_table(econ, seeds=MAIN_SEEDS):
    reports = hedging_reports(econ, seeds)
    rows = {}
    for horizon in (1, 20):
        frames = []
        for s, report in reports.items():
            network = network_of(report)
            frames.append(pl.read_csv(report / f"gains_h{horizon}.csv").select(
                "commodity", "tree_rv", "tree_iv", pl.col(network).alias("network")).with_columns(pl.lit(s).alias("seed")))
        gains = pl.concat(frames).group_by("commodity").agg(pl.col("tree_rv", "tree_iv", "network").mean())
        t = seed_mean_t(reports, horizon)
        for row in gains.iter_rows(named=True):
            key = row["commodity"]
            rows.setdefault(key, {"commodity": key})
            rows[key].update({f"{k}_h{horizon}": v for k, v in row.items() if k != "commodity"})
            rows[key][f"t_h{horizon}"] = t.get("pooled" if key == "equal-weight mean" else key)
            for s, report in reports.items():
                rows[key][f"t_h{horizon}_s{s}"] = per_seed_t(report, horizon).get("pooled" if key == "equal-weight mean" else key)
    table = pl.DataFrame(list(rows.values())).with_columns(
        ((1 - pl.col("network_h1")) / (1 - pl.col("tree_rv_h1"))).alias("risk_left_ratio"))
    scales = []
    for s, report in reports.items():
        network = network_of(report)
        scales.append(pl.read_csv(report / "error_scales_h1.csv").select(
            "commodity", "mae_usd_none", "mae_usd_tree_rv", pl.col(f"mae_usd_{network}").alias("mae_usd_network")))
    usd = pl.concat(scales).group_by("commodity").agg(pl.col("mae_usd_none").first(), pl.col("mae_usd_tree_rv").first(),
                                                       pl.col("mae_usd_network").mean())
    return table.join(usd, on="commodity", how="left").sort("commodity")


def hedging_groups(econ, seeds=MAIN_SEEDS):
    """Gains by year, moneyness, maturity and liquidity (mean over markets, then over seeds)."""
    parts = []
    reports = hedging_reports(econ, seeds)
    for name in ("year", "moneyness", "maturity", "liquidity"):
        frames = []
        for s, report in reports.items():
            network = network_of(report)
            frames.append(pl.read_csv(report / f"gains_by_{name}_mean.csv").select(
                pl.col(name).cast(pl.String).alias("group"), "tree_rv", "tree_iv", pl.col(network).alias("network")))
        parts.append(pl.concat(frames).group_by("group").agg(pl.col("tree_rv", "tree_iv", "network").mean())
                     .with_columns(pl.lit(name).alias("dim")).sort("group"))
    everything = hedging_table(econ, seeds).filter(pl.col("commodity") == "equal-weight mean").select(
        pl.lit("all").alias("group"), pl.col("tree_rv_h1").alias("tree_rv"), pl.col("tree_iv_h1").alias("tree_iv"),
        pl.col("network_h1").alias("network"), pl.lit("all").alias("dim"))
    return pl.concat([everything, *parts])


def hedging_bins(econ, seeds=MAIN_SEEDS):
    """Gains of the tree and the network (mean over seeds) by moneyness bin and days to expiry."""
    frames = []
    for s, report in hedging_reports(econ, seeds).items():
        network = network_of(report)
        for dim, name in (("moneyness", "moneyness_bin"), ("maturity", "days_bin")):
            frames.append(pl.read_csv(report / f"gains_by_{name}.csv").select(
                "commodity", pl.col(name).cast(pl.String).alias("bin"), pl.col("tree_rv").alias("tree"),
                pl.col(network).alias("net")).with_columns(pl.lit(dim).alias("dim")))
    return pl.concat(frames).group_by("commodity", "dim", "bin").agg(pl.col("tree").mean(), pl.col("net").mean()).sort("commodity", "dim", "bin")


# ---------------------------------------------------------------- robustness


def seeds_table(econ_main, econ_seeds):
    """Hedge gain and pooled t, mean return and markets above the tree for each of the nine seeds."""
    rows = []
    for econ, seeds in ((econ_main, MAIN_SEEDS), (econ_seeds, EXTRA_SEEDS)):
        reports = hedging_reports(econ, seeds)
        for s in seeds:
            row = {"seed": s}
            if s in reports:
                gains = pl.read_csv(reports[s] / "gains_h1.csv")
                row["hedge_gain"] = float(gains.filter(pl.col("commodity") == "equal-weight mean")[network_of(reports[s])][0])
                row["hedge_t"] = per_seed_t(reports[s], 1)["pooled"]
            folders = trading_runs(econ, "all", [s])
            if folders:
                returns, beats = [], 0
                for (c, _), folder in folders.items():
                    m = dict(pl.read_parquet(folder / "metrics.parquet").select("model", "total_return").iter_rows())
                    network = [k for k in m if k != TREE][0]
                    returns.append(100 * m[network])
                    beats += int(m[network] > m[TREE])
                row.update(mean_return=float(np.mean(returns)), markets_above_tree=beats)
            rows.append(row)
    return pl.DataFrame(rows)


def seed_means(econ_main, econ_seeds):
    """The mean rows of Table app-seeds, for seeds 17, 29 and 43 and for all nine seeds: mean hedge
    gain, pooled test on the mean over seeds of the daily differentials, mean total return over the
    six markets, and the markets where the mean over seeds of the total return is above the tree's."""
    main, extra = hedging_reports(econ_main, MAIN_SEEDS), hedging_reports(econ_seeds, EXTRA_SEEDS)
    rows = []
    for name, reports, groups in (("17, 29 and 43", main, [(econ_main, MAIN_SEEDS)]),
                                  ("nine seeds", {**main, **extra}, [(econ_main, MAIN_SEEDS), (econ_seeds, EXTRA_SEEDS)])):
        gains = [float(pl.read_csv(r / "gains_h1.csv").filter(pl.col("commodity") == "equal-weight mean")[network_of(r)][0])
                 for r in reports.values()]
        network, tree = {}, {}
        for econ, seeds in groups:
            for (c, _), folder in trading_runs(econ, "all", seeds).items():
                m = dict(pl.read_parquet(folder / "metrics.parquet").select("model", "total_return").iter_rows())
                network.setdefault(c, []).append(100 * m[[k for k in m if k != TREE][0]])
                tree[c] = 100 * m[TREE]
        means = {c: float(np.mean(v)) for c, v in network.items()}
        rows.append({"seeds": name, "hedge_gain": float(np.mean(gains)), "hedge_t": seed_mean_t(reports, 1)["pooled"],
                     "mean_return": float(np.mean(list(means.values()))),
                     "markets_above_tree": sum(means[c] > tree[c] for c in means)})
    return pl.DataFrame(rows)


def daily_returns(econ, network, seeds=MAIN_SEEDS):
    """Mean over seeds of the network's daily returns, per market."""
    frames = [pl.read_parquet(folder / "daily.parquet").filter(pl.col("model") == network).select("date", "return")
              .with_columns(pl.lit(c).alias("commodity")) for (c, _), folder in trading_runs(econ, "all", seeds).items()]
    return pl.concat(frames).group_by("commodity", "date").agg(pl.col("return").mean())


def compare_studies(econ_main, econ_other):
    """Per market: hedge gain and return of another study against the main LSTM-MLP (mean over seeds),
    with the Newey-West t (7 lags) of the other study's seed-mean daily returns minus the main one's."""
    main, other = hedging_table(econ_main), hedging_table(econ_other)
    t_main, t_other = trading_table(econ_main, "lstm_mlp"), trading_table(econ_other, _network(econ_other))
    joined = daily_returns(econ_other, _network(econ_other)).join(
        daily_returns(econ_main, "lstm_mlp"), on=["commodity", "date"], suffix="_main").sort("commodity", "date")
    t_vs_main = {c: t_stat((g["return"] - g["return_main"]).to_numpy(), 7) for (c,), g in joined.group_by("commodity")}
    t_other = t_other.with_columns(pl.col("commodity").replace_strict(t_vs_main, return_dtype=pl.Float64).alias("t_vs_main"))
    return (main.select("commodity", pl.col("network_h1").alias("hedge_main"), pl.col("tree_rv_h1").alias("hedge_tree"))
            .join(other.select("commodity", pl.col("network_h1").alias("hedge_other"), pl.col("t_h1").alias("t_hedge_other")), on="commodity")
            .join(t_main.select("commodity", pl.col("return_network").alias("return_main"), pl.col("return_tree")), on="commodity", how="left")
            .join(t_other.select("commodity", pl.col("return_network").alias("return_other"),
                                 pl.col("t_network_tree").alias("t_return_other"),
                                 pl.col("t_vs_main").alias("t_return_vs_main")), on="commodity", how="left"))


def _network(econ):
    for folder in trading_runs(econ, "all", MAIN_SEEDS).values():
        return [m for m in pl.read_parquet(folder / "metrics.parquet")["model"].to_list() if m != TREE][0]


def transformer_table(econ_main, econ_tft):
    """Transformer against the tree: lowest per-seed hedging t, returns and their t."""
    table = compare_studies(econ_main, econ_tft)
    reports = hedging_reports(econ_tft, MAIN_SEEDS)
    lowest = {}
    for s, report in reports.items():
        for k, v in per_seed_t(report, 1).items():
            lowest[k] = min(lowest.get(k, np.inf), v)
    lowest["equal-weight mean"] = lowest.pop("pooled")
    return table.with_columns(pl.col("commodity").replace_strict(lowest, default=None, return_dtype=pl.Float64).alias("lowest_seed_t"))


def liquidity_table(econ):
    """Panels B and C of Table results-liquidity for the studies present in `econ`."""
    rows = []
    for study in ("lstm-main", "lstm-traded-only", "lstm-weighted"):
        folder = Path(econ) / study
        if not folder.is_dir():
            continue
        reports = hedging_reports(folder, MAIN_SEEDS)
        groups = hedging_groups(folder).filter(pl.col("dim") == "liquidity")
        gains = hedging_table(folder).filter(pl.col("commodity") == "equal-weight mean").row(0, named=True)
        row = {"study": study, "hedge_all": gains["network_h1"], "hedge_all_tree": gains["tree_rv_h1"],
               "hedge_traded_both": float(groups.filter(pl.col("group") == "traded_both")["network"][0]),
               "hedge_traded_both_tree": float(groups.filter(pl.col("group") == "traded_both")["tree_rv"][0]),
               "t_traded_both": seed_mean_t(reports, 1, "traded_both")["pooled"]}
        network = _network(folder)
        for variant in ("all", "traded", "traded-nospread", "all-nospread"):
            table = trading_table(folder, network, variant=variant)
            if table.height:
                row[f"return_{variant}"] = float(table["return_network"].mean())
                row[f"return_{variant}_tree"] = float(table["return_tree"].mean())
        rows.append(row)
    return pl.DataFrame(rows)


def universes_table(econ):
    rows = []
    for variant in ("all", "no_deep_otm", "calls_moneyness_80"):
        table = trading_table(econ, "lstm_mlp", variant=variant)
        if table.height:
            rows.append({"universe": variant, "return_tree": float(table["return_tree"].mean()),
                         "return_lstm_mlp": float(table["return_network"].mean()),
                         "max_abs_t": float(table["t_network_tree"].abs().max()),
                         **{f"lstm_minus_tree_{r['commodity']}": r["return_network"] - r["return_tree"] for r in table.iter_rows(named=True)}})
    return pl.DataFrame(rows)


def activity(econ, errors, seeds=MAIN_SEEDS):
    """Panel B of Table app-trading: positions opened and closed by a reversed signal, cost of
    short positions closed by the stop (percent of the starting cash), per market, mean over the
    markets and seeds; and the share of far out-of-the-money options with a buy or sell signal."""
    rows = []
    for (c, s), folder in trading_runs(econ, "all", seeds).items():
        trades = pl.read_parquet(folder / "trades.parquet")
        for model, group in trades.group_by("model"):
            rows.append({"model": model[0], "opened": group.filter(pl.col("reason") == "entry").height,
                         "reversed": group.filter(pl.col("reason") == "opposite_signal").height,
                         "stop_cost_pct": -float(group.filter(pl.col("reason") == "short_stop")["realized_pnl"].sum()) / 1e4})
    table = pl.DataFrame(rows).group_by("model").agg(pl.col("opened", "reversed", "stop_cost_pct").mean())
    far = errors.filter((pl.col("group") == "deep_otm_far") & (pl.col("mny") != "undefined"))
    signals = []
    for name, source in (("american_tree_rv", ("tree", [0])), ("lstm_mlp", ("lstm-main", list(seeds)))):
        rows = far.filter((pl.col("source") == source[0]) & pl.col("seed").is_in(source[1])).group_by("commodity", "seed").agg(
            (pl.col("buy").sum() / pl.col("n").sum()).alias("buy"), (pl.col("sell").sum() / pl.col("n").sum()).alias("sell"))
        mean = rows.group_by("commodity").agg(pl.col("buy", "sell").mean())
        signals.append({"model": name, "far_otm_buy_pct": 100 * float(mean["buy"].mean()),
                        "far_otm_sell_pct": 100 * float(mean["sell"].mean())})
    return table.join(pl.DataFrame(signals), on="model").sort("model")


def delta_at_strike(econ, market_data, seed=17, window=0.005):
    """Mean delta of calls with 31 to 180 days to expiry just below and just above the strike
    (|ln(F/K)| < window), per market and pooled over all options (one seed)."""
    frames = []
    for c in COMMODITIES:
        files = sorted((Path(econ) / f"deltas-s{seed}").glob(f"{c}-*.parquet"))
        if not files:
            continue
        samples = pl.scan_parquet(str(Path(market_data) / f"{c}-matched" / "samples/*.parquet")).select(
            "row_id", "is_call", "strike", "tau").collect()
        deltas = pl.concat([pl.read_parquet(f, columns=["row_id", "futures_price", "delta"]) for f in files])
        frames.append(deltas.join(samples, on="row_id").with_columns(pl.lit(c).alias("commodity")))
    days = pl.col("tau") * 365
    frame = (pl.concat(frames)
             .filter(pl.col("is_call").cast(pl.Boolean) & (days > 30) & (days <= 180) & (pl.col("strike") > 0))
             .with_columns((pl.col("futures_price") / pl.col("strike")).log().alias("x"))
             .filter(pl.col("x").abs() < window)
             .with_columns(pl.when(pl.col("x") < 0).then(pl.lit("below")).otherwise(pl.lit("above")).alias("side")))
    by_market = frame.group_by("commodity", "side").agg(pl.len().alias("n"), pl.col("delta").mean())
    everything = frame.group_by("side").agg(pl.len().alias("n"), pl.col("delta").mean()).with_columns(
        pl.lit("pooled").alias("commodity"))
    return pl.concat([by_market, everything.select(by_market.columns)]).sort("commodity", "side")


# ---------------------------------------------------------------- option groups


def round_trips(econ, market_data, seeds=MAIN_SEEDS):
    """Closed positions with the option's group and liquidity on the entry day."""
    trips = []
    for (c, s), folder in trading_runs(econ, "all", seeds).items():
        samples = pl.scan_parquet(str(Path(market_data) / f"{c}-matched" / "samples/*.parquet")).select(
            "row_id", "futures_price", "strike", "is_call", "volume", "tau").collect()
        trades = pl.read_parquet(folder / "trades.parquet")
        market = pl.read_parquet(Path(econ) / "bundles" / f"{c}-{s}" / "market.parquet", columns=["row_id", "date", "option_id"])
        rank = pl.int_range(pl.len()).over("model", "option_id").alias("k")
        entries = trades.filter(pl.col("reason") == "entry").sort("model", "option_id", "date").with_columns(rank).select(
            "model", "option_id", "k", pl.col("date").alias("entry_date"), "quantity")
        exits = trades.filter(pl.col("reason") != "entry").sort("model", "option_id", "date").with_columns(rank).select(
            "model", "option_id", "k", "reason", "realized_pnl")
        frame = (entries.join(exits, on=["model", "option_id", "k"], how="left")
                 .join(market.rename({"date": "entry_date"}), on=["entry_date", "option_id"], how="left")
                 .join(samples, on="row_id", how="left"))
        trips.append(frame.with_columns(
            moneyness_group(signed_moneyness()).alias("group"),
            pl.when(pl.col("quantity") > 0).then(pl.lit("long")).otherwise(pl.lit("short")).alias("side"),
            pl.when(pl.col("volume") > 0).then(pl.lit("traded")).otherwise(pl.lit("untraded")).alias("liquidity"),
            pl.lit(c).alias("commodity"), pl.lit(s).alias("seed"),
            moneyness_bin().cast(pl.String).alias("moneyness_bin"), days_bin().alias("days_bin"),
        ).select("model", "commodity", "seed", "group", "side", "liquidity", "reason", "realized_pnl",
                 "moneyness_bin", "days_bin"))
    return pl.concat(trips)


def trading_bins(trips):
    """Result of closed positions by bin at entry, percent of the starting cash, mean over seeds."""
    seeds = trips["seed"].n_unique()
    parts = []
    for dim, column in (("moneyness", "moneyness_bin"), ("maturity", "days_bin")):
        rows = trips.filter(pl.col(column).is_not_null()).group_by("commodity", column, "model").agg(
            (pl.col("realized_pnl").sum() / 1e4 / seeds).alias("pnl"))
        parts.append(rows.with_columns(pl.when(pl.col("model") == TREE).then(pl.lit("tree")).otherwise(pl.lit("net")).alias("model"))
                     .pivot(on="model", index=["commodity", column], values="pnl").fill_null(0)
                     .rename({column: "bin"}).with_columns(pl.lit(dim).alias("dim")))
    return pl.concat(parts, how="diagonal")


def group_table(errors, econ, market_data, output):
    """Table results-where: share of rows, traded share and MAE ratio (pricing), hedge gain and
    delta distance (hedging), and closed-position results in percent of the starting cash
    (trading), by moneyness group and by liquidity."""
    lstm = errors.filter((pl.col("source") == "lstm-main") & pl.col("seed").is_in(list(MAIN_SEEDS)))
    tree = errors.filter(pl.col("source") == "tree")

    def ratio(dim, tree, lstm):
        a = tree.group_by("commodity", dim).agg((pl.col("abs").sum() / pl.col("n").sum()).alias("tree"), pl.col("n").sum())
        b = (lstm.group_by("commodity", dim, "seed").agg((pl.col("abs").sum() / pl.col("n").sum()).alias("mae"))
             .group_by("commodity", dim).agg(pl.col("mae").mean().alias("lstm")))
        return a.join(b, on=["commodity", dim]).group_by(dim).agg(
            pl.col("n").sum(), (pl.col("lstm") / pl.col("tree")).mean().alias("mae_ratio"))

    # Moneyness groups leave out the crude oil options with a strike at or below zero.
    defined = pl.col("mny") != "undefined"
    pricing = ratio("group", tree.filter(defined), lstm.filter(defined)).rename({"group": "key"})
    traded_share = tree.filter(defined).group_by("group").agg(
        (pl.col("n").filter(pl.col("traded")).sum() / pl.col("n").sum()).alias("traded_share")).rename({"group": "key"})
    liquidity = ratio("traded", tree, lstm).with_columns(pl.when(pl.col("traded")).then(pl.lit("traded")).otherwise(pl.lit("untraded")).alias("key")).drop("traded")
    pricing = pl.concat([pricing.join(traded_share, on="key"), liquidity], how="diagonal")
    total = float(tree["n"].sum())
    pricing = pricing.with_columns((pl.col("n") / total).alias("share"))
    # Hedging liquidity rows: options that traded on both days of the pair, or on neither.
    hedging = hedging_groups(econ).filter(pl.col("dim").is_in(["moneyness", "liquidity"])).select(
        pl.col("group").replace({"traded_both": "traded", "traded_neither": "untraded"}).alias("key"),
        pl.col("tree_rv").alias("hedge_tree"), pl.col("network").alias("hedge_lstm"))
    distance = pl.read_csv(Path(econ) / "hedging-s17" / "report" / "delta_distance.csv")
    network = [c for c in distance.columns if c.startswith("distance_") and c != "distance_tree_rv"][0]
    # Seed 17, mean over the markets of each market's mean distance.
    dist = distance.group_by("group").agg(pl.col("distance_tree_rv", network).mean()).rename(
        {"group": "key", network: "distance_lstm"}).with_columns(
        pl.col("key").replace({"traded_both": "traded", "traded_neither": "untraded"}))
    trips = round_trips(econ, market_data)
    write(trading_bins(trips), Path(output), "trading_bins")
    runs = trips.select("commodity", "seed").unique().height

    def pnl(dim):
        return trips.filter(pl.col(dim).is_not_null()).group_by("model", dim).agg((pl.col("realized_pnl").sum() / 1e4 / runs).alias("pnl_pct")).pivot(
            on="model", index=dim, values="pnl_pct").select(
            pl.col(dim).alias("key"), pl.col(TREE).alias("trading_tree"), pl.col("lstm_mlp").alias("trading_lstm"))

    trading = pl.concat([pnl("group"), pnl("liquidity")])
    return pricing.join(hedging, on="key", how="left").join(dist, on="key", how="left").join(trading, on="key", how="left")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--econ", type=Path, required=True, help="folder of econ/<study> outputs")
    parser.add_argument("--data", type=Path, required=True, help="folder of the datasets")
    parser.add_argument("--output", type=Path, required=True, help="table folder (with errors.parquet)")
    args = parser.parse_args()
    main_study = args.econ / "lstm-main"
    write(trading_table(main_study, "lstm_mlp"), args.output, "trading")
    write(hedging_table(main_study), args.output, "hedging")
    write(hedging_groups(main_study), args.output, "hedging_groups")
    if (args.econ / "lstm-seeds").is_dir():
        write(seeds_table(main_study, args.econ / "lstm-seeds"), args.output, "seed_economics")
        write(seed_means(main_study, args.econ / "lstm-seeds"), args.output, "seed_means")
    if (args.econ / "tft-main").is_dir():
        write(transformer_table(main_study, args.econ / "tft-main"), args.output, "transformer_economics")
    if (args.econ / "lstm-per-commodity").is_dir():
        write(compare_studies(main_study, args.econ / "lstm-per-commodity"), args.output, "per_commodity_economics")
    write(liquidity_table(args.econ), args.output, "liquidity_economics")
    write(universes_table(main_study), args.output, "universes")
    if trading_runs(main_study, "naive", (17,)):
        # The naive reference traded on the seed-17 bundles (trading evaluate --naive).
        write(trading_table(main_study, "naive", seeds=(17,), variant="naive"), args.output, "naive_trading")
    write(activity(main_study, pl.read_parquet(args.output / "errors.parquet")), args.output, "activity")
    errors = pl.read_parquet(args.output / "errors.parquet")
    write(group_table(errors, main_study, args.data, args.output), args.output, "groups_economics")
    write(hedging_bins(main_study), args.output, "hedging_bins")
    if (args.econ / "tft-main").is_dir():
        write(hedging_groups(args.econ / "tft-main"), args.output, "hedging_groups_tft")
        write(pl.concat([delta_at_strike(args.econ / study, args.data).with_columns(pl.lit(study).alias("study"))
                         for study in ("tft-main", "lstm-main")]), args.output, "delta_at_strike")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, float_precision=3):
        print(pl.read_csv(args.output / "trading.csv"))
        print(pl.read_csv(args.output / "hedging.csv"))


if __name__ == "__main__":
    main()
