"""Delta hedging with each model's futures delta (Results: economic evaluation).

A long option is hedged at each settlement with -delta futures and rebalanced at the next
settlement. The hedging error over one session is

    e = (V1 - V0) - r0 V0 dt - delta0 (F1 - F0),

with V the option settlement, F the settlement of its own futures contract, r0 the rate
known at the first settlement and dt the calendar time between the settlements. The gain
of a method is 1 - sum(e^2) / sum(e_unhedged^2); methods are compared with a
Diebold-Mariano test on the daily mean of (e_method^2 - e_benchmark^2) / F^2 with
Newey-West standard errors.

Deltas: none (unhedged), tree_rv (the American tree at the 30-day realized volatility),
tree_iv (the same tree at the volatility implied by the option's own settlement) and one
column per network, by central differences of its saved checkpoint.

    python -m commodity_options.hedging deltas --runs results/lstm-main --seed 17 \
        --data data/datasets --output econ/lstm-main/deltas-s17
    python -m commodity_options.hedging build --bundles econ/lstm-main/bundles --seed 17 \
        --market data/datasets --deltas lstm_mlp=econ/lstm-main/deltas-s17 \
        --output econ/lstm-main/hedging-s17
    python -m commodity_options.hedging report econ/lstm-main/hedging-s17
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import date
import json
import math
from pathlib import Path

import numpy as np
import polars as pl

from .io import file_hash, load_json, now
from .metrics import newey_west
from .option_math import bachelier, black_76, implied
from .trading import run_config

TREE_STEPS = 256
DAYS_PER_YEAR = 365.0
MATURITY_EDGES = (30, 90, 180)  # calendar days to expiry
HORIZONS = (1, 20)
TREE_WORKERS = 8
TREE_CHUNK = 50_000
BENCHMARKS = ("tree_rv", "tree_iv")
# Checkpoint prices recomputed on the CPU must agree with the stored (GPU) predictions within
# half of the smallest price increment.
HALF_TICK = {"gold": 0.05, "copper": 0.025, "crudeoil": 0.005, "corn": 0.0625, "wheat": 0.0625,
             "leanhogs": 0.0125}
MARKET = {"gold": "gold-matched", "copper": "copper-matched", "crudeoil": "crudeoil-matched",
          "corn": "corn-matched", "wheat": "wheat-matched", "leanhogs": "leanhogs-matched"}


def tree_price_delta(
    futures, strike, tau, rate, sigma, is_call, *, steps=TREE_STEPS, normal=False, batch_size=512
):
    """American futures-option tree price and its first-step delta.

    The arithmetic is that of `benchmarks.american_futures_tree` (multiplicative
    CRR, martingale probability 1/(e^a + 1)) or `american_normal_futures_tree`
    (additive, probability 1/2), so the price is identical to the benchmark's.
    The delta is the standard tree estimate (V(1,1) - V(1,0)) / (F(1,1) - F(1,0))
    from the two nodes after the first step, which includes early exercise.
    Rows with tau = 0 or sigma = 0 take the slope of their deterministic value.
    """
    arrays = np.broadcast_arrays(
        *[np.asarray(x, dtype=float) for x in (futures, strike, tau, rate, sigma, is_call)]
    )
    if not all(np.isfinite(x).all() for x in arrays):
        raise ValueError("Pricing inputs must be finite")
    f, k, t, r, s, call = (x.ravel() for x in arrays)
    if np.any(t < 0) or np.any(s < 0):
        raise ValueError("Require tau, sigma >= 0")
    if not normal and (np.any(f <= 0) or np.any(k <= 0)):
        raise ValueError("The lognormal tree requires F, K > 0")
    sign = np.where(call.astype(bool), 1.0, -1.0)
    intrinsic = np.maximum(sign * (f - k), 0.0)
    price = intrinsic.copy()
    delta = np.where(intrinsic > 0, sign, 0.0)
    deferred = (t > 0) & (s == 0) & (r < 0) & (intrinsic > 0)
    growth = np.exp(-r[deferred] * t[deferred])
    price[deferred] *= growth
    delta[deferred] *= growth
    active = np.flatnonzero((t > 0) & (s > 0))
    for offset in range(0, len(active), batch_size):
        ix = active[offset : offset + batch_size]
        dt = t[ix, None] / steps
        disc = np.exp(-r[ix, None] * dt)
        if normal:
            jump = s[ix, None] * np.sqrt(dt)
            p = 0.5

            def levels(n, ix=ix, jump=jump):
                return f[ix, None] + jump * (2 * np.arange(n + 1) - n)
        else:
            a = s[ix, None] * np.sqrt(dt)
            p = 1.0 / (np.exp(a) + 1.0)

            def levels(n, ix=ix, a=a):
                return f[ix, None] * np.exp(a * (2 * np.arange(n + 1) - n))

        values = np.maximum(sign[ix, None] * (levels(steps) - k[ix, None]), 0.0)
        for n in range(steps - 1, -1, -1):
            continuation = disc * ((1 - p) * values[:, :-1] + p * values[:, 1:])
            nodes = levels(n)
            values = np.maximum(
                continuation, np.maximum(sign[ix, None] * (nodes - k[ix, None]), 0.0)
            )
            if n == 1:
                delta[ix] = (values[:, 1] - values[:, 0]) / (nodes[:, 1] - nodes[:, 0])
        price[ix] = values[:, 0]
    if not (np.isfinite(price).all() and np.isfinite(delta).all()):
        raise FloatingPointError("Tree overflow; inspect the input range")
    return price.reshape(arrays[0].shape), delta.reshape(arrays[0].shape)


def american_implied_volatility(
    price_and_delta,
    settlement,
    futures,
    strike,
    tau,
    rate,
    is_call,
    sigma0,
    *,
    normal=False,
    iterations=3,
):
    """American implied volatility by de-Americanization, and the tree delta there.

    The early-exercise premium of the American tree over the European formula at
    volatility s, eep(s) = tree(s) - european(s), is removed from the observed
    American settlement and the European formula is inverted for the
    remainder; the premium is re-evaluated at the new volatility and the step
    repeated (`iterations` tree passes in total, starting from sigma0). Returns
    (sigma, tree delta at sigma, |tree price at sigma - settlement|). Rows whose
    de-Americanized price has no European implied volatility are NaN. At the
    exercise boundary (settlement = intrinsic) the volatility is not identified,
    but the tree delta there is the exercise slope whatever the volatility.

    `price_and_delta(sigma)` must return the American tree price and delta for
    all rows at the given volatilities (vectorized; NaN volatility rows ignored).
    """
    model = bachelier if normal else black_76
    sigma = np.asarray(sigma0, float)
    for _ in range(iterations):
        usable = np.isfinite(sigma)
        safe = np.where(usable, sigma, 1.0)
        american, delta = price_and_delta(safe)
        with np.errstate(all="ignore"):
            european = model(futures, strike, tau, rate, safe, is_call)[0]
        premium = np.where(usable, american - european, np.nan)
        sigma, _ = implied(settlement - premium, futures, strike, tau, rate, is_call, normal)
    usable = np.isfinite(sigma)
    american, delta = price_and_delta(np.where(usable, sigma, 1.0))
    residual = np.where(usable, np.abs(american - settlement), np.nan)
    return sigma, np.where(usable, delta, np.nan), residual


def session_pairs(panel, delta_columns):
    """Join each quote with the same option's quote at the next session.

    `panel` has one row per option and settlement date with columns option,
    session (consecutive integers of the commodity's trading calendar), date,
    settlement, futures_price, rate and the delta columns (plus any attributes,
    which are kept from the first leg). A pair exists only if the option is quoted
    at exactly the next session; nothing is carried across gaps.
    """
    nxt = panel.select(
        "option",
        (pl.col("session") - 1).alias("session"),
        pl.col("date").alias("next_date"),
        pl.col("settlement").alias("next_settlement"),
        pl.col("futures_price").alias("next_futures"),
        *([pl.col("volume").alias("next_volume")] if "volume" in panel.columns else []),
    )
    pairs = panel.join(nxt, on=["option", "session"], how="inner")
    dt = (pl.col("next_date") - pl.col("date")).dt.total_days() / DAYS_PER_YEAR
    pairs = pairs.with_columns(
        (pl.col("next_futures") - pl.col("futures_price")).alias("dF"),
        (
            pl.col("next_settlement")
            - pl.col("settlement")
            - pl.col("rate") * pl.col("settlement") * dt
        ).alias("dv_financed"),
    )
    return pairs.with_columns(
        (pl.col("dv_financed") - pl.col(column) * pl.col("dF")).alias(f"error_{column}")
        for column in delta_columns
    )


def cumulative_errors(pairs, methods, horizon):
    """Hedged profit over `horizon` consecutive sessions with daily rebalancing.

    Sums the one-session errors of an option over sessions s..s+horizon-1 when all
    of them exist (no gaps); each start session gives one, overlapping, window.
    """
    if horizon == 1:
        return pairs
    ordered = pairs.sort("option", "session")
    run = (pl.col("session") - pl.col("session").shift(1).over("option")).fill_null(0) != 1
    ordered = ordered.with_columns(run.cum_sum().over("option").alias("_run"))
    columns = ["dv_financed", *(f"error_{m}" for m in methods)]
    windows = ordered.with_columns(
        pl.col(c).rolling_sum(horizon).shift(-(horizon - 1)).over(["option", "_run"]).alias(c)
        for c in columns
    )
    return windows.filter(pl.col("dv_financed").is_not_null()).drop("_run")


def gains(frame, methods, reference="error_none"):
    """1 - SSE(method) / SSE(reference) on one sample; NaN without reference risk."""
    reference_sse = frame.select(pl.col(reference).pow(2).sum()).item()
    out = {}
    for method in methods:
        sse = frame.select(pl.col(f"error_{method}").pow(2).sum()).item()
        out[method] = 1.0 - sse / reference_sse if reference_sse > 0 else float("nan")
    return out


def daily_loss_differential(frame, method, benchmark, scale="futures_price"):
    """Per-date mean of (e_method^2 - e_benchmark^2) / scale^2, sorted by date."""
    return (
        frame.group_by("date")
        .agg(
            (
                (pl.col(f"error_{method}").pow(2) - pl.col(f"error_{benchmark}").pow(2))
                / pl.col(scale).pow(2)
            ).mean()
        )
        .sort("date")
        .to_series(1)
        .to_numpy()
    )


def compare(frame, method, benchmark, lags=None):
    """Diebold-Mariano-style test on the daily normalized squared-error differential.

    Negative mean: `method` hedges better. Errors of options on the same date are
    strongly cross-correlated, so the date (not the option) is the unit; the
    Newey-West variance handles serial dependence (and window overlap at H > 1).
    """
    series = daily_loss_differential(frame, method, benchmark)
    if len(series) < 3:
        return {"days": len(series), "mean": float("nan"), "se": float("nan"), "t": float("nan")}
    mean, se, t = newey_west(series, lags)
    return {"days": len(series), "mean": mean, "se": se, "t": t}


def maturity_bucket(days):
    expression = pl.when(days <= MATURITY_EDGES[0]).then(pl.lit(f"<= {MATURITY_EDGES[0]}d"))
    for low, high in zip(MATURITY_EDGES, MATURITY_EDGES[1:]):
        expression = expression.when(days <= high).then(pl.lit(f"{low + 1}-{high}d"))
    return expression.otherwise(pl.lit(f"> {MATURITY_EDGES[-1]}d"))


# ---------------------------------------------------------------- network deltas


def network_deltas(run, data=None, bump=1e-3, threads=2):
    """Price, bumped prices and central-difference delta of a saved network on its test rows.

    Only today's futures price moves, by h = bump * F (bump * the fixed scale for crude
    oil); the return window, volatility, rate, strike and time to expiry stay fixed.
    """
    import torch
    from torch.utils.data import DataLoader

    from .data import (OptionDataset, dataset_info, load_splits, read_sequences, representation,
                       scale_sequences, with_realized_volatility)
    from .train import load_checkpoint, predict, prices

    run = Path(run)
    kind = run_config(run)["models"][0]
    model, scaler, config = load_checkpoint(run / f"{kind}.pt")
    dataset = Path(config["dataset"]) if data is None else Path(data) / Path(config["dataset"]).name
    sequence_frame, sequences = read_sequences(dataset)
    test = load_splits(dataset, {**config, "limits": {**config["limits"], "test": None}})["test"]
    test = with_realized_volatility(
        {"test": test}, sequence_frame, config["rv_lookback"], dataset_info(dataset)["annual_sessions"]
    )["test"]
    tensor = scale_sequences(sequences, scaler)
    torch.set_num_threads(threads)

    def price(frame):
        rows = OptionDataset(frame, tensor, scaler, include_sequences=True,
                             include_pricing=kind != "tft_mlp")
        loader = DataLoader(rows, batch_size=config["batch_size"], shuffle=False)
        return prices(model, predict(model, loader, torch.device("cpu")), frame, scaler)

    form, scale = representation(test)
    h = np.full(test.height, bump * scale) if form == "normal" else bump * test["futures_price"].to_numpy()

    def moved(step):
        return test.with_columns((pl.col("futures_price") + pl.Series(step)).alias("futures_price"))

    base, up, down = price(test), price(moved(h)), price(moved(-h))
    result = test.select("row_id", "date", "futures_price").with_columns(
        pl.Series("h", h),
        pl.Series("prediction", base),
        pl.Series("delta", (up - down) / (2.0 * h)),
    )
    stored = pl.read_parquet(run / f"{kind}.predictions.parquet").select("row_id", pl.col("prediction").alias("stored"))
    gap = result.join(stored, on="row_id")
    gap = (gap["prediction"].cast(pl.Float64) - gap["stored"].cast(pl.Float64)).abs().max()
    return result, float(gap)


def deltas(runs, seed, data, output, commodities=None):
    """Network deltas of every window of a merged result folder, one file per window."""
    output = Path(output)
    for run in sorted(Path(runs).glob(f"trials/*/*/*-s{seed}")):
        commodity, month = run.parent.parent.name, run.parent.name
        if commodities and commodity not in commodities:
            continue
        target = output / f"{commodity}-{month}.parquet"
        if target.exists():
            continue
        frame, gap = network_deltas(run, data)
        if gap > HALF_TICK[commodity]:
            raise ValueError(f"{run}: recomputed prices differ from the stored ones by {gap}")
        output.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(target)
        print(f"{now()[:19]} {commodity} {month}: {frame.height} deltas, price gap {gap:.2g}", flush=True)


# ---------------------------------------------------------------- pairs


def load_panel(dataset):
    """Every settlement of a market dataset, with the inputs the tree deltas need."""
    scan = pl.scan_parquet(Path(dataset) / "samples/*.parquet")
    names = scan.collect_schema().names()
    normal = "representation" in names and (
        scan.select(pl.col("representation").first()).collect().item() == "normal"
    )
    scale = scan.select(pl.col("normalization_scale").first()).collect().item() if normal else 1.0
    frame = scan.select(
        "row_id", "date", "contract_id", "expiry", "is_call", "strike",
        pl.col("option_price").alias("settlement"), "futures_price", "tau", "rate",
        (pl.col("realized_volatility") * scale).alias("sigma_rv"), "volume",
    ).collect()
    calendar = frame.select("date").unique().sort("date").with_row_index("session")
    frame = frame.join(calendar, on="date").with_columns(
        pl.concat_str(
            "contract_id", pl.col("expiry").cast(pl.String), pl.col("is_call").cast(pl.String),
            pl.col("strike").cast(pl.String), separator="|",
        ).alias("option")
    )
    # European implied volatility: the starting value of the IV tree's implied volatility.
    columns = [frame[c].to_numpy() for c in ("settlement", "futures_price", "strike", "tau", "rate", "is_call")]
    sigma_iv, _ = implied(*columns, normal)
    positive = (pl.col("futures_price") > 0) & (pl.col("strike") > 0)
    log_m = (pl.col("futures_price") / pl.col("strike")).log()
    moneyness = pl.when(pl.col("is_call")).then(log_m).otherwise(-log_m)
    frame = frame.with_columns(
        pl.Series("sigma_iv", sigma_iv),
        pl.lit(0.0).alias("delta_none"),
        pl.when(~positive).then(pl.lit("nonpositive"))
        .when(moneyness < -0.25).then(pl.lit("deep_otm_far"))
        .when(moneyness < -0.10).then(pl.lit("deep_otm"))
        .when(moneyness < -0.02).then(pl.lit("otm"))
        .when(moneyness <= 0.02).then(pl.lit("atm"))
        .otherwise(pl.lit("itm"))
        .alias("moneyness"),
        maturity_bucket((pl.col("expiry") - pl.col("date")).dt.total_days()).alias("maturity"),
    )
    return frame, normal


def _tree_chunk(arguments):
    *inputs, normal = arguments
    return tree_price_delta(*inputs, normal=normal)


def tree_deltas(rows, normal, sigma=None):
    inputs = [rows[c].to_numpy() for c in ("futures_price", "strike", "tau", "rate", "sigma_rv", "is_call")]
    if sigma is not None:
        inputs[4] = np.asarray(sigma, float)
    chunks = [(*[x[start : start + TREE_CHUNK] for x in inputs], normal)
              for start in range(0, rows.height, TREE_CHUNK)]
    with ProcessPoolExecutor(TREE_WORKERS) as pool:
        results = list(pool.map(_tree_chunk, chunks))
    return np.concatenate([p for p, _ in results]), np.concatenate([d for _, d in results])


def build(commodity, bundle, market, deltas, output, cache_dir=None):
    """One-session hedging pairs of one market -> <output>/pairs/<commodity>.parquet.

    The hedged rows are the trading bundle's rows (the option-days every model priced);
    the next settlement comes from the full market dataset. A pair is kept when the option
    is quoted at the next session, not after its close date, and every delta is finite
    (the IV tree has no delta where the settlement admits no implied volatility).
    """
    bundle, output = Path(bundle), Path(output)
    rows = pl.read_parquet(bundle / "market.parquet")
    if "mark_only" in rows.columns:
        rows = rows.filter(~pl.col("mark_only"))
    predictions = pl.read_parquet(bundle / "predictions.parquet")
    panel, normal = load_panel(market)
    evaluated = panel.join(rows.select("row_id", "date", "close_date", "multiplier"),
                           on=["row_id", "date"], how="inner")
    if evaluated.height != rows.height:
        raise ValueError(f"{commodity}: bundle rows missing from the market dataset")
    # Tree deltas depend only on the option rows, so their cache can be shared between studies.
    cache = Path(cache_dir or output / "cache") / f"{commodity}-tree-{file_hash(bundle / 'market.parquet')[:16]}.parquet"
    if cache.exists():
        tree = pl.read_parquet(cache)
    else:
        price, delta = tree_deltas(evaluated, normal)
        tree = evaluated.select("row_id").with_columns(pl.Series("tree_price", price), pl.Series("delta_tree_rv", delta))
        cache.parent.mkdir(parents=True, exist_ok=True)
        tree.write_parquet(cache)
    evaluated = evaluated.join(tree, on="row_id", how="left")
    stored = predictions.filter(pl.col("model") == "american_tree_rv").select("row_id", pl.col("prediction").alias("stored"))
    differing = evaluated.join(stored, on="row_id").filter((pl.col("tree_price") - pl.col("stored")).abs() > 1e-6).height
    # The crude oil market dataset keeps the stale Good Friday 2015 futures record, so a few
    # realized volatilities (and tree prices) after it differ from the models' dataset.
    if differing > 5e-4 * evaluated.height:
        raise ValueError(f"{commodity}: {differing} tree prices differ from the bundle")
    cache_iv = cache.with_name(cache.name.replace("-tree-", "-tree-iv-"))
    if cache_iv.exists():
        american = pl.read_parquet(cache_iv)
    else:
        sigma, delta, _ = american_implied_volatility(
            lambda s: tree_deltas(evaluated, normal, s),
            *(evaluated[c].to_numpy() for c in ("settlement", "futures_price", "strike", "tau", "rate", "is_call")),
            evaluated["sigma_iv"].to_numpy(),
            normal=normal,
        )
        american = evaluated.select("row_id").with_columns(pl.Series("sigma_american", sigma), pl.Series("delta_tree_iv", delta))
        american.write_parquet(cache_iv)
    evaluated = evaluated.join(american, on="row_id", how="left")
    networks = []
    for name, root in deltas.items():
        frame = pl.concat([pl.read_parquet(p, columns=["row_id", "prediction", "delta"])
                           for p in sorted(Path(root).glob(f"{commodity}-*.parquet"))])
        evaluated = evaluated.join(frame.rename({"prediction": f"price_{name}", "delta": f"delta_{name}"}),
                                   on="row_id", how="left")
        networks.append(name)
    methods = ["none", *BENCHMARKS, *networks]
    keep = ["option", "session", "date", "settlement", "futures_price", "rate", "is_call", "tau", "strike",
            "volume", "moneyness", "maturity", "close_date", "multiplier", *(f"delta_{m}" for m in methods)]
    pairs = session_pairs(evaluated.select(keep), [f"delta_{m}" for m in methods])
    pairs = pairs.rename({f"error_delta_{m}": f"error_{m}" for m in methods})
    pairs = pairs.filter(pl.col("next_date") <= pl.col("close_date"))
    pairs = pairs.filter(pl.all_horizontal(pl.col(f"delta_{m}").is_finite() for m in methods)).with_columns(
        pl.lit(commodity).alias("commodity"),
        pl.when((pl.col("volume") > 0) & (pl.col("next_volume") > 0)).then(pl.lit("traded_both"))
        .when((pl.col("volume") > 0) | (pl.col("next_volume") > 0)).then(pl.lit("traded_one"))
        .otherwise(pl.lit("traded_neither"))
        .alias("liquidity"),
    )
    (output / "pairs").mkdir(parents=True, exist_ok=True)
    pairs.write_parquet(output / "pairs" / f"{commodity}.parquet")
    print(f"{now()[:19]} {commodity}: {pairs.height} pairs", flush=True)
    return pairs.height


# ---------------------------------------------------------------- report


DAY_EDGES = [15, 31, 61, 91, 181, 366]
DAY_LABELS = ["0-14", "15-30", "31-60", "61-90", "91-180", "181-365", "366+"]


def moneyness_bin():
    """Bins of width 0.05 of x = ln(F/K) (calls) or ln(K/F) (puts); the end bins take the tails.
    Null when the futures price or the strike is not positive."""
    log_ratio = (pl.col("futures_price") / pl.col("strike")).log()
    x = pl.when(pl.col("is_call").cast(pl.Boolean)).then(log_ratio).otherwise(-log_ratio)
    x = pl.when((pl.col("futures_price") > 0) & (pl.col("strike") > 0)).then(x)
    return (((x.clip(-0.40, 0.1999) + 0.40) / 0.05).floor() * 0.05 - 0.375).round(3)


def days_bin():
    return (pl.col("tau") * 365).round().cut(DAY_EDGES, labels=DAY_LABELS, left_closed=True).cast(pl.String)


def methods_of(pairs):
    return [c.removeprefix("error_") for c in pairs.columns if c.startswith("error_")]


def gain_table(frame, methods, by):
    rows = []
    for key, group in frame.group_by(by, maintain_order=True) if by else [((), frame)]:
        row = dict(zip(by, key)) if by else {}
        row["pairs"] = group.height
        row["days"] = group["date"].n_unique()
        row |= gains(group, [m for m in methods if m != "none"])
        rows.append(row)
    return pl.DataFrame(rows).sort(by) if by else pl.DataFrame(rows)


def compare_pooled(windows, method, benchmark, lags):
    """Diebold-Mariano test on the equal-weighted mean over markets of each market's daily
    normalized squared-error differential, so that large markets do not dominate."""
    series = []
    for commodity, frame in windows.items():
        series.append(frame.group_by("date").agg(
            ((pl.col(f"error_{method}").pow(2) - pl.col(f"error_{benchmark}").pow(2))
             / pl.col("futures_price").pow(2)).mean().alias(commodity)
        ))
    joined = series[0]
    for frame in series[1:]:
        joined = joined.join(frame, on="date", how="full", coalesce=True)
    values = joined.sort("date").select(pl.mean_horizontal(pl.exclude("date"))).to_series().to_numpy()
    mean, se, t = newey_west(values, lags)
    return {"days": len(values), "mean": mean, "se": se, "t": t}


def report(root):
    """Gains, tests and gains by group -> <root>/report/*.csv."""
    root = Path(root)
    frames = {p.stem: pl.read_parquet(p) for p in sorted((root / "pairs").glob("*.parquet"))}
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    methods = methods_of(next(iter(frames.values())))
    hedged = [m for m in methods if m != "none"]
    for horizon in HORIZONS:
        windows = {c: cumulative_errors(f, methods, horizon) for c, f in frames.items()}
        by_commodity = pl.concat(
            [gain_table(w, methods, []).with_columns(pl.lit(c).alias("commodity")) for c, w in windows.items()],
            how="diagonal",
        ).select("commodity", "pairs", "days", *hedged)
        equal = by_commodity.select(
            pl.lit("equal-weight mean").alias("commodity"), pl.col("pairs").sum(), pl.col("days").max(),
            *(pl.col(m).mean() for m in hedged),
        )
        pl.concat([by_commodity, equal], how="vertical_relaxed").write_csv(out / f"gains_h{horizon}.csv")
        pl.concat([
            w.select(
                pl.lit(c).alias("commodity"), pl.len().alias("pairs"),
                *((pl.col(f"error_{m}").abs() * pl.col("multiplier")).mean().alias(f"mae_usd_{m}") for m in methods),
            ) for c, w in windows.items()
        ]).write_csv(out / f"error_scales_h{horizon}.csv")
        tests = []
        for method in hedged:
            for benchmark in BENCHMARKS:
                if method == benchmark:
                    continue
                for commodity, frame in windows.items():
                    tests.append({"commodity": commodity, "method": method, "benchmark": benchmark}
                                 | compare(frame, method, benchmark, lags=max(5, horizon)))
                tests.append({"commodity": "pooled", "method": method, "benchmark": benchmark}
                             | compare_pooled(windows, method, benchmark, lags=max(5, horizon)))
        pl.DataFrame(tests).write_csv(out / f"tests_h{horizon}.csv")
    # Daily loss differentials against the RV tree, so that tests on the mean over seeds (and on
    # subsets) can be computed from the reports of several seeds.
    daily = []
    for horizon in HORIZONS:
        for commodity, frame in frames.items():
            window = cumulative_errors(frame, methods, horizon)
            for subset, rows in (("all", window), ("traded_both", window.filter(pl.col("liquidity") == "traded_both"))):
                for method in hedged:
                    if method == "tree_rv":
                        continue
                    daily.append(rows.group_by("date").agg(
                        ((pl.col(f"error_{method}").pow(2) - pl.col("error_tree_rv").pow(2)) / pl.col("futures_price").pow(2))
                        .mean().alias("value")
                    ).with_columns(pl.lit(horizon).alias("horizon"), pl.lit(commodity).alias("commodity"),
                                   pl.lit(subset).alias("subset"), pl.lit(method).alias("method")))
    pl.concat(daily).sort("horizon", "commodity", "subset", "method", "date").write_parquet(out / "daily.parquet")
    pooled = pl.concat(list(frames.values()), how="diagonal_relaxed").with_columns(
        pl.col("date").dt.year().alias("year"),
        moneyness_bin().alias("moneyness_bin"),
        days_bin().alias("days_bin"),
    )
    networks = [m for m in hedged if m not in BENCHMARKS]
    # Mean absolute distance of each delta from the IV tree's, by moneyness group and by liquidity.
    positive = pooled.filter(pl.col("moneyness") != "nonpositive")
    pl.concat([
        positive.group_by("commodity", dim).agg(
            pl.len().alias("pairs"),
            *((pl.col(f"delta_{m}") - pl.col("delta_tree_iv")).abs().mean().alias(f"distance_{m}") for m in ["tree_rv", *networks]),
        ).rename({dim: "group"}).with_columns(pl.lit(dim).alias("dim"))
        for dim in ("moneyness", "liquidity")
    ]).sort("dim", "commodity", "group").write_csv(out / "delta_distance.csv")
    # The three sessions with the largest squared one-session error of each method, and their
    # share of its total (Appendix D: wheat in March 2022).
    largest = []
    for commodity, frame in frames.items():
        for method in hedged:
            daily = frame.group_by("date").agg(pl.col(f"error_{method}").pow(2).sum().alias("squared"))
            top = daily.sort("squared", descending=True).head(3)
            largest.append({"commodity": commodity, "method": method,
                            "share": float(top["squared"].sum() / daily["squared"].sum()),
                            "dates": " ".join(str(d) for d in top["date"].sort())})
    pl.DataFrame(largest).write_csv(out / "largest_sessions.csv")
    for name in ("moneyness_bin", "days_bin"):
        rows = pooled.filter(pl.col("moneyness") != "nonpositive")
        gain_table(rows, methods, ["commodity", name]).write_csv(out / f"gains_by_{name}.csv")
    for name in ("moneyness", "maturity", "liquidity", "year"):
        detailed = gain_table(pooled, methods, ["commodity", name])
        detailed.write_csv(out / f"gains_by_{name}.csv")
        detailed.group_by(name).agg(pl.col("pairs").sum(), *(pl.col(m).mean() for m in hedged)).sort(name).write_csv(
            out / f"gains_by_{name}_mean.csv"
        )
    return pl.read_csv(out / "gains_h1.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("deltas", help="network deltas of every window of one seed")
    make.add_argument("--runs", type=Path, required=True, help="merged result folder")
    make.add_argument("--seed", type=int, required=True)
    make.add_argument("--data", type=Path, help="folder of the training datasets (default: as configured)")
    make.add_argument("--output", type=Path, required=True)
    pairs = commands.add_parser("build", help="hedging pairs of every market")
    pairs.add_argument("--bundles", type=Path, required=True, help="trading bundles <commodity>-<seed>")
    pairs.add_argument("--seed", type=int, required=True)
    pairs.add_argument("--market", type=Path, required=True, help="folder of the matched datasets")
    pairs.add_argument("--deltas", nargs="+", default=[], help="name=folder of network deltas")
    pairs.add_argument("--commodities", nargs="+", default=sorted(MARKET))
    pairs.add_argument("--output", type=Path, required=True)
    pairs.add_argument("--cache", type=Path, help="folder of cached tree deltas (default: <output>/cache)")
    summary = commands.add_parser("report", help="gains and tests of built pairs")
    summary.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "deltas":
        deltas(args.runs, args.seed, args.data, args.output)
    elif args.command == "build":
        networks = dict(item.split("=", 1) for item in args.deltas)
        for commodity in args.commodities:
            build(commodity, args.bundles / f"{commodity}-{args.seed}", args.market / MARKET[commodity],
                  networks, args.output, args.cache)
    else:
        print(report(args.output))


if __name__ == "__main__":
    main()
