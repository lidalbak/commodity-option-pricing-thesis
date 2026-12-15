"""Pricing errors and the Newey-West t statistic used throughout the thesis."""

import math

import numpy as np
import polars as pl


def metrics(predictions, groups=("model",)):
    """Rows, dates, MAE and RMSE in quote units per group."""
    error = pl.col("prediction").cast(pl.Float64) - pl.col("target").cast(pl.Float64)
    return (
        predictions.group_by(list(groups))
        .agg(
            pl.len().alias("rows"),
            pl.col("date").n_unique().alias("dates"),
            error.abs().mean().alias("mae"),
            error.pow(2).mean().sqrt().alias("rmse"),
        )
        .sort(list(groups))
    )


def newey_west(values, lags=None):
    """Mean, Newey-West (Bartlett) standard error and t statistic of a series.

    Without `lags`, the lag length is floor(4 (n / 100)^(2/9)).
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    lags = math.floor(4 * (n / 100) ** (2 / 9)) if lags is None else lags
    centred = values - values.mean()
    variance = centred @ centred / n
    for lag in range(1, min(lags, n - 1) + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (centred[lag:] @ centred[:-lag]) / n
    error = math.sqrt(max(variance, 0.0) / n)
    return values.mean(), error, values.mean() / error if error > 0 else float("nan")
