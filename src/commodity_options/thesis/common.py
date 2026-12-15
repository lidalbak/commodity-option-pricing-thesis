"""Shared constants and helpers of the thesis tables."""

from pathlib import Path

import numpy as np
import polars as pl

from ..metrics import newey_west
from ..trading import run_config

COMMODITIES = ["copper", "corn", "crudeoil", "gold", "leanhogs", "wheat"]
NAMES = {"copper": "Copper", "corn": "Corn", "crudeoil": "Crude oil", "gold": "Gold",
         "leanhogs": "Lean hogs", "wheat": "Wheat"}
MAIN_SEEDS = (17, 29, 43)
EXTRA_SEEDS = (53, 61, 71, 79, 89, 97)
# Networks of each study folder.
STUDY_MODELS = {
    "lstm-main": "lstm_mlp",
    "mlp-rv": "mlp_rv",
    "tft-main": "tft_mlp",
    "lstm-seeds": "lstm_mlp",
    "lstm-per-commodity": "lstm_mlp",
    "lstm-traded-only": "lstm_mlp",
    "lstm-weighted": "lstm_mlp",
}


def t_stat(values, lags):
    return float(newey_west(np.asarray(values, float), lags)[2])


def runs(study, commodity, seed):
    """{month: run folder} of one study, market and seed."""
    found = {}
    for run in sorted(Path(study).glob(f"trials/{commodity}/*/*-s{seed}")):
        found[run.parent.name] = run
    return found


def seeds_of(study):
    return sorted({int(p.name.rsplit("-s", 1)[1]) for p in Path(study).glob("trials/*/*/*-s*")})


def signed_moneyness():
    """x = ln(F/K) for calls and ln(K/F) for puts; null when the futures price or the strike is
    not positive (crude oil strikes at or below zero), where it is undefined."""
    log_ratio = (pl.col("futures_price") / pl.col("strike")).log()
    x = pl.when(pl.col("is_call").cast(pl.Boolean)).then(log_ratio).otherwise(-log_ratio)
    return pl.when((pl.col("futures_price") > 0) & (pl.col("strike") > 0)).then(x)


def moneyness_group(x):
    """The option groups of Table results-where; null where the moneyness is undefined."""
    return (pl.when(x.is_null()).then(pl.lit(None, dtype=pl.String))
            .when(x < -0.25).then(pl.lit("deep_otm_far")).when(x < -0.10).then(pl.lit("deep_otm"))
            .when(x < -0.02).then(pl.lit("otm")).when(x <= 0.02).then(pl.lit("atm")).otherwise(pl.lit("itm")))


def write(frame, output, name):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frame.write_csv(output / f"{name}.csv", float_precision=6)
    return frame


__all__ = ["COMMODITIES", "NAMES", "MAIN_SEEDS", "EXTRA_SEEDS", "STUDY_MODELS", "t_stat", "runs",
           "seeds_of", "signed_moneyness", "moneyness_group", "write", "run_config"]
