"""Read a prepared dataset, split it by date, scale it on training rows only and build tensors.

A dataset folder (see preprocess/ and commodity_options.history) holds
  samples/*.parquet  one row per option and day: price, futures price, strike, time to expiry,
                     rate, call flag, 30-day realized volatility, volume, sequence_id;
  sequences.parquet  one window of strictly earlier futures returns per contract and day;
  run.parquet        how the dataset was built (annual sessions, lookback, representation).

Crude oil uses the "normal" representation: prices can be negative, returns are price changes
divided by a fixed scale of 100 and its tree is the additive (normal) tree.
"""

from datetime import date
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset

# Volume above zero on the day: the option traded.
TRADED = pl.col("volume").cast(pl.Float64).fill_nan(0.0).fill_null(0.0) > 0
STATIC = ["futures_price", "strike", "tau", "rate", "is_call", "realized_volatility"]


def dataset_info(path):
    """Representation, scale and annual sessions recorded when the dataset was built."""
    run = pl.read_parquet(Path(path) / "run.parquet").row(0, named=True)
    config = json.loads(run["config_json"]) if run.get("config_json") else {}
    representation = run.get("representation") or "lognormal"
    return {
        "representation": representation,
        "normalization_scale": run.get("normalization_scale") if representation == "normal" else None,
        "annual_sessions": float(config["annual_sessions"]),
    }


def representation(frame):
    """("lognormal", None) or ("normal", scale) from the sample columns."""
    if "representation" not in frame.columns or frame["representation"][0] == "lognormal":
        return "lognormal", None
    return "normal", float(frame["normalization_scale"][0])


def denominator(frame):
    """Price scale of each row: the futures price, or the fixed scale for normal markets."""
    kind, _ = representation(frame)
    column = "normalization_scale" if kind == "normal" else "futures_price"
    return frame[column].cast(pl.Float64).to_numpy()


def intrinsic_values(frame):
    """Immediate-exercise value in quote units."""
    sign = np.where(frame["is_call"].to_numpy(), 1.0, -1.0)
    return np.maximum(sign * (frame["futures_price"].to_numpy() - frame["strike"].to_numpy()), 0.0)


def read_sequences(path):
    """Return the sequence table, sorted by sequence_id, and its returns as a float32 array."""
    frame = pl.read_parquet(Path(path) / "sequences.parquet").sort("sequence_id")
    if frame["sequence_id"].to_list() != list(range(frame.height)):
        raise ValueError("Sequence IDs must be contiguous")
    if not (frame["last_price_date"] < frame["date"]).all():
        raise ValueError("A return window uses information from the valuation date or later")
    values = np.asarray(frame["returns"].to_list(), dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Return windows must be finite and of equal length")
    return frame, values


def load_splits(path, config):
    """Training, validation and test rows of one window.

    Training rows are optionally restricted to traded options (training_liquidity
    "traded_only") and capped at limits["train"] rows by a seeded hash of row_id.
    Validation and test rows are never filtered.
    """
    train_start = date.fromisoformat(config["train_start"])
    train_end = date.fromisoformat(config["train_end"])
    validation_end = date.fromisoformat(config["validation_end"])
    test_end = date.fromisoformat(config["test_end"])
    scan = pl.scan_parquet(str(Path(path) / "samples/*.parquet")).filter(
        (pl.col("date") >= train_start) & (pl.col("date") <= test_end)
    )
    predicates = {
        "train": pl.col("date") <= train_end,
        "validation": (pl.col("date") > train_end) & (pl.col("date") <= validation_end),
        "test": pl.col("date") > validation_end,
    }
    splits = {}
    for name, predicate in predicates.items():
        selected = scan.filter(predicate)
        if name == "train" and config.get("training_liquidity") == "traded_only":
            selected = selected.filter(TRADED)
        limit = config["limits"].get(name)
        if limit is not None:
            selected = selected.sort(pl.col("row_id").hash(seed=config["sample_seed"])).head(limit)
        frame = selected.sort("date", "row_id").collect()
        if frame.is_empty():
            raise ValueError(f"Empty {name} split")
        splits[name] = frame
    return splits


def with_realized_volatility(splits, sequences, length, annual_sessions):
    """Replace the stored volatility by the volatility of the last `length` returns."""
    histories = np.asarray(sequences["returns"].to_list(), dtype=np.float64)
    volatility = histories[:, -length:].std(axis=1, ddof=1) * np.sqrt(annual_sessions)
    return {
        name: frame.with_columns(
            pl.Series("realized_volatility", volatility[frame["sequence_id"].to_numpy()])
        )
        for name, frame in splits.items()
    }


def raw_features(frame):
    return frame.select(*STATIC[:4], pl.col("is_call").cast(pl.Float64), STATIC[5]).to_numpy()


def fit_scaler(train, sequences, target_scale):
    """Min-max scaling fitted on training rows and the return windows they use."""
    x = raw_features(train)
    history = sequences[train["sequence_id"].unique().to_numpy()]
    kind, scale = representation(train)
    scaler = {
        "representation": kind,
        "normalization_scale": scale,
        "static_mean": x.min(axis=0).tolist(),
        "static_std": np.maximum(np.ptp(x, axis=0), 1e-8).tolist(),
        "sequence_mean": float(history.min()),
        "sequence_std": max(float(np.ptp(history)), 1e-8),
        "target_scale": target_scale,
    }
    if target_scale == "train_minmax":
        targets = train["option_price"].to_numpy()
        scaler.update(
            target_min=float(targets.min()), target_range=max(float(np.ptp(targets)), 1e-8)
        )
    elif target_scale != "quote":
        raise ValueError("target_scale must be quote or train_minmax")
    return scaler


def scale_sequences(sequences, scaler):
    scaled = (sequences - scaler["sequence_mean"]) / scaler["sequence_std"]
    return torch.from_numpy(scaled[..., None].astype(np.float32))


def to_price(values, frame, scaler):
    """Network output to quote units, never below the intrinsic value."""
    values = np.asarray(values)
    if scaler["target_scale"] == "train_minmax":
        values = values * scaler["target_range"] + scaler["target_min"]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite prices")
    return np.maximum(values, intrinsic_values(frame))


class OptionDataset(Dataset):
    """Scaled static inputs (plus the intrinsic value), return windows, targets and pricing inputs.

    The last static column is the intrinsic value in target units; the transformer adds it
    to its output. The pricing tensor holds raw F, K, tau, r, call flag and price scale for
    the LSTM-MLP's intrinsic maximum.
    """

    def __init__(self, frame, sequences, scaler, *, include_sequences, include_pricing):
        x = (raw_features(frame) - np.asarray(scaler["static_mean"])) / np.asarray(
            scaler["static_std"]
        )
        intrinsic = intrinsic_values(frame)
        target = frame["option_price"].to_numpy()
        if scaler["target_scale"] == "train_minmax":
            offset, divisor = scaler["target_min"], scaler["target_range"]
            intrinsic = (intrinsic - offset) / divisor
            target = (target - offset) / divisor
        self.static = torch.from_numpy(np.column_stack([x, intrinsic]).astype(np.float32))
        self.target = torch.from_numpy(target.astype(np.float32))
        self.sequence_ids = frame["sequence_id"].to_numpy()
        self.sequences = sequences if include_sequences else None
        self.empty_sequence = torch.empty(0, dtype=torch.float32)
        self.pricing = None
        if include_pricing:
            self.pricing = torch.from_numpy(
                np.column_stack([raw_features(frame)[:, :5], denominator(frame)]).astype(np.float64)
            )
        if not torch.isfinite(self.static).all() or not torch.isfinite(self.target).all():
            raise ValueError("Non-finite model data")

    def __len__(self):
        return len(self.target)

    def __getitem__(self, index):
        sequence = (
            self.empty_sequence
            if self.sequences is None
            else self.sequences[self.sequence_ids[index]]
        )
        row = self.static[index], sequence, self.target[index]
        return (*row, self.pricing[index]) if self.pricing is not None else row


class TrainingRows(Dataset):
    """Training rows with a loss weight.

    training_liquidity "half_weight" gives traded rows (volume above zero) exactly half of the
    total weight, with weights of mean one; otherwise every weight is one.
    """

    def __init__(self, dataset, frame, liquidity=None):
        self.dataset = dataset
        if liquidity == "half_weight":
            traded = frame.select(TRADED).to_series().to_numpy()
            share = traded.mean()
            if not 0 < share < 1:
                raise ValueError("half_weight needs both traded and untraded training rows")
            weights = np.where(traded, 0.5 / share, 0.5 / (1 - share))
            self.weights = torch.from_numpy(weights.astype(np.float32))
        else:
            self.weights = None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        row = self.dataset[index]
        return row if self.weights is None else (*row, self.weights[index])


def prediction_frame(frame):
    """Row identity columns stored with every model's test predictions."""
    extra = [c for c in ("source_file_id", "representation", "normalization_scale") if c in frame.columns]
    return frame.select(
        "row_id",
        "date",
        "contract_id",
        "is_call",
        "tau",
        "strike",
        "futures_price",
        pl.col("option_price").alias("target"),
        *extra,
    )
