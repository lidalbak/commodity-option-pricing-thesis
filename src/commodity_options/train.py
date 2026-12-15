"""Train the networks of one window and price its test month with them and the RV tree.

Usage: python -m commodity_options.train CONFIG.json

A configuration names the dataset, the window (train_start, train_end, validation_end,
test_end), the networks to train ("lstm_mlp", "mlp_rv" or "tft_mlp") and their settings
(see configs/). Each network is trained with Adam on the mean squared pricing error, with
the learning rate multiplied by lr_gamma every epoch, for at most `epochs` epochs; training
stops when the validation loss has not improved for `patience` epochs, and the weights
with the lowest validation loss are kept. Test rows are used only after that choice.

The output folder receives, per network, <model>.pt and <model>.predictions.parquet, the
tree's american_tree_rv.predictions.parquet, all predictions in predictions.parquet, the
training history (training.parquet), timings and run.json.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from pathlib import Path
import random
import shutil
import time

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, SequentialSampler

from .data import (
    OptionDataset,
    TrainingRows,
    dataset_info,
    fit_scaler,
    load_splits,
    prediction_frame,
    read_sequences,
    representation,
    scale_sequences,
    to_price,
    with_realized_volatility,
)
from .io import (
    atomic_json,
    atomic_write,
    canonical_sha256,
    code_revision,
    dataset_fingerprint,
    load_json,
    now,
    write_parquet,
)
from .metrics import metrics
from .lstm_mlp import build_network
from .transformer import CommodityTFT
from .tree import american_futures_tree, american_normal_futures_tree

REQUIRED = {
    "dataset", "output", "models", "seed", "sample_seed", "train_start", "train_end",
    "validation_end", "test_end", "limits", "epochs", "patience", "batch_size",
    "learning_rate", "lr_gamma", "weight_decay", "expected_lookback", "rv_lookback",
    "target_scale", "tree_steps", "device", "threads",
}
NETWORK_KEYS = {"hidden", "lstm_hidden", "lstm_layers", "batch_norm", "batch_norm_momentum", "leaky_slope"}
TFT_KEYS = {"tft_dimensions", "tft_heads", "tft_layers", "tft_dropout"}


def validate(config):
    missing = REQUIRED - config.keys()
    if missing:
        raise ValueError(f"Missing configuration keys: {sorted(missing)}")
    models = set(config["models"])
    if not models or models - {"lstm_mlp", "mlp_rv", "tft_mlp"}:
        raise ValueError("models must be lstm_mlp, mlp_rv or tft_mlp")
    if "tft_mlp" in models:
        if models != {"tft_mlp"} or config["target_scale"] != "train_minmax":
            raise ValueError("The transformer is trained alone, with target_scale train_minmax")
        if TFT_KEYS - config.keys():
            raise ValueError(f"Missing transformer settings: {sorted(TFT_KEYS - config.keys())}")
    else:
        if config["target_scale"] != "quote" or config.get("output_head") != "softplus_max":
            raise ValueError("The LSTM-MLP and MLP-RV use target_scale quote and softplus_max")
        if NETWORK_KEYS - config.keys():
            raise ValueError(f"Missing network settings: {sorted(NETWORK_KEYS - config.keys())}")
    if config.get("training_liquidity") not in (None, "traded_only", "half_weight"):
        raise ValueError("training_liquidity must be null, traded_only or half_weight")
    if not config["train_start"] <= config["train_end"] < config["validation_end"] < config["test_end"]:
        raise ValueError("Window dates must be ordered")
    return config


def build_model(kind, config):
    return CommodityTFT(config) if kind == "tft_mlp" else build_network(kind, config)


def deterministic(config):
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def predict(model, loader, device):
    """Network outputs in target units.

    For the LSTM-MLP, each distinct return window is encoded once and reused for all
    options on that contract and day.
    """
    model.eval()
    dataset = loader.dataset
    values = []
    with torch.no_grad():
        if (
            getattr(model, "lstm", None) is not None
            and isinstance(loader.sampler, SequentialSampler)
            and dataset.sequences is not None
        ):
            ids = np.unique(dataset.sequence_ids)
            encodings = []
            for start in range(0, len(ids), loader.batch_size):
                batch = dataset.sequences[ids[start : start + loader.batch_size]].to(device)
                encodings.append(model.encode(batch).cpu())
            encodings = torch.cat(encodings)
            for start in range(0, len(dataset), loader.batch_size):
                end = start + loader.batch_size
                indices = np.searchsorted(ids, dataset.sequence_ids[start:end])
                static = dataset.static[start:end].to(device)
                pricing = dataset.pricing[start:end].to(device) if dataset.pricing is not None else None
                encoded = encodings[indices].to(device)
                values.append(model.forward_encoded(static, encoded, pricing).cpu().numpy())
            return np.concatenate(values)
        for batch in loader:
            static, sequence = batch[0], batch[1]
            pricing = batch[3].to(device) if len(batch) == 4 else None
            history = sequence.to(device) if sequence.numel() else None
            values.append(model(static.to(device), history, pricing).cpu().numpy())
    return np.concatenate(values)


def prices(model, values, frame, scaler):
    """Quote prices. The transformer's are also floored at the intrinsic value in quote units
    (removing float32 roundoff); the LSTM-MLP's maximum is already part of the network."""
    if model.kind == "tft_mlp":
        return to_price(values, frame, scaler)
    if scaler["target_scale"] != "quote" or not np.isfinite(values).all():
        raise ValueError("Unexpected network output")
    return np.asarray(values)


def tree_predictions(test, steps):
    """The RV tree on the test rows, with the 30-day realized volatility of each row."""
    args = [
        test[name].to_numpy()
        for name in ["futures_price", "strike", "tau", "rate", "realized_volatility", "is_call"]
    ]
    kind, scale = representation(test)
    tree = american_futures_tree
    if kind == "normal":
        args[4] = args[4] * scale
        tree = american_normal_futures_tree
    start = time.perf_counter()
    values = tree(*args, steps=steps)
    timing = {
        "model": "american_tree_rv",
        "training_seconds": 0.0,
        "inference_seconds": time.perf_counter() - start,
        "parameters": 0,
        "best_epoch": None,
    }
    frame = prediction_frame(test).with_columns(
        pl.Series("prediction", values), pl.lit("american_tree_rv").alias("model")
    )
    return frame, timing


def train_network(kind, config, splits, scaler, sequences, device, logs):
    """Train one network; return its best weights, epoch, validation loss and training time."""
    seed = config["seed"]
    include_pricing = kind != "tft_mlp"
    datasets = {
        name: OptionDataset(
            frame,
            sequences,
            scaler,
            include_sequences=kind in {"lstm_mlp", "tft_mlp"},
            include_pricing=include_pricing,
        )
        for name, frame in splits.items()
    }
    validation_loader = DataLoader(
        datasets["validation"], batch_size=config["batch_size"], shuffle=False
    )
    torch.manual_seed(seed)
    model = build_model(kind, config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    rows = TrainingRows(datasets["train"], splits["train"], config.get("training_liquidity"))
    loader = DataLoader(
        rows,
        batch_size=config["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    weighted = rows.weights is not None
    best_loss, best_epoch, best, stale = float("inf"), 0, None, 0
    start = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        if stale >= config["patience"]:
            break
        model.train()
        learning_rate = config["learning_rate"] * config["lr_gamma"] ** (epoch - 1)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        total = 0.0
        for batch in loader:
            weight = batch[-1].to(device) if weighted else None
            static, sequence, target = batch[:3]
            pricing = batch[3].to(device) if include_pricing else None
            optimizer.zero_grad(set_to_none=True)
            history = sequence.to(device) if sequence.numel() else None
            error = model(static.to(device), history, pricing) - target.to(device)
            loss = error.square().mean() if weight is None else (error.square() * weight).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            if config.get("gradient_clip") is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"])
            optimizer.step()
            total += error.detach().square().mean().item() * len(target)
        validation = predict(model, validation_loader, device)
        validation_loss = float(np.mean((validation - datasets["validation"].target.numpy()) ** 2))
        if not np.isfinite(validation_loss):
            raise FloatingPointError("Non-finite validation loss")
        quote = prices(model, validation, splits["validation"], scaler)
        validation_mae = float(np.mean(np.abs(quote - splits["validation"]["option_price"].to_numpy())))
        logs.append(
            {
                "model": kind,
                "epoch": epoch,
                "train_mse": total / len(datasets["train"]),
                "validation_mse": validation_loss,
                "validation_mae": validation_mae,
                "learning_rate": learning_rate,
            }
        )
        print(kind, epoch, "validation MSE", validation_loss, flush=True)
        if validation_loss < best_loss:
            best_loss, stale, best_epoch = validation_loss, 0, epoch
            best = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
    return {
        "weights": best,
        "epoch": best_epoch,
        "validation_loss": best_loss,
        "training_seconds": time.perf_counter() - start,
    }


def save_checkpoint(path, kind, config, scaler, weights, selection):
    record = {
        "format": "commodity-options-v1",
        "kind": kind,
        "config": config,
        "scaler": scaler,
        "state_dict": weights,
        "selection": selection,
    }
    atomic_write(path, lambda stream: torch.save(record, stream))


def load_checkpoint(path):
    """Load a trained network and its scaler (also reads the checkpoints of the thesis runs)."""
    record = torch.load(path, map_location="cpu", weights_only=True)
    config, scaler = record["config"], dict(record["scaler"])
    if record.get("format") != "commodity-options-v1":
        # Checkpoints written by the original thesis code keep the same weights and scaler
        # values; only the representation fields are nested differently.
        contract = scaler.pop("data_contract")
        scaler["representation"] = contract["representation"]
        scaler["normalization_scale"] = contract["normalization_scale"]
        scaler.setdefault("target_scale", config.get("target_scale", "quote"))
    model = build_model(record["kind"], config)
    model.load_state_dict(record["state_dict"])
    model.eval()
    return model, scaler, config


def prepare(config):
    """Rows of the three splits, the fitted scaler and the scaled return windows."""
    sequence_frame, sequences = read_sequences(config["dataset"])
    if sequences.shape[1] != config["expected_lookback"]:
        raise ValueError("The dataset's return windows differ from expected_lookback")
    info = dataset_info(config["dataset"])
    splits = load_splits(config["dataset"], config)
    splits = with_realized_volatility(
        splits, sequence_frame, config["rv_lookback"], info["annual_sessions"]
    )
    scaler = fit_scaler(splits["train"], sequences, config["target_scale"])
    scaler.update(
        expected_lookback=config["expected_lookback"],
        rv_lookback=config["rv_lookback"],
        annual_sessions=info["annual_sessions"],
    )
    return splits, scaler, scale_sequences(sequences, scaler)


def run(config):
    """Train every network of the configuration and write the output folder."""
    config = validate(dict(config))
    out = Path(config["output"])
    if (out / "run.json").exists() and load_json(out / "run.json")["status"] == "complete":
        raise FileExistsError(f"{out} is already complete")
    if out.exists():
        shutil.rmtree(out)  # an interrupted run is started again from scratch
    if config["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    splits, scaler, sequences = prepare(config)
    out.mkdir(parents=True)
    receipt = {
        "status": "running",
        "created_at": now(),
        "config": config,
        "config_sha256": canonical_sha256(config),
        "dataset_fingerprint": dataset_fingerprint(config["dataset"]),
        **code_revision(),
    }
    atomic_json(out / "run.json", receipt)
    deterministic(config)
    device = torch.device(config["device"])
    write_parquet(out / "scalers.parquet", pl.DataFrame([scaler]))
    logs, timings, predictions, selection = [], [], [], {}
    trained = {
        kind: train_network(kind, config, splits, scaler, sequences, device, logs)
        for kind in config["models"]
    }
    test = splits["test"]
    for kind, result in trained.items():
        model = build_model(kind, config).to(device)
        model.load_state_dict(result["weights"])
        selection[kind] = {"epoch": result["epoch"], "validation_loss": result["validation_loss"]}
        save_checkpoint(out / f"{kind}.pt", kind, config, scaler, result["weights"], selection[kind])
        dataset = OptionDataset(
            test,
            sequences,
            scaler,
            include_sequences=kind in {"lstm_mlp", "tft_mlp"},
            include_pricing=kind != "tft_mlp",
        )
        start = time.perf_counter()
        loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=False)
        values = prices(model, predict(model, loader, device), test, scaler)
        timings.append(
            {
                "model": kind,
                "training_seconds": result["training_seconds"],
                "inference_seconds": time.perf_counter() - start,
                "parameters": sum(p.numel() for p in model.parameters()),
                "best_epoch": result["epoch"],
            }
        )
        frame = prediction_frame(test).with_columns(
            pl.Series("prediction", values), pl.lit(kind).alias("model")
        )
        write_parquet(out / f"{kind}.predictions.parquet", frame)
        predictions.append(frame)
    tree, timing = tree_predictions(test, config["tree_steps"])
    write_parquet(out / "american_tree_rv.predictions.parquet", tree)
    predictions.append(tree)
    timings.append(timing)
    combined = pl.concat(predictions, how="vertical_relaxed")
    if not combined["prediction"].is_finite().all():
        raise FloatingPointError("Non-finite predictions")
    write_parquet(out / "predictions.parquet", combined)
    write_parquet(out / "metrics.parquet", metrics(combined))
    write_parquet(out / "training.parquet", pl.DataFrame(logs))
    write_parquet(out / "timings.parquet", pl.DataFrame(timings))
    receipt.update(status="complete", finished_at=now(), checkpoint_selection=selection)
    atomic_json(out / "run.json", receipt)
    print(pl.read_parquet(out / "metrics.parquet"), flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, help="override the configured output folder")
    parser.add_argument("--device", choices=["cpu", "cuda"], help="override the configured device")
    args = parser.parse_args()
    config = load_json(args.config)
    if args.output:
        config["output"] = str(args.output)
    if args.device:
        config["device"] = args.device
    run(config)


if __name__ == "__main__":
    main()
