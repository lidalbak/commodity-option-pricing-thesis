"""Train both networks and the transformer for two epochs on the synthetic dataset (CPU)."""

import polars as pl
import pytest

from commodity_options.train import load_checkpoint, run

BASE = {"sample_seed": 17, "seed": 17, "train_start": "2011-12-01", "train_end": "2014-11-30",
        "validation_end": "2014-12-31", "test_end": "2015-01-31", "limits": {"train": None, "validation": None, "test": None},
        "epochs": 2, "patience": 20, "batch_size": 256, "learning_rate": 0.003, "lr_gamma": 0.91, "weight_decay": 0.0,
        "expected_lookback": 10, "rv_lookback": 5, "tree_steps": 32, "device": "cpu", "threads": 1, "gradient_clip": None}


@pytest.mark.parametrize("models,extra", [
    (["lstm_mlp", "mlp_rv"], {"target_scale": "quote", "output_head": "softplus_max", "hidden": [16, 16], "lstm_hidden": 4,
                              "lstm_layers": 1, "batch_norm": True, "batch_norm_momentum": 0.5, "leaky_slope": 0.05,
                              "training_liquidity": "half_weight"}),
    (["tft_mlp"], {"target_scale": "train_minmax", "tft_dimensions": 8, "tft_heads": 2, "tft_layers": 1, "tft_dropout": 0.1}),
])
def test_training_run(dataset, tmp_path, models, extra):
    out = run({**BASE, **extra, "models": models, "dataset": str(dataset), "output": str(tmp_path / "run")})
    predictions = pl.read_parquet(out / "predictions.parquet")
    assert set(predictions["model"]) == {*models, "american_tree_rv"}
    assert predictions["prediction"].is_finite().all()
    for model in models:
        network, scaler, config = load_checkpoint(out / f"{model}.pt")
        assert config["models"] == models
    assert pl.read_parquet(out / "training.parquet").height == 2 * len(models)
