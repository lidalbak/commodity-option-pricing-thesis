import json
from datetime import date
from pathlib import Path

from commodity_options.plans import (lstm_candidates, sensitivity_variants, evaluation_months, tft_candidates,
                                     window)

CHOSEN = json.loads((Path(__file__).resolve().parents[1] / "configs" / "chosen.json").read_text())


def test_windows():
    months = evaluation_months()
    assert len(months) == 91 and months[0] == date(2015, 1, 1) and months[-1] == date(2022, 7, 1)
    assert window(date(2015, 1, 1)) == {"train_start": "2011-12-01", "train_end": "2014-11-30",
                                        "validation_end": "2014-12-31", "test_end": "2015-01-31"}


def test_search_candidates_are_the_thesis_draws():
    lstm = {c["id"]: c for c in lstm_candidates()}
    assert len(lstm) == 150 and lstm["c000"]["learning_rate"] == 0.057
    assert lstm["c001"] == {"id": "c001", "learning_rate": 0.000356, "lr_gamma": 0.95, "batch_size": 4096, "lstm_hidden": 64,
                            "lstm_layers": 2, "dense_width": 400, "dense_depth": 4, "weight_decay": 1e-06,
                            "leaky_slope": 0.01, "batch_norm_momentum": 0.9, "lookback": 30}
    assert lstm["c129"] == CHOSEN["lstm_mlp"]
    for settings in CHOSEN["per_commodity"].values():
        assert lstm[settings["id"]] == settings
    tft = {c["id"]: c for c in tft_candidates()}
    assert tft["c001"]["learning_rate"] == 0.002892 and tft["c001"]["batch_size"] == 256 and tft["c001"]["lookback"] == 60
    assert tft["c146"] == CHOSEN["tft_mlp"]


def test_sensitivity_variants():
    variants = sensitivity_variants(CHOSEN["lstm_mlp"])
    assert len(variants) == 18
    assert variants["learning-rate-0.00059"] == {"learning_rate": 0.00059}
    assert variants["dense-depth-1"] == {"dense_depth": 1} and variants["lstm-units-4"] == {"lstm_hidden": 4}
