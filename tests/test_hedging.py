from datetime import date, timedelta

import polars as pl

from commodity_options.hedging import gains, session_pairs


def test_perfect_delta_removes_all_risk():
    days = [date(2020, 1, 1) + timedelta(i) for i in range(4)]
    futures = [100.0, 102.0, 99.0, 101.0]
    panel = pl.DataFrame({
        "option": ["X"] * 4, "session": [0, 1, 2, 3], "date": days, "futures_price": futures, "rate": [0.0] * 4,
        # An option that moves one for one with the futures price.
        "settlement": [f - 90.0 for f in futures], "delta_none": [0.0] * 4, "delta_one": [1.0] * 4,
    })
    pairs = session_pairs(panel, ["delta_none", "delta_one"]).rename(
        {"error_delta_none": "error_none", "error_delta_one": "error_one"})
    assert pairs.height == 3
    assert gains(pairs, ["one"])["one"] == 1.0
