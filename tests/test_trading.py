from datetime import date, timedelta

import polars as pl

from commodity_options.trading import TradingConfig, simulate


def test_threshold_strategy_buys_underpriced_option():
    days = [date(2020, 1, 1) + timedelta(i) for i in range(5)]
    market = pl.DataFrame({
        "row_id": list(range(5)), "date": days, "option_id": ["X"] * 5,
        "expiry": [date(2020, 3, 1)] * 5, "close_date": [date(2020, 2, 20)] * 5,
        "multiplier": [100.0] * 5, "rate": [0.0] * 5, "settlement": [10.0, 10.5, 11.0, 12.0, 12.0],
    })
    predictions = pl.DataFrame({"model": ["m"] * 5, "row_id": list(range(5)), "date": days,
                                "prediction": [13.0] * 5, "trained_through": [date(2019, 12, 31)] * 5})
    result = simulate(predictions, market, TradingConfig(proxy_half_spread_bps=0.0, fee_rate=0.0))
    trades = result["trades"]
    assert trades["reason"].to_list() == ["entry", "horizon_close"]
    assert trades["quantity"][0] > 0
    # Bought at 10 and closed at 12 on the last day: equity rises.
    assert result["metrics"]["total_return"][0] > 0
