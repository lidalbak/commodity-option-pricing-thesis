"""A small synthetic dataset in the layout of the real ones, for the smoke tests."""

from datetime import date, timedelta
import json

import numpy as np
import polars as pl
import pytest


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    """Two futures contracts, daily options on 2011-11-01 to 2015-02-27, 10-return windows."""
    root = tmp_path_factory.mktemp("data") / "toy-10"
    (root / "samples").mkdir(parents=True)
    rng = np.random.default_rng(0)
    days = [d for d in (date(2011, 9, 1) + timedelta(i) for i in range(1300)) if d.weekday() < 5]
    rows, sequences = [], []
    for contract, start in (("TOY:A", 50.0), ("TOY:B", 60.0)):
        prices = start * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
        for i in range(10, len(days)):
            if days[i] < date(2011, 11, 1) or days[i] > date(2015, 2, 27):
                continue
            returns = np.diff(np.log(prices[i - 11 : i]))
            sequence = len(sequences)
            sequences.append({"sequence_id": sequence, "date": days[i], "contract_id": contract,
                              "last_price_date": days[i - 1], "returns": returns.tolist()})
            volatility = float(returns.std(ddof=1) * np.sqrt(252))
            for strike in (0.9, 1.0, 1.1):
                for call in (True, False):
                    f, k, tau = prices[i], prices[i] * strike, 0.25
                    intrinsic = max(f - k, 0.0) if call else max(k - f, 0.0)
                    rows.append({"row_id": len(rows), "date": days[i], "contract_id": contract, "is_call": call,
                                 "tau": tau, "strike": k, "futures_price": f,
                                 "option_price": intrinsic + 0.4 * f * volatility * np.sqrt(tau) * np.exp(-((f - k) / f) ** 2 * 20),
                                 "rate": 0.01, "rate_date": days[i - 1], "sequence_id": sequence,
                                 "realized_volatility": volatility, "volume": float(rng.integers(0, 3))})
    pl.DataFrame(rows).write_parquet(root / "samples" / "part-0.parquet")
    pl.DataFrame(sequences).with_columns(pl.col("sequence_id").cast(pl.UInt32)).write_parquet(root / "sequences.parquet")
    pl.DataFrame([{"config_json": json.dumps({"annual_sessions": 252.0, "lookback": 10}), "provisional": True}]).write_parquet(root / "run.parquet")
    return root
