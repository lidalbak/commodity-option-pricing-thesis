import numpy as np

from commodity_options.hedging import tree_price_delta
from commodity_options.option_math import black_76, implied
from commodity_options.tree import american_futures_tree, american_normal_futures_tree


def test_tree_matches_black_76_without_early_exercise():
    # With a zero rate an American option on a futures contract is never exercised early.
    price = american_futures_tree(100.0, 100.0, 1.0, 0.0, 0.2, True, steps=512)
    european, _ = black_76(np.array(100.0), np.array(100.0), np.array(1.0), np.array(0.0), np.array(0.2), np.array(True))
    assert abs(price - float(european)) < 0.01


def test_tree_bounds_and_early_exercise():
    f, k, t, r, s = np.array([90.0, 110.0]), np.array([100.0, 100.0]), 0.5, 0.05, 0.3
    for call in (True, False):
        price = american_futures_tree(f, k, t, r, s, call)
        european, _ = black_76(f, k, np.full(2, t), np.full(2, r), np.full(2, s), np.full(2, call))
        intrinsic = np.maximum((f - k) if call else (k - f), 0)
        assert (price >= european - 1e-9).all() and (price >= intrinsic).all()


def test_normal_tree_is_symmetric():
    call = american_normal_futures_tree(0.0, 0.0, 1.0, 0.0, 10.0, True)
    put = american_normal_futures_tree(0.0, 0.0, 1.0, 0.0, 10.0, False)
    assert abs(call - put) < 1e-12 and abs(call - 10.0 / np.sqrt(2 * np.pi)) < 0.05


def test_tree_delta_and_implied_volatility():
    price, delta = tree_price_delta(np.array([100.0]), np.array([100.0]), np.array([0.5]), np.array([0.02]),
                                    np.array([0.25]), np.array([True]))
    assert abs(price[0] - american_futures_tree(100.0, 100.0, 0.5, 0.02, 0.25, True)) < 1e-12
    assert 0.4 < delta[0] < 0.6
    european, _ = black_76(np.array([100.0]), np.array([100.0]), np.array([0.5]), np.array([0.02]), np.array([0.25]), np.array([True]))
    sigma, _ = implied(european, np.array([100.0]), np.array([100.0]), np.array([0.5]), np.array([0.02]), np.array([True]), False)
    assert abs(sigma[0] - 0.25) < 1e-6
