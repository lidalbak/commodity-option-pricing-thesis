import numpy as np

from commodity_options.baw import barone_adesi_whaley_futures as baw
from commodity_options.option_math import black_76
from commodity_options.tree import american_futures_tree


def test_baw_close_to_tree_and_equal_to_black_76_without_rate():
    f = np.array([80.0, 95.0, 100.0, 105.0, 120.0])
    for call in (True, False):
        tree = american_futures_tree(f, 100.0, 0.5, 0.03, 0.3, call, steps=512)
        approximation = baw(f, 100.0, 0.5, 0.03, 0.3, call)
        assert np.abs(approximation - tree).max() < 0.02
        european, _ = black_76(f, np.full(5, 100.0), np.full(5, 0.5), np.zeros(5), np.full(5, 0.3), np.full(5, call))
        assert np.allclose(baw(f, 100.0, 0.5, 0.0, 0.3, call), european)


def test_baw_exercise_region_is_intrinsic():
    assert np.array_equal(baw([150.0, 50.0], 100.0, 1.0, 0.02, 1e-6, [1, 0]), [50.0, 50.0])
