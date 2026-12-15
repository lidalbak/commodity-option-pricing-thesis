"""Black-76 and Bachelier prices and futures deltas, and implied volatility by bisection.

Used by the hedging evaluation (the IV tree's volatility) and the trading analysis.
"""

import math

import numpy as np
from scipy.special import ndtr


def black_76(futures, strike, tau, rate, sigma, call):
    """Discounted Black-76 price and futures delta."""
    scale = sigma * np.sqrt(tau)
    d1 = (np.log(futures / strike) + scale**2 / 2) / scale
    d2 = d1 - scale
    discount = np.exp(-rate * tau)
    calls = discount * (futures * ndtr(d1) - strike * ndtr(d2))
    puts = discount * (strike * ndtr(-d2) - futures * ndtr(-d1))
    return np.where(call, calls, puts), np.where(call, discount * ndtr(d1), -discount * ndtr(-d1))


def bachelier(futures, strike, tau, rate, sigma, call):
    """Discounted Bachelier (normal) price and futures delta; sigma in price units."""
    scale = sigma * np.sqrt(tau)
    d = (futures - strike) / scale
    density = np.exp(-(d**2) / 2) / math.sqrt(2 * math.pi)
    discount = np.exp(-rate * tau)
    calls = discount * ((futures - strike) * ndtr(d) + scale * density)
    puts = discount * ((strike - futures) * ndtr(-d) + scale * density)
    return np.where(call, calls, puts), np.where(call, discount * ndtr(d), -discount * ndtr(-d))


def implied(price, futures, strike, tau, rate, call, normal):
    """Bisection implied volatility and its delta; NaN where no volatility fits."""
    price, futures, strike, tau, rate = (
        np.asarray(x, dtype=float) for x in (price, futures, strike, tau, rate)
    )
    call = np.asarray(call, dtype=bool)
    model = bachelier if normal else black_76
    low = np.full(price.shape, 1e-6 if normal else 1e-4)
    high = np.full(price.shape, 10 * np.maximum(np.abs(futures), 1.0) if normal else 5.0)
    usable = (tau > 0) & (normal | ((futures > 0) & (strike > 0)))
    with np.errstate(all="ignore"):
        bounds = [model(futures, strike, tau, rate, edge, call)[0] for edge in (low, high)]
        usable &= (price > bounds[0]) & (price < bounds[1])
        for _ in range(100):
            middle = (low + high) / 2
            above = model(futures, strike, tau, rate, middle, call)[0] > price
            high, low = np.where(above, middle, high), np.where(above, low, middle)
        sigma = np.where(usable, (low + high) / 2, np.nan)
        delta = np.where(usable, model(futures, strike, tau, rate, sigma, call)[1], np.nan)
    return sigma, delta
