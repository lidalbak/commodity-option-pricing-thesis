"""American binomial trees for options on futures (the RV tree benchmark).

The lognormal tree is a Cox-Ross-Rubinstein tree with zero futures drift; the normal
tree is its additive version for markets quoted in price changes (crude oil). Both
check early exercise at every node. Rates are continuously compounded, volatility is
annualized (relative for the lognormal tree, absolute for the normal tree) and the
option premium is paid up front.
"""

import numpy as np


def _arrays(futures, strike, tau, rate, sigma, is_call):
    arrays = np.broadcast_arrays(
        *[np.asarray(x, dtype=float) for x in (futures, strike, tau, rate, sigma, is_call)]
    )
    if not all(np.isfinite(x).all() for x in arrays):
        raise ValueError("Pricing inputs must be finite")
    f, k, t, r, s, call = [x.ravel() for x in arrays]
    if np.any(t < 0) or np.any(s < 0):
        raise ValueError("Require tau, sigma >= 0")
    return arrays[0].shape, f, k, t, r, s, np.where(call, 1.0, -1.0)


def _roll_back(f, k, t, r, s, sign, steps, batch_size, *, normal):
    intrinsic = np.maximum(sign * (f - k), 0.0)
    result = intrinsic.copy()
    # A constant positive payoff is exercised at expiry only when rates are negative.
    deferred = (t > 0) & (s == 0) & (r < 0) & (intrinsic > 0)
    with np.errstate(over="raise", invalid="raise"):
        result[deferred] *= np.exp(-r[deferred] * t[deferred])
    active = np.flatnonzero((t > 0) & (s > 0))
    for offset in range(0, len(active), batch_size):
        ix = active[offset : offset + batch_size]
        dt = t[ix, None] / steps
        disc = np.exp(-r[ix, None] * dt)
        if normal:
            jump = s[ix, None] * np.sqrt(dt)
            p = 0.5

            def level(n):
                return f[ix, None] + jump * (2 * np.arange(n + 1) - n)

        else:
            a = s[ix, None] * np.sqrt(dt)
            # Equal to (1 - exp(-a)) / (exp(a) - exp(-a)), stable for small a.
            p = 1.0 / (np.exp(a) + 1.0)

            def level(n):
                return f[ix, None] * np.exp(a * (2 * np.arange(n + 1) - n))

        values = np.maximum(sign[ix, None] * (level(steps) - k[ix, None]), 0.0)
        for n in range(steps - 1, -1, -1):
            continuation = disc * ((1 - p) * values[:, :-1] + p * values[:, 1:])
            exercise = np.maximum(sign[ix, None] * (level(n) - k[ix, None]), 0.0)
            values = np.maximum(continuation, exercise)
        result[ix] = values[:, 0]
    if not np.isfinite(result).all():
        raise FloatingPointError("Tree overflow; inspect the input range")
    return result


def american_futures_tree(futures, strike, tau, rate, sigma, is_call, steps=256, batch_size=512):
    """Lognormal (CRR) American futures-option price."""
    shape, f, k, t, r, s, sign = _arrays(futures, strike, tau, rate, sigma, is_call)
    if np.any(f <= 0) or np.any(k <= 0):
        raise ValueError("The lognormal tree requires positive futures prices and strikes")
    return _roll_back(f, k, t, r, s, sign, steps, batch_size, normal=False).reshape(shape)


def american_normal_futures_tree(
    futures, strike, tau, rate, sigma, is_call, steps=256, batch_size=512
):
    """Additive American futures-option price; sigma is in quote units per square-root year."""
    shape, f, k, t, r, s, sign = _arrays(futures, strike, tau, rate, sigma, is_call)
    return _roll_back(f, k, t, r, s, sign, steps, batch_size, normal=True).reshape(shape)
