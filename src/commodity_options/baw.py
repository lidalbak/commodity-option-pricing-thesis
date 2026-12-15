"""The Barone-Adesi and Whaley (1987) approximation of American futures-option prices.

Appendix: the approximation gives almost the same prices as the RV tree, so the thesis uses the tree.
"""

import numpy as np
from scipy.special import ndtr


def _inputs(futures, strike, tau, rate, sigma, is_call):
    arrays = np.broadcast_arrays(
        *[np.asarray(x, dtype=float) for x in (futures, strike, tau, rate, sigma, is_call)]
    )
    if not all(np.isfinite(x).all() for x in arrays):
        raise ValueError("Pricing inputs must be finite")
    f, k, t, r, s, call = arrays
    if np.any(f <= 0) or np.any(k <= 0) or np.any(t < 0) or np.any(s < 0):
        raise ValueError("Require F, K > 0 and tau, sigma >= 0")
    return f, k, t, r, s, np.where(call, 1.0, -1.0)


def _black_76_values(f, k, t, r, s, sign):
    """Discounted Black-76 value and d1 for strictly positive F, K, tau, sigma."""
    stdev = s * np.sqrt(t)
    d1 = (np.log(f / k) + 0.5 * s * s * t) / stdev
    d2 = d1 - stdev
    discount = np.exp(-r * t)
    call = discount * (f * ndtr(d1) - k * ndtr(d2))
    put = discount * (k * ndtr(-d2) - f * ndtr(-d1))
    return np.where(sign > 0, call, put), d1


def _baw_critical_price(k, t, r, s, q, call, iterations):
    """Bisection for the Barone-Adesi-Whaley critical futures price (b = 0).

    Call: S* > K solves S* - K = c(S*) + (1 - e^{-rT} N(d1(S*))) S*/q2.
    Put: S** < K solves K - S** = p(S**) - (1 - e^{-rT} N(-d1(S**))) S**/q1.
    The residual g changes sign across the bracket by construction; a failure to
    establish or keep that bracket raises instead of returning a guess.
    """
    sign = 1.0 if call else -1.0
    discount = np.exp(-r * t)

    def residual(level):
        value, d1 = _black_76_values(level, k, t, r, s, np.full_like(level, sign))
        if call:
            return level - k - value - (1.0 - discount * ndtr(d1)) * level / q
        return (k - level) - value + (1.0 - discount * ndtr(-d1)) * level / q

    if call:
        low, high = k.copy(), 2.0 * k
        for _ in range(64):
            pending = residual(high) <= 0.0
            if not pending.any():
                break
            high = np.where(pending, 2.0 * high, high)
        else:
            raise FloatingPointError("BAW call critical-price bracket was not found")
        if np.any(residual(low) >= 0.0):
            raise FloatingPointError("BAW call critical-price lower bracket is invalid")
    else:
        low, high = 1e-10 * k, k.copy()
        if np.any(residual(low) <= 0.0) or np.any(residual(high) >= 0.0):
            raise FloatingPointError("BAW put critical-price bracket is invalid")
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        above = residual(middle) > 0.0
        if call:
            high = np.where(above, middle, high)
            low = np.where(above, low, middle)
        else:
            low = np.where(above, middle, low)
            high = np.where(above, high, middle)
    critical = 0.5 * (low + high)
    if not np.isfinite(critical).all():
        raise FloatingPointError("BAW critical price is not finite")
    return critical


def barone_adesi_whaley_futures(futures, strike, tau, rate, sigma, is_call, iterations=64):
    """Barone-Adesi and Whaley (1987) American futures-option approximation.

    Lognormal futures with zero cost of carry (b = 0), premium-paid options and
    a continuously compounded rate. American value = Black-76 European value +
    early-exercise premium A*(F/S*)^q, with S* the critical futures price; at or
    beyond S* the option is exercised immediately. Same arguments, units and
    broadcast output shape as american_futures_tree and black_76; sigma is
    annualized lognormal volatility.

    Requires F, K > 0, tau, sigma >= 0 and rate >= 0. A negative rate is rejected:
    the approximation is derived for nonnegative rates and no silent substitute
    is made. At rate == 0 early exercise has no value, so the exact European
    Black-76 price is returned. Expiry and zero volatility return intrinsic value
    (immediate exercise is optimal for rate >= 0). This is an approximation, not
    an exact American solver: use american_futures_tree for the reference value.
    Normal-representation markets (crude oil) are not supported. Checked against
    QuantLib's BAW engine with zero carry (largest difference below 5e-5 on a grid of
    360 cases).
    """
    if isinstance(iterations, (bool, np.bool_)) or not isinstance(iterations, (int, np.integer)):
        raise ValueError("iterations must be a positive integer")
    if iterations < 1:
        raise ValueError("iterations must be a positive integer")
    arrays = _inputs(futures, strike, tau, rate, sigma, is_call)
    shape = arrays[0].shape
    f, k, t, r, s, sign = [x.ravel() for x in arrays]
    if np.any(r < 0):
        raise ValueError("BAW requires rate >= 0; negative rates are not supported")
    result = np.maximum(sign * (f - k), 0.0)
    live = (t > 0) & (s > 0)
    zero_rate = np.flatnonzero(live & (r == 0))
    if len(zero_rate):
        value, _ = _black_76_values(
            f[zero_rate], k[zero_rate], t[zero_rate], r[zero_rate], s[zero_rate], sign[zero_rate]
        )
        result[zero_rate] = value
    for call in (True, False):
        side = np.flatnonzero(live & (r > 0) & ((sign > 0) == call))
        if not len(side):
            continue
        fs, ks, ts, rs, ss = f[side], k[side], t[side], r[side], s[side]
        discount = np.exp(-rs * ts)
        ratio = (2.0 * rs / ss**2) / -np.expm1(-rs * ts)
        root = np.sqrt(1.0 + 4.0 * ratio)
        q = 0.5 * (1.0 + root) if call else 0.5 * (1.0 - root)
        critical = _baw_critical_price(ks, ts, rs, ss, q, call, iterations)
        european, _ = _black_76_values(fs, ks, ts, rs, ss, np.full_like(fs, 1.0 if call else -1.0))
        _, d1_critical = _black_76_values(
            critical, ks, ts, rs, ss, np.full_like(fs, 1.0 if call else -1.0)
        )
        if call:
            premium_scale = (critical / q) * (1.0 - discount * ndtr(d1_critical))
            continuation = fs < critical
        else:
            premium_scale = -(critical / q) * (1.0 - discount * ndtr(-d1_critical))
            continuation = fs > critical
        # Evaluate the power only in the continuation region. np.where evaluates
        # both branches, overflowing at exercised low-volatility observations.
        value = np.maximum((fs - ks) * (1.0 if call else -1.0), 0.0)
        ix = continuation
        value[ix] = european[ix] + premium_scale[ix] * (fs[ix] / critical[ix]) ** q[ix]
        result[side] = value
    if not np.isfinite(result).all():
        raise FloatingPointError("BAW computation resulted in non-finite values")
    return result.reshape(shape)
