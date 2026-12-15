//! Pure financial/data rules used by the command and checked independently of files.
use chrono::{Datelike, NaiveDate};
use std::collections::BTreeMap;

pub fn day(date: NaiveDate) -> i32 {
    (date - NaiveDate::from_ymd_opt(1970, 1, 1).unwrap()).num_days() as i32
}

/// Source expiry is evidence, not an invented calendar. Require its preceding-month identity.
pub fn valid_expiry(expiry: NaiveDate, year: i32, month: u32) -> bool {
    if !(1..=12).contains(&month) {
        return false;
    }
    let (y, m) = if month == 1 {
        let Some(previous_year) = year.checked_sub(1) else {
            return false;
        };
        (previous_year, 12)
    } else {
        (year, month - 1)
    };
    expiry.year() == y && expiry.month() == m
}

/// A window ends strictly before valuation. Every union-calendar session must be present.
pub fn lagged_returns(
    history: &BTreeMap<i32, f64>,
    calendar: &[i32],
    valuation: i32,
    lookback: usize,
) -> Option<Vec<f64>> {
    let end = calendar.partition_point(|d| *d < valuation);
    if end < lookback + 1 {
        return None;
    }
    let levels: Option<Vec<f64>> = calendar[end - lookback - 1..end]
        .iter()
        .map(|d| {
            history
                .get(d)
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
        })
        .collect();
    Some(levels?.windows(2).map(|x| (x[1] / x[0]).ln()).collect())
}

pub fn realized_volatility(returns: &[f64], annual_sessions: f64) -> f64 {
    let mean = returns.iter().sum::<f64>() / returns.len() as f64;
    (annual_sessions * returns.iter().map(|r| (r - mean).powi(2)).sum::<f64>()
        / (returns.len() - 1) as f64)
        .sqrt()
}

/// Linear interpolation of Treasury yield quotes with flat endpoint extrapolation.
/// This is an explicitly approximate discount input, not yield-curve bootstrapping.
pub fn yield_proxy(curve: &[(f64, f64)], tau: f64) -> f64 {
    let hi = curve.partition_point(|(tenor, _)| *tenor < tau);
    let yield_percent = if hi == 0 {
        curve[0].1
    } else if hi == curve.len() {
        curve[hi - 1].1
    } else {
        let (t0, y0) = curve[hi - 1];
        let (t1, y1) = curve[hi];
        y0 + (y1 - y0) * (tau - t0) / (t1 - t0)
    };
    // Semiannual bond-equivalent to continuously compounded approximation.
    2.0 * (1.0 + yield_percent / 200.0).ln()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn source_expiry_month_and_year_rollover() {
        assert!(valid_expiry(
            NaiveDate::from_ymd_opt(2021, 12, 28).unwrap(),
            2022,
            1
        ));
        assert!(!valid_expiry(
            NaiveDate::from_ymd_opt(2011, 8, 19).unwrap(),
            2012,
            6
        ));
        let expiry = NaiveDate::from_ymd_opt(2021, 12, 28).unwrap();
        assert!(!valid_expiry(expiry, 2021, 13));
        assert!(!valid_expiry(expiry, 2021, 0));
        assert!(!valid_expiry(expiry, i32::MIN, 1));
    }
    #[test]
    fn windows_exclude_today_and_reject_missing_sessions() {
        let mut h = BTreeMap::from([(1, 100.0), (2, 110.0), (3, 121.0), (4, 99999.0)]);
        let r = lagged_returns(&h, &[1, 2, 3, 4], 4, 2).unwrap();
        assert!((r[0] - 1.1_f64.ln()).abs() < 1e-12);
        assert!((r[1] - r[0]).abs() < 1e-12);
        h.remove(&2);
        assert!(lagged_returns(&h, &[1, 2, 3, 4], 4, 2).is_none());
    }
    #[test]
    fn rates_interpolate_and_preserve_zero() {
        assert_eq!(yield_proxy(&[(0.25, 0.0), (1.0, 0.0)], 0.5), 0.0);
        let r = yield_proxy(&[(0.25, 2.0), (0.75, 4.0)], 0.5);
        assert!((r - 2.0 * 1.015_f64.ln()).abs() < 1e-12);
        assert!(
            (yield_proxy(&[(0.25, 2.0), (0.75, 4.0)], 0.01) - 2.0 * 1.01_f64.ln()).abs() < 1e-12
        );
        assert!(
            (yield_proxy(&[(0.25, 2.0), (0.75, 4.0)], 2.0) - 2.0 * 1.02_f64.ln()).abs() < 1e-12
        );
    }

    #[test]
    fn realized_volatility_uses_sample_variance() {
        assert!((realized_volatility(&[-0.1, 0.1], 252.0) - 5.04_f64.sqrt()).abs() < 1e-12);
        assert_eq!(realized_volatility(&[0.1, 0.1], 252.0), 0.0);
    }
}
