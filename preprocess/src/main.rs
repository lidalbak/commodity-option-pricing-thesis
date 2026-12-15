//! Usage from repository root: cargo run --release --manifest-path preprocess/Cargo.toml -- configs/preprocessing/gold.json
//! CSV is read only at the legacy source boundary. Every output table is Parquet.
use anyhow::{Context, Result, bail, ensure};
use chrono::NaiveDate;
use commodity_preprocess::{day, lagged_returns, realized_volatility, valid_expiry, yield_proxy};
use polars::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs::{self, File},
    io::Read,
    path::Path,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    source: String,
    futures: String,
    rates: String,
    product_config: String,
    output: String,
    start: NaiveDate,
    end: NaiveDate,
    lookback: usize,
    annual_sessions: f64,
    max_rate_age_days: i32,
    min_expiry_days: i32,
    max_expiry_days: i32,
    min_moneyness: f64,
    max_moneyness: f64,
    price_tolerance: f64,
    strike_multiplier: f64,
    premium_multiplier: f64,
    provisional: bool,
    assumptions: String,
}
impl Config {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.provisional,
            "Source product provenance is unresolved; this implementation only produces provisional research datasets"
        );
        ensure!(
            (2..=252).contains(&self.lookback) && self.start <= self.end,
            "Invalid window/date configuration"
        );
        ensure!(
            self.annual_sessions.is_finite() && self.annual_sessions > 0.0,
            "annual_sessions must be finite and positive"
        );
        ensure!(
            self.strike_multiplier.is_finite()
                && self.strike_multiplier > 0.0
                && self.premium_multiplier.is_finite()
                && self.premium_multiplier > 0.0,
            "Multipliers must be finite and positive"
        );
        ensure!(
            self.min_moneyness.is_finite()
                && self.max_moneyness.is_finite()
                && self.min_moneyness > 0.0
                && self.max_moneyness > self.min_moneyness,
            "Invalid moneyness range"
        );
        ensure!(
            self.max_rate_age_days > 0,
            "max_rate_age_days must be positive for strictly prior rates"
        );
        ensure!(
            self.min_expiry_days > 0 && self.max_expiry_days >= self.min_expiry_days,
            "Expiry range must be positive and ordered"
        );
        ensure!(
            self.price_tolerance.is_finite() && self.price_tolerance >= 0.0,
            "price_tolerance must be finite and nonnegative"
        );
        Ok(())
    }
}
#[derive(Deserialize)]
struct Product {
    exchange: String,
    future_product: String,
    month_mapping: HashMap<String, MonthRule>,
}
#[derive(Deserialize)]
struct MonthRule {
    month: u32,
    year_offset: i32,
}
impl Product {
    fn validate(&self) -> Result<()> {
        ensure!(
            !self.exchange.trim().is_empty() && !self.future_product.trim().is_empty(),
            "Product exchange and future_product must be nonempty"
        );
        ensure!(
            self.month_mapping.len() == 12
                && (1..=12).all(|month| self.month_mapping.contains_key(&month.to_string())),
            "Monthly product requires exactly the mapping keys 1 through 12"
        );
        for rule in self.month_mapping.values() {
            ensure!(
                (1..=12).contains(&rule.month) && (-1..=1).contains(&rule.year_offset),
                "Month mapping requires month 1 through 12 and year_offset -1 through 1"
            );
        }
        Ok(())
    }
}
#[derive(Deserialize)]
struct Raw {
    #[serde(rename = "Trade.Date")]
    date: String,
    #[serde(rename = "Put.Call")]
    side: String,
    #[serde(rename = "Strike.Price")]
    strike: f64,
    #[serde(rename = "Contract.Year")]
    year: i32,
    #[serde(rename = "Contract.Month")]
    month: u32,
    #[serde(rename = "Contract.Day")]
    contract_day: i32,
    #[serde(rename = "Settlement")]
    premium: f64,
    #[serde(rename = "Open.Interest")]
    oi: String,
    #[serde(rename = "Total.Volume")]
    volume: String,
    #[serde(rename = "Last.Trade.Date")]
    expiry: String,
    ttm: i32,
}
struct Sample {
    id: u64,
    date: i32,
    expiry: i32,
    contract: String,
    year: i32,
    month: u32,
    call: bool,
    strike: f64,
    premium: f64,
    future: f64,
    tau: f64,
    rate: f64,
    rate_date: i32,
    seq: u32,
    rv: f64,
    oi: Option<i64>,
    volume: Option<i64>,
    source_ttm: i32,
}
fn hash(path: &str) -> Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut b = [0; 65536];
    loop {
        let n = f.read(&mut b)?;
        if n == 0 {
            break;
        }
        h.update(&b[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}
fn read(path: &str) -> Result<DataFrame> {
    Ok(ParquetReader::new(File::open(path)?).finish()?)
}
fn write(path: &Path, mut frame: DataFrame, dates: &[&str]) -> Result<()> {
    for name in dates {
        frame.with_column(frame.column(name)?.cast(&DataType::Date)?)?;
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp.parquet");
    ParquetWriter::new(File::create(&tmp)?)
        .with_compression(ParquetCompression::Zstd(None))
        .finish(&mut frame)?;
    fs::rename(tmp, path)?;
    Ok(())
}

fn flush_samples(path: &Path, rows: &mut Vec<Sample>) -> Result<()> {
    macro_rules! values {
        ($field:ident) => {
            rows.iter().map(|r| r.$field.clone()).collect::<Vec<_>>()
        };
    }
    let f = df!("row_id"=>values!(id),"date"=>values!(date),"expiry"=>values!(expiry),
        "contract_id"=>values!(contract),"option_year"=>values!(year),"option_month"=>values!(month),
        "is_call"=>values!(call),"strike"=>values!(strike),"option_price"=>values!(premium),
        "futures_price"=>values!(future),"tau"=>values!(tau),"rate"=>values!(rate),
        "rate_date"=>values!(rate_date),"sequence_id"=>values!(seq),"realized_volatility"=>values!(rv),
        "open_interest"=>values!(oi),"volume"=>values!(volume),"source_ttm"=>values!(source_ttm))?;
    write(path, f, &["date", "expiry", "rate_date"])?;
    rows.clear();
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(
        args.len() == 2,
        "Provide one preprocessing JSON config path"
    );
    let config_text = fs::read_to_string(&args[1])?;
    let c: Config = serde_json::from_str(&config_text)?;
    c.validate()?;
    let product: Product = serde_json::from_str(&fs::read_to_string(&c.product_config)?)?;
    product.validate()?;
    let out = Path::new(&c.output);
    let staging = out.with_extension("incomplete");
    ensure!(
        !out.exists() && !staging.exists(),
        "Output or incomplete run exists; use a new output path to retain provenance"
    );
    fs::create_dir_all(&staging)?;
    println!("Reading futures and rates; constructing strictly lagged contract windows");
    let f = read(&c.futures)?;
    let dates = f.column("date")?.cast(&DataType::Int32)?;
    let mut histories: BTreeMap<String, BTreeMap<i32, f64>> = BTreeMap::new();
    let mut calendar = BTreeSet::new();
    for i in 0..f.height() {
        let d = dates.i32()?.get(i).context("Null futures date")?;
        let id = f
            .column("contract_id")?
            .str()?
            .get(i)
            .context("Null contract ID")?;
        if let Some(p) = f
            .column("SETTLE")?
            .f64()?
            .get(i)
            .filter(|p| p.is_finite() && *p > 0.0)
        {
            ensure!(
                histories
                    .entry(id.into())
                    .or_default()
                    .insert(d, p)
                    .is_none(),
                "Duplicate futures key"
            );
            calendar.insert(d);
        }
    }
    let calendar: Vec<i32> = calendar.into_iter().collect();
    let mut sequences = Vec::new();
    let mut seq_contracts = Vec::new();
    let mut seq_dates = Vec::new();
    let mut seq_starts = Vec::new();
    let mut seq_ends = Vec::new();
    let mut states: HashMap<(String, i32), (u32, f64)> = HashMap::new();
    for (id, h) in &histories {
        for d in h.keys() {
            if let Some(r) = lagged_returns(h, &calendar, *d, c.lookback) {
                let index = sequences.len() as u32;
                let rv = realized_volatility(&r, c.annual_sessions);
                states.insert((id.clone(), *d), (index, rv));
                sequences.push(Series::new("".into(), r));
                seq_contracts.push(id.clone());
                seq_dates.push(*d);
                let end = calendar.partition_point(|x| x < d);
                seq_starts.push(calendar[end - c.lookback - 1]);
                seq_ends.push(calendar[end - 1]);
            }
        }
    }
    write(
        &staging.join("sequences.parquet"),
        df!("sequence_id"=>(0..sequences.len() as u32).collect::<Vec<_>>(),
        "contract_id"=>seq_contracts,"date"=>seq_dates,"first_price_date"=>seq_starts,
        "last_price_date"=>seq_ends,"returns"=>Series::new("returns".into(),sequences))?,
        &["date", "first_price_date", "last_price_date"],
    )?;
    let rate_frame = read(&c.rates)?;
    let rd = rate_frame.column("date")?.cast(&DataType::Int32)?;
    let tenors = [
        ("dgs1mo", 1.0 / 12.0),
        ("dgs3mo", 0.25),
        ("dgs6mo", 0.5),
        ("dgs1", 1.0),
        ("dgs2", 2.0),
        ("dgs3", 3.0),
        ("dgs5", 5.0),
        ("dgs7", 7.0),
        ("dgs10", 10.0),
        ("dgs20", 20.0),
        ("dgs30", 30.0),
    ];
    let mut curves = BTreeMap::new();
    for i in 0..rate_frame.height() {
        let curve: Vec<(f64, f64)> = tenors
            .iter()
            .filter_map(|(name, t)| {
                rate_frame
                    .column(name)
                    .ok()?
                    .f64()
                    .ok()?
                    .get(i)
                    .filter(|v| v.is_finite() && *v > -100.0)
                    .map(|v| (*t, v))
            })
            .collect();
        if !curve.is_empty() {
            let d = rd.i32()?.get(i).context("Null rate date")?;
            ensure!(
                curves.insert(d, curve).is_none(),
                "Duplicate rate curve date"
            );
        }
    }
    let mut counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut keys = HashSet::new();
    let mut expiries: BTreeMap<(i32, u32), BTreeMap<i32, u64>> = BTreeMap::new();
    let mut samples = Vec::with_capacity(100000);
    let mut part = 0;
    let mut selected = 0_u64;
    let mut rejected_id = Vec::new();
    let mut rejected_date = Vec::new();
    let mut rejected_reason = Vec::new();
    let mut reader = csv::Reader::from_path(&c.source)?;
    for (index, row) in reader.deserialize::<Raw>().enumerate() {
        let raw = row.with_context(|| format!("Source row {}", index + 1))?;
        let date = NaiveDate::parse_from_str(&raw.date, "%Y-%m-%d")?;
        if date < c.start || date > c.end {
            continue;
        }
        selected += 1;
        let d = day(date);
        let mut reasons = Vec::new();
        ensure!(
            keys.insert((
                d,
                raw.side.clone(),
                raw.strike.to_bits(),
                raw.year,
                raw.month
            )),
            "Duplicate option key at source row {}",
            index + 1
        );
        let rule = product
            .month_mapping
            .get(&raw.month.to_string())
            .context("Unmapped option month")?;
        let contract = format!(
            "{}:{}:{:04}-{:02}",
            product.exchange,
            product.future_product,
            raw.year
                .checked_add(rule.year_offset)
                .filter(|year| NaiveDate::from_ymd_opt(*year, rule.month, 1).is_some())
                .context("Invalid mapped contract year/month")?,
            rule.month
        );
        let expiry = NaiveDate::parse_from_str(&raw.expiry, "%Y%m%d").ok();
        if expiry.is_none_or(|e| !valid_expiry(e, raw.year, raw.month)) {
            reasons.push("invalid_source_expiry");
        } else {
            *expiries
                .entry((raw.year, raw.month))
                .or_default()
                .entry(day(expiry.unwrap()))
                .or_default() += 1;
        }
        if raw.contract_day != 0 {
            reasons.push("unsupported_contract_day");
        }
        let dt = expiry.map(|e| day(e) - d).unwrap_or(-1);
        if dt < c.min_expiry_days || dt > c.max_expiry_days {
            reasons.push("expiry_outside_sample");
        }
        let k = raw.strike * c.strike_multiplier;
        let premium = raw.premium * c.premium_multiplier;
        if !k.is_finite() || k <= 0.0 {
            reasons.push("invalid_strike");
        }
        if !premium.is_finite() || premium <= 0.0 {
            reasons.push("nonpositive_or_invalid_premium");
        }
        if raw.side != "C" && raw.side != "P" {
            reasons.push("invalid_option_side");
        }
        let price = histories.get(&contract).and_then(|h| h.get(&d)).copied();
        if price.is_none() {
            reasons.push("missing_futures_settlement");
        }
        if let Some(f) = price {
            if f / k < c.min_moneyness || f / k > c.max_moneyness {
                reasons.push("moneyness_outside_sample");
            }
            let intrinsic = if raw.side == "C" {
                (f - k).max(0.0)
            } else {
                (k - f).max(0.0)
            };
            if premium + c.price_tolerance < intrinsic {
                reasons.push("below_american_intrinsic");
            }
            if premium
                > if raw.side == "C" {
                    f + c.price_tolerance
                } else {
                    k + c.price_tolerance
                }
            {
                reasons.push("above_nonnegative_rate_bound");
            }
        }
        let sequence = states.get(&(contract.clone(), d));
        if sequence.is_none() {
            reasons.push("missing_lagged_history");
        }
        let curve = curves
            .range(..d)
            .next_back()
            .filter(|(date, _)| d - **date <= c.max_rate_age_days);
        if curve.is_none() {
            reasons.push("missing_prior_rate_curve");
        }
        if !reasons.is_empty() {
            for reason in &reasons {
                *counts.entry(reason.to_string()).or_default() += 1;
            }
            rejected_id.push(index as u64);
            rejected_date.push(d);
            rejected_reason.push(reasons.join(";"));
            continue;
        }
        let tau = dt as f64 / 365.0;
        let (rate_date, curve) = curve.unwrap();
        let rate = yield_proxy(curve, tau);
        if rate < 0.0 {
            bail!("Negative discount-rate proxy needs a revised upper-bound policy");
        }
        let (seq, rv) = sequence.unwrap();
        samples.push(Sample {
            id: index as u64,
            date: d,
            expiry: day(expiry.unwrap()),
            contract,
            year: raw.year,
            month: raw.month,
            call: raw.side == "C",
            strike: k,
            premium,
            future: price.unwrap(),
            tau,
            rate,
            rate_date: *rate_date,
            seq: *seq,
            rv: *rv,
            oi: raw.oi.parse().ok(),
            volume: raw.volume.parse().ok(),
            source_ttm: raw.ttm,
        });
        if samples.len() == 100000 {
            flush_samples(
                &staging.join(format!("samples/part-{part:05}.parquet")),
                &mut samples,
            )?;
            part += 1;
            println!("Saved {} eligible rows", part * 100000);
        }
    }
    if !samples.is_empty() {
        flush_samples(
            &staging.join(format!("samples/part-{part:05}.parquet")),
            &mut samples,
        )?;
    }
    // Conflicting plausible dates are not resolved by selecting the most common one.
    for (series, dates) in &expiries {
        ensure!(
            dates.len() == 1,
            "Conflicting plausible expiry dates for {series:?}"
        );
    }
    write(
        &staging.join("option_series.parquet"),
        df!("option_year"=>expiries.keys().map(|k|k.0).collect::<Vec<_>>(),
        "option_month"=>expiries.keys().map(|k|k.1).collect::<Vec<_>>(),
        "source_expiry"=>expiries.values().map(|v|*v.keys().next().unwrap()).collect::<Vec<_>>())?,
        &["source_expiry"],
    )?;
    let rejected = rejected_id.len() as u64;
    write(
        &staging.join("rejections.parquet"),
        df!("row_id"=>rejected_id,"date"=>rejected_date,"reasons"=>rejected_reason)?,
        &["date"],
    )?;
    write(
        &staging.join("rejection_counts.parquet"),
        df!("reason"=>counts.keys().cloned().collect::<Vec<_>>(),"rows"=>counts.values().copied().collect::<Vec<_>>())?,
        &[],
    )?;
    let paths = [
        c.source.as_str(),
        c.futures.as_str(),
        c.rates.as_str(),
        c.product_config.as_str(),
        args[1].as_str(),
        "preprocess/src/main.rs",
        "preprocess/src/lib.rs",
        "preprocess/Cargo.toml",
        "preprocess/Cargo.lock",
    ];
    write(
        &staging.join("provenance.parquet"),
        df!("input"=>paths.to_vec(),"sha256"=>paths.iter().map(|p|hash(p)).collect::<Result<Vec<_>>>()?)?,
        &[],
    )?;
    write(
        &staging.join("run.parquet"),
        df!("schema_version"=>[1_u32],"selected_rows"=>[selected],"eligible_rows"=>[selected-rejected],"rejected_rows"=>[rejected],
        "provisional"=>[c.provisional],"config_json"=>[config_text],"assumptions"=>[c.assumptions],
        "created_at_utc"=>[chrono::Utc::now().to_rfc3339()],"preprocessor_version"=>[env!("CARGO_PKG_VERSION")])?,
        &[],
    )?;
    fs::rename(&staging, out)?;
    println!(
        "Completed: {selected} selected, {} eligible, {rejected} rejected. {}",
        selected - rejected,
        out.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        serde_json::from_value(serde_json::json!({
            "source": "synthetic.csv", "futures": "futures.parquet",
            "rates": "rates.parquet", "product_config": "product.json", "output": "output",
            "start": "2024-01-01", "end": "2024-01-31", "lookback": 2,
            "annual_sessions": 252.0, "max_rate_age_days": 1,
            "min_expiry_days": 1, "max_expiry_days": 1,
            "min_moneyness": 0.5, "max_moneyness": 1.5, "price_tolerance": 0.0,
            "strike_multiplier": 1.0, "premium_multiplier": 1.0,
            "provisional": true, "assumptions": "Synthetic only"
        }))
        .unwrap()
    }

    #[test]
    fn numeric_config_rejects_nonfinite_values() {
        assert!(config().validate().is_ok());
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0] {
            let mut c = config();
            c.annual_sessions = invalid;
            assert!(c.validate().is_err());
            let mut c = config();
            c.strike_multiplier = invalid;
            assert!(c.validate().is_err());
            let mut c = config();
            c.premium_multiplier = invalid;
            assert!(c.validate().is_err());
            let mut c = config();
            c.min_moneyness = invalid;
            assert!(c.validate().is_err());
            let mut c = config();
            c.max_moneyness = invalid;
            assert!(c.validate().is_err());
        }
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
            let mut c = config();
            c.price_tolerance = invalid;
            assert!(c.validate().is_err());
        }
    }

    #[test]
    fn month_mapping_accepts_adjacent_year_rollovers() {
        for offset in -1..=1 {
            let product = Product {
                exchange: "SYNTH".into(),
                future_product: "FUT".into(),
                month_mapping: (1..=12)
                    .map(|month| {
                        (
                            month.to_string(),
                            MonthRule {
                                month,
                                year_offset: offset,
                            },
                        )
                    })
                    .collect(),
            };
            assert!(product.validate().is_ok());
        }
    }
}
