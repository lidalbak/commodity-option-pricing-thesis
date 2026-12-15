//! Isolated v2 normalized-Parquet boundary. Never changes the receipt-pinned gold CLI.
//! CLI: commodity-matched-preprocess config.json (paths relative to process cwd).
//! Approval/evidence strings are caller assertions, not vendor verification by this tool.
use anyhow::{Context, Result, ensure};
use chrono::{Datelike, NaiveDate};
use commodity_preprocess::{day, realized_volatility, yield_proxy};
use polars::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
};

const BATCH: usize = 100_000;
fn minimum_ratio() -> f64 {
    0.5
}
fn maximum_ratio() -> f64 {
    1.5
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Representation {
    Lognormal,
    Normal,
}
impl Representation {
    fn name(self) -> &'static str {
        match self {
            Self::Lognormal => "lognormal",
            Self::Normal => "normal",
        }
    }
    fn valid_level(self, value: f64) -> bool {
        value.is_finite() && (self == Self::Normal || value > 0.0)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceVerification {
    verified: bool,
    normalized_sha256: String,
    evidence: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    source: String,
    source_file_id: String,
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
    price_tolerance: f64,
    representation: Representation,
    normalization_scale: Option<f64>,
    #[serde(default = "minimum_ratio")]
    min_moneyness: f64,
    #[serde(default = "maximum_ratio")]
    max_moneyness: f64,
    provisional: bool,
    assumptions: String,
    source_verification: SourceVerification,
}
fn valid_hash(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}
impl Config {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.start <= self.end && (2..=252).contains(&self.lookback),
            "Invalid dates/lookback"
        );
        ensure!(
            self.annual_sessions.is_finite() && self.annual_sessions > 0.0,
            "Invalid annual_sessions"
        );
        ensure!(
            self.max_rate_age_days > 0,
            "max_rate_age_days must be positive"
        );
        ensure!(
            self.min_expiry_days > 0 && self.max_expiry_days >= self.min_expiry_days,
            "Invalid expiry range"
        );
        ensure!(
            self.price_tolerance.is_finite() && self.price_tolerance >= 0.0,
            "Invalid price_tolerance"
        );
        ensure!(
            self.min_moneyness.is_finite()
                && self.max_moneyness.is_finite()
                && self.min_moneyness > 0.0
                && self.max_moneyness > self.min_moneyness,
            "Invalid ratio range"
        );
        match self.representation {
            Representation::Lognormal => ensure!(
                self.normalization_scale.is_none(),
                "Lognormal scale is per-row F; fixed normalization_scale forbidden"
            ),
            Representation::Normal => ensure!(
                self.normalization_scale
                    .is_some_and(|s| s.is_finite() && s > 0.0),
                "Normal normalization_scale must be finite and positive"
            ),
        }
        ensure!(
            self.provisional && !self.assumptions.trim().is_empty(),
            "Explicit provisional assumptions required"
        );
        ensure!(
            valid_hash(&self.source_file_id),
            "source_file_id must be original CSV SHA-256"
        );
        ensure!(
            self.source_verification.verified
                && valid_hash(&self.source_verification.normalized_sha256)
                && !self.source_verification.evidence.trim().is_empty(),
            "Explicit source verification and evidence required"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Decoder {
    Linear { multiplier: f64 },
    PackedEighths { multiplier: f64 },
}
impl Decoder {
    fn multiplier(&self) -> f64 {
        match self {
            Self::Linear { multiplier } | Self::PackedEighths { multiplier } => *multiplier,
        }
    }
    fn validate(&self) -> Result<()> {
        ensure!(
            self.multiplier().is_finite() && self.multiplier() > 0.0,
            "Decoder multiplier must be finite and positive"
        );
        Ok(())
    }
    fn decode(&self, value: Option<f64>) -> Option<f64> {
        let raw = value.filter(|v| v.is_finite())?;
        let decoded = match self {
            Self::Linear { multiplier } => raw * multiplier,
            Self::PackedEighths { multiplier } => {
                // Reject fractional, negative and inexact integer tokens rather than guessing.
                if raw < 0.0
                    || raw.fract() != 0.0
                    || raw > 9_007_199_254_740_991.0
                    || raw % 10.0 > 7.0
                {
                    return None;
                }
                ((raw / 10.0).floor() + (raw % 10.0) / 8.0) * multiplier
            }
        };
        decoded.is_finite().then_some(decoded)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DecodingRegime {
    id: String,
    start: NaiveDate,
    end: NaiveDate,
    strike: Decoder,
    premium: Decoder,
    source_strike_unit: String,
    source_premium_unit: String,
    price_unit: String,
    evidence: String,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MonthRule {
    month: u32,
    year_offset: i32,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MappingRegime {
    id: String,
    start_option: String,
    end_option: String,
    month_mapping: BTreeMap<String, MonthRule>,
    evidence: String,
}
fn named_month(value: &str) -> Result<i32> {
    ensure!(value.len() == 7, "Named option bound must be YYYY-MM");
    let date = NaiveDate::parse_from_str(&format!("{value}-01"), "%Y-%m-%d")?;
    ensure!(
        date.year() > 0 && date.year() <= 9999,
        "Invalid named option year"
    );
    Ok(date.year() * 12 + date.month0() as i32)
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Product {
    exchange: String,
    future_product: String,
    expiry_month_offset: i32,
    approved_for_preprocessing: bool,
    approval_evidence: String,
    decoding_regimes: Vec<DecodingRegime>,
    mapping_regimes: Vec<MappingRegime>,
}
impl Product {
    fn validate(&self) -> Result<()> {
        ensure!(
            !self.exchange.trim().is_empty()
                && !self.future_product.trim().is_empty()
                && !self.exchange.contains(':')
                && !self.future_product.contains(':'),
            "Invalid exchange/future_product"
        );
        ensure!(
            [-1, 0].contains(&self.expiry_month_offset),
            "expiry_month_offset must be -1 or 0"
        );
        ensure!(
            self.approved_for_preprocessing && !self.approval_evidence.trim().is_empty(),
            "Explicit preprocessing approval and evidence required"
        );
        ensure!(
            !self.decoding_regimes.is_empty() && !self.mapping_regimes.is_empty(),
            "Explicit regimes required"
        );
        let mut ids = HashSet::new();
        let mut dates = Vec::new();
        for r in &self.decoding_regimes {
            ensure!(
                !r.id.trim().is_empty() && ids.insert(&r.id),
                "Duplicate/empty decoder regime ID"
            );
            ensure!(
                r.start <= r.end && !r.evidence.trim().is_empty(),
                "Invalid decoder range/evidence"
            );
            ensure!(
                [&r.source_strike_unit, &r.source_premium_unit, &r.price_unit]
                    .iter()
                    .all(|s| !s.trim().is_empty()),
                "Decoder units required"
            );
            r.strike.validate()?;
            r.premium.validate()?;
            dates.push((r.start, r.end));
        }
        dates.sort();
        ensure!(
            dates.windows(2).all(|p| p[0].1 < p[1].0),
            "Overlapping decoding regimes"
        );
        ids.clear();
        let mut months = Vec::new();
        for r in &self.mapping_regimes {
            ensure!(
                !r.id.trim().is_empty() && ids.insert(&r.id),
                "Duplicate/empty mapping regime ID"
            );
            let (start, end) = (named_month(&r.start_option)?, named_month(&r.end_option)?);
            ensure!(
                start <= end && !r.evidence.trim().is_empty(),
                "Invalid mapping range/evidence"
            );
            for (key, rule) in &r.month_mapping {
                ensure!(
                    (1..=12).any(|m| key == &m.to_string())
                        && (1..=12).contains(&rule.month)
                        && (-1..=1).contains(&rule.year_offset),
                    "Invalid explicit month mapping"
                );
            }
            months.push((start, end));
        }
        months.sort();
        ensure!(
            months.windows(2).all(|p| p[0].1 < p[1].0),
            "Overlapping mapping regimes"
        );
        Ok(())
    }
    fn decoder(&self, d: i32) -> Option<&DecodingRegime> {
        self.decoding_regimes
            .iter()
            .find(|r| day(r.start) <= d && d <= day(r.end))
    }
    fn mapping(&self, year: i32, month: u32) -> Option<&MappingRegime> {
        if !(1..=9999).contains(&year) || !(1..=12).contains(&month) {
            return None;
        }
        let key = year * 12 + month as i32 - 1;
        self.mapping_regimes.iter().find(|r| {
            named_month(&r.start_option).unwrap() <= key
                && key <= named_month(&r.end_option).unwrap()
        })
    }
    fn contract(&self, year: i32, month: u32, regime: &MappingRegime) -> Option<String> {
        let rule = regime.month_mapping.get(&month.to_string())?;
        let y = year
            .checked_add(rule.year_offset)
            .filter(|y| (1..=9999).contains(y))?;
        Some(format!(
            "{}:{}:{y:04}-{:02}",
            self.exchange, self.future_product, rule.month
        ))
    }
    fn valid_expiry(&self, expiry: i32, year: i32, month: u32) -> bool {
        if !(1..=9999).contains(&year) || !(1..=12).contains(&month) {
            return false;
        }
        let Some(date) = NaiveDate::from_ymd_opt(1970, 1, 1)
            .unwrap()
            .checked_add_signed(chrono::Duration::days(expiry as i64))
        else {
            return false;
        };
        date.year() * 12 + date.month0() as i32
            == year * 12 + month as i32 - 1 + self.expiry_month_offset
    }
}

fn hash(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = [0; 65536];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}
fn read(path: &str) -> Result<DataFrame> {
    Ok(ParquetReader::new(File::open(path)?).finish()?)
}
fn source_batch(path: &str, offset: usize) -> Result<DataFrame> {
    Ok(ParquetReader::new(File::open(path)?)
        .with_slice(Some((offset, BATCH)))
        .finish()?)
}
fn date_columns(mut frame: DataFrame, dates: &[&str]) -> Result<DataFrame> {
    for name in dates {
        frame.with_column(frame.column(name)?.cast(&DataType::Date)?)?;
    }
    Ok(frame)
}
fn write(path: &Path, frame: DataFrame, dates: &[&str]) -> Result<()> {
    let mut frame = date_columns(frame, dates)?;
    ParquetWriter::new(File::create(path)?)
        .with_compression(ParquetCompression::Zstd(None))
        .finish(&mut frame)?;
    Ok(())
}
fn require_schema(frame: &DataFrame, expected: &[(&str, DataType)]) -> Result<()> {
    for (name, dtype) in expected {
        ensure!(
            frame.column(name)?.dtype() == dtype,
            "Column {name} must be {dtype:?}"
        );
    }
    Ok(())
}
fn source_schema(frame: &DataFrame) -> Result<()> {
    require_schema(
        frame,
        &[
            ("source_file_id", DataType::String),
            ("source_row_id", DataType::UInt64),
            ("date", DataType::Date),
            ("side", DataType::String),
            ("option_year", DataType::Int32),
            ("option_month", DataType::Int16),
            ("contract_day", DataType::Int16),
            ("supplied_expiry", DataType::Date),
            ("source_strike", DataType::Float64),
            ("source_settlement", DataType::Float64),
            ("source_open_interest", DataType::Float64),
            ("source_volume", DataType::Float64),
            ("source_ttm", DataType::Float64),
        ],
    )
}

fn lagged_increments(
    history: &BTreeMap<i32, Option<f64>>,
    calendar: &[i32],
    valuation: i32,
    lookback: usize,
    representation: Representation,
    scale: Option<f64>,
) -> Option<Vec<f64>> {
    let end = calendar.partition_point(|d| *d < valuation);
    if end < lookback + 1 {
        return None;
    }
    let levels = calendar[end - lookback - 1..end]
        .iter()
        .map(|d| {
            history
                .get(d)
                .copied()
                .flatten()
                .filter(|p| representation.valid_level(*p))
        })
        .collect::<Option<Vec<_>>>()?;
    let returns: Vec<f64> = levels
        .windows(2)
        .map(|p| match representation {
            Representation::Lognormal => p[1].ln() - p[0].ln(),
            Representation::Normal => (p[1] - p[0]) / scale.unwrap(),
        })
        .collect();
    returns.iter().all(|v| v.is_finite()).then_some(returns)
}
type Histories = BTreeMap<String, BTreeMap<i32, Option<f64>>>;
fn futures(path: &str) -> Result<(Histories, Vec<i32>)> {
    let frame = read(path)?;
    require_schema(
        &frame,
        &[
            ("date", DataType::Date),
            ("contract_id", DataType::String),
            ("SETTLE", DataType::Float64),
        ],
    )?;
    let dates = frame.column("date")?.cast(&DataType::Int32)?;
    let mut histories: Histories = BTreeMap::new();
    let mut calendar = BTreeSet::new();
    for i in 0..frame.height() {
        let date = dates.i32()?.get(i).context("Null futures date")?;
        let contract = frame
            .column("contract_id")?
            .str()?
            .get(i)
            .context("Null futures contract_id")?;
        ensure!(!contract.trim().is_empty(), "Empty futures contract_id");
        // Insert/check keys before filtering prices; null/NaN sessions still exist.
        let history = histories.entry(contract.into()).or_default();
        ensure!(!history.contains_key(&date), "Duplicate futures key");
        history.insert(date, frame.column("SETTLE")?.f64()?.get(i));
        calendar.insert(date);
    }
    Ok((histories, calendar.into_iter().collect()))
}
type Curves = BTreeMap<i32, Vec<(f64, f64)>>;
fn rates(path: &str) -> Result<Curves> {
    let frame = read(path)?;
    require_schema(&frame, &[("date", DataType::Date)])?;
    let dates = frame.column("date")?.cast(&DataType::Int32)?;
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
    for (name, _) in &tenors {
        if let Ok(column) = frame.column(name) {
            ensure!(
                column.dtype() == &DataType::Float64,
                "Rate {name} must be Float64"
            );
        }
    }
    let mut seen = HashSet::new();
    let mut curves = BTreeMap::new();
    for i in 0..frame.height() {
        let date = dates.i32()?.get(i).context("Null rate date")?;
        ensure!(seen.insert(date), "Duplicate rate curve date");
        let curve: Vec<_> = tenors
            .iter()
            .filter_map(|(name, tenor)| {
                frame
                    .column(name)
                    .ok()?
                    .f64()
                    .ok()?
                    .get(i)
                    .filter(|v| v.is_finite() && *v > -100.0)
                    .map(|v| (*tenor, v))
            })
            .collect();
        if !curve.is_empty() {
            curves.insert(date, curve);
        }
    }
    Ok(curves)
}

#[derive(Clone)]
struct Sample {
    row_id: u64,
    source_file_id: String,
    date: i32,
    expiry: i32,
    contract_id: String,
    option_year: i32,
    option_month: u32,
    is_call: bool,
    strike: f64,
    option_price: f64,
    futures_price: f64,
    tau: f64,
    rate: f64,
    rate_date: i32,
    sequence_id: u32,
    realized_volatility: f64,
    normalization_scale: f64,
    moneyness: f64,
    representation: String,
    strike_decoder_regime_id: String,
    premium_decoder_regime_id: String,
    mapping_regime_id: String,
    source_strike: f64,
    source_settlement: f64,
    source_open_interest: Option<f64>,
    source_volume: Option<f64>,
    source_ttm: Option<f64>,
    source_strike_unit: String,
    source_premium_unit: String,
    price_unit: String,
}
fn sample_frame(rows: &[Sample]) -> Result<DataFrame> {
    macro_rules! v {
        ($field:ident) => {
            rows.iter().map(|r| r.$field.clone()).collect::<Vec<_>>()
        };
    }
    Ok(
        df!("row_id"=>v!(row_id), "source_row_id"=>v!(row_id), "source_file_id"=>v!(source_file_id),
        "date"=>v!(date), "expiry"=>v!(expiry), "supplied_expiry"=>v!(expiry), "contract_id"=>v!(contract_id),
        "side"=>rows.iter().map(|r| if r.is_call {"C"} else {"P"}).collect::<Vec<_>>(),
        "contract_day"=>vec![0_i16; rows.len()],
        "option_year"=>v!(option_year), "option_month"=>v!(option_month), "is_call"=>v!(is_call),
        "strike"=>v!(strike), "option_price"=>v!(option_price), "futures_price"=>v!(futures_price),
        "tau"=>v!(tau), "rate"=>v!(rate), "rate_date"=>v!(rate_date), "sequence_id"=>v!(sequence_id),
        "realized_volatility"=>v!(realized_volatility), "representation"=>v!(representation),
        "normalization_scale"=>v!(normalization_scale), "moneyness"=>v!(moneyness),
        "strike_decoder_regime_id"=>v!(strike_decoder_regime_id), "premium_decoder_regime_id"=>v!(premium_decoder_regime_id),
        "mapping_regime_id"=>v!(mapping_regime_id), "source_strike"=>v!(source_strike),
        "source_settlement"=>v!(source_settlement), "source_open_interest"=>v!(source_open_interest),
        "source_volume"=>v!(source_volume), "source_ttm"=>v!(source_ttm),
        "open_interest"=>v!(source_open_interest), "volume"=>v!(source_volume),
        "source_strike_unit"=>v!(source_strike_unit), "source_premium_unit"=>v!(source_premium_unit),
        "price_unit"=>v!(price_unit))?,
    )
}
#[derive(Default)]
struct AuditRows {
    ids: Vec<u64>,
    dates: Vec<Option<i32>>,
    statuses: Vec<String>,
    reasons: Vec<String>,
}
impl AuditRows {
    fn push(&mut self, id: u64, date: Option<i32>, status: &str, reasons: &[&str]) {
        self.ids.push(id);
        self.dates.push(date);
        self.statuses.push(status.into());
        self.reasons.push(reasons.join(";"));
    }
    fn frame(&self, source_id: &str) -> Result<DataFrame> {
        date_columns(
            df!("source_file_id"=>vec![source_id; self.ids.len()], "row_id"=>self.ids.clone(),
            "source_row_id"=>self.ids.clone(), "date"=>self.dates.clone(), "status"=>self.statuses.clone(),
            "reasons"=>self.reasons.clone())?,
            &["date"],
        )
    }
}
#[derive(Clone)]
struct Sequence {
    id: u32,
    date: i32,
    contract: String,
    first: i32,
    last: i32,
    returns: Vec<f64>,
    rv: f64,
}
fn sequences_frame(rows: &[Sequence], c: &Config, histories: &Histories) -> Result<DataFrame> {
    let mut lists = ListPrimitiveChunkedBuilder::<Float64Type>::new(
        "returns".into(),
        rows.len(),
        rows.len() * c.lookback,
        DataType::Float64,
    );
    for r in rows {
        lists.append_slice(&r.returns);
    }
    Ok(
        df!("sequence_id"=>rows.iter().map(|r|r.id).collect::<Vec<_>>(),
        "date"=>rows.iter().map(|r|r.date).collect::<Vec<_>>(),
        "contract_id"=>rows.iter().map(|r|r.contract.clone()).collect::<Vec<_>>(),
        "first_price_date"=>rows.iter().map(|r|r.first).collect::<Vec<_>>(),
        "last_price_date"=>rows.iter().map(|r|r.last).collect::<Vec<_>>(),
        "returns"=>lists.finish().into_series(), "representation"=>vec![c.representation.name(); rows.len()],
        "normalization_scale"=>rows.iter().map(|r| c.normalization_scale.unwrap_or_else(|| histories[&r.contract][&r.date].unwrap())).collect::<Vec<_>>())?,
    )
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
    let product_text = fs::read_to_string(&c.product_config)?;
    let product: Product = serde_json::from_str(&product_text)?;
    product.validate()?;
    let out = Path::new(&c.output);
    let staging = out.with_extension("incomplete");
    ensure!(
        !out.try_exists()?
            && !staging.try_exists()?
            && out.symlink_metadata().is_err()
            && staging.symlink_metadata().is_err(),
        "Output or incomplete run exists; use a fresh path"
    );
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let paths: Vec<PathBuf> = vec![
        PathBuf::from(&c.source),
        PathBuf::from(&c.futures),
        PathBuf::from(&c.rates),
        PathBuf::from(&c.product_config),
        PathBuf::from(&args[1]),
        manifest.join("src/main.rs"),
        manifest.join("Cargo.toml"),
        manifest.join("Cargo.lock"),
        manifest.join("../src/lib.rs"),
        manifest.join("../Cargo.toml"),
        manifest.join("../Cargo.lock"),
        std::env::current_exe()?,
    ];
    let roles = [
        "source",
        "futures",
        "rates",
        "product_config",
        "config",
        "code",
        "crate_manifest",
        "crate_lock",
        "shared_code",
        "shared_manifest",
        "shared_lock",
        "executable",
    ];
    let hashes: Vec<_> = paths.iter().map(|p| hash(p)).collect::<Result<_>>()?;
    ensure!(
        hashes[0] == c.source_verification.normalized_sha256,
        "Source verification SHA-256 mismatch"
    );
    let (histories, calendar) = futures(&c.futures)?;
    let curves = rates(&c.rates)?;
    // Pass one checks identity and plausible expiry conflicts before output eligibility.
    // Intake row IDs must stay strictly increasing; this verifies uniqueness with O(1) state.
    let mut previous_id = None;
    let mut total = 0usize;
    let mut expiries: BTreeMap<(i32, u32), BTreeMap<i32, u64>> = BTreeMap::new();
    loop {
        let frame = source_batch(&c.source, total)?;
        source_schema(&frame)?;
        if frame.height() == 0 {
            break;
        }
        let dates = frame.column("date")?.cast(&DataType::Int32)?;
        let ed = frame.column("supplied_expiry")?.cast(&DataType::Int32)?;
        for i in 0..frame.height() {
            ensure!(
                frame.column("source_file_id")?.str()?.get(i) == Some(c.source_file_id.as_str()),
                "Source file identity mismatch"
            );
            let id = frame
                .column("source_row_id")?
                .u64()?
                .get(i)
                .context("Null source_row_id")?;
            ensure!(
                previous_id.is_none_or(|previous| id > previous),
                "source_row_id must be unique and strictly increasing (intake order)"
            );
            previous_id = Some(id);
            if let (Some(d), Some(y), Some(m), Some(e), Some(0)) = (
                dates.i32()?.get(i),
                frame.column("option_year")?.i32()?.get(i),
                frame.column("option_month")?.i16()?.get(i),
                ed.i32()?.get(i),
                frame.column("contract_day")?.i16()?.get(i),
            ) {
                if d >= day(c.start) && d <= day(c.end) && product.valid_expiry(e, y, m as u32) {
                    *expiries
                        .entry((y, m as u32))
                        .or_default()
                        .entry(e)
                        .or_default() += 1;
                }
            }
        }
        total += frame.height();
    }
    fs::create_dir_all(&staging)?;
    fs::create_dir(staging.join("samples"))?;
    let audit_schema = AuditRows::default().frame(&c.source_file_id)?;
    let mut rejection_writer =
        ParquetWriter::new(File::create(staging.join("rejections.parquet"))?)
            .batched(audit_schema.schema())?;
    let mut scope_writer = ParquetWriter::new(File::create(staging.join("scope.parquet"))?)
        .batched(audit_schema.schema())?;
    let mut reason_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut scope_counts: BTreeMap<String, u64> =
        ["eligible", "rejected", "outside_period", "null_date"]
            .into_iter()
            .map(|s| (s.into(), 0))
            .collect();
    let mut sequences: Vec<Sequence> = Vec::new();
    let mut states: HashMap<(String, i32), usize> = HashMap::new();
    let mut windows: HashMap<(String, i32), Option<(Vec<f64>, f64)>> = HashMap::new();
    let mut offset = 0usize;
    let mut part = 0usize;
    loop {
        let frame = source_batch(&c.source, offset)?;
        if frame.height() == 0 {
            break;
        }
        let dates = frame.column("date")?.cast(&DataType::Int32)?;
        let expiry_dates = frame.column("supplied_expiry")?.cast(&DataType::Int32)?;
        let mut samples = Vec::new();
        let mut rejections = AuditRows::default();
        let mut scope = AuditRows::default();
        for i in 0..frame.height() {
            let id = frame.column("source_row_id")?.u64()?.get(i).unwrap();
            let date = dates.i32()?.get(i);
            let Some(d) = date else {
                scope.push(id, None, "null_date", &["null_date"]);
                rejections.push(id, None, "null_date", &["null_date"]);
                *scope_counts.get_mut("null_date").unwrap() += 1;
                *reason_counts.entry("null_date".into()).or_default() += 1;
                continue;
            };
            if d < day(c.start) || d > day(c.end) {
                scope.push(id, date, "outside_period", &["outside_period"]);
                *scope_counts.get_mut("outside_period").unwrap() += 1;
                continue;
            }
            let mut reasons = Vec::new();
            let year = frame.column("option_year")?.i32()?.get(i);
            let month = frame
                .column("option_month")?
                .i16()?
                .get(i)
                .map(|m| m as u32);
            let expiry = expiry_dates.i32()?.get(i);
            let side = frame.column("side")?.str()?.get(i);
            let call = side == Some("C");
            if !matches!(side, Some("C" | "P")) {
                reasons.push("invalid_option_side");
            }
            if frame.column("contract_day")?.i16()?.get(i) != Some(0) {
                reasons.push("unsupported_contract_day");
            }
            let mapping = year.zip(month).and_then(|(y, m)| product.mapping(y, m));
            if mapping.is_none() {
                reasons.push("unsupported_mapping_regime");
            }
            let contract = mapping.and_then(|r| product.contract(year.unwrap(), month.unwrap(), r));
            if mapping.is_some() && contract.is_none() {
                reasons.push("unsupported_option_month");
            }
            if !year
                .zip(month)
                .zip(expiry)
                .is_some_and(|((y, m), e)| product.valid_expiry(e, y, m))
            {
                reasons.push("invalid_source_expiry");
            }
            if year
                .zip(month)
                .and_then(|key| expiries.get(&key))
                .is_some_and(|e| e.len() > 1)
            {
                reasons.push("conflicting_source_expiry");
            }
            let days = expiry.map(|e| i64::from(e) - i64::from(d));
            if days.is_none_or(|n| {
                n < i64::from(c.min_expiry_days) || n > i64::from(c.max_expiry_days)
            }) {
                reasons.push("expiry_outside_sample");
            }
            let decoder = product.decoder(d);
            if decoder.is_none() {
                reasons.push("unsupported_decoding_regime");
            }
            let raw_strike = frame.column("source_strike")?.f64()?.get(i);
            let raw_premium = frame.column("source_settlement")?.f64()?.get(i);
            let strike = decoder.and_then(|r| r.strike.decode(raw_strike));
            let premium = decoder.and_then(|r| r.premium.decode(raw_premium));
            if decoder.is_some() && strike.is_none() {
                reasons.push("invalid_strike_encoding");
            }
            if decoder.is_some() && premium.is_none() {
                reasons.push("invalid_premium_encoding");
            }
            if strike.is_some_and(|k| !c.representation.valid_level(k)) {
                reasons.push("nonpositive_lognormal_strike");
            }
            if premium.is_some_and(|p| {
                p < 0.0 || (c.representation == Representation::Lognormal && p == 0.0)
            }) {
                reasons.push("nonpositive_or_invalid_premium");
            }
            let future = contract
                .as_ref()
                .and_then(|id| histories.get(id))
                .and_then(|h| h.get(&d))
                .copied()
                .flatten();
            match future {
                None => reasons.push("missing_futures_settlement"),
                Some(f) if !f.is_finite() => reasons.push("invalid_futures_settlement"),
                Some(f) if !c.representation.valid_level(f) => {
                    reasons.push("nonpositive_lognormal_future")
                }
                _ => (),
            }
            let mut moneyness = None;
            if let (Some(f), Some(k), Some(p)) = (future, strike, premium) {
                if c.representation.valid_level(f) && c.representation.valid_level(k) {
                    let money = match c.representation {
                        Representation::Lognormal => f / k,
                        Representation::Normal => (f - k) / c.normalization_scale.unwrap(),
                    };
                    moneyness = Some(money);
                    if !money.is_finite() {
                        reasons.push("invalid_moneyness");
                    }
                    if c.representation == Representation::Lognormal
                        && (money < c.min_moneyness || money > c.max_moneyness)
                    {
                        reasons.push("moneyness_outside_sample");
                    }
                    if matches!(side, Some("C" | "P")) {
                        let intrinsic = if call {
                            (f - k).max(0.0)
                        } else {
                            (k - f).max(0.0)
                        };
                        if p + c.price_tolerance < intrinsic {
                            reasons.push("below_american_intrinsic");
                        }
                        if c.representation == Representation::Lognormal
                            && p > (if call { f } else { k }) + c.price_tolerance
                        {
                            reasons.push("above_nonnegative_rate_bound");
                        }
                    }
                }
            }
            let window = if let Some(id) = contract.as_ref() {
                windows
                    .entry((id.clone(), d))
                    .or_insert_with(|| {
                        histories
                            .get(id)
                            .and_then(|h| {
                                lagged_increments(
                                    h,
                                    &calendar,
                                    d,
                                    c.lookback,
                                    c.representation,
                                    c.normalization_scale,
                                )
                            })
                            .map(|r| {
                                let rv = realized_volatility(&r, c.annual_sessions);
                                (r, rv)
                            })
                    })
                    .as_ref()
            } else {
                None
            };
            let candidate = window.map(|(r, _)| r);
            if candidate.is_none() {
                reasons.push("missing_lagged_history");
            }
            let curve = curves.range(..d).next_back().filter(|(date, _)| {
                i64::from(d) - i64::from(**date) <= i64::from(c.max_rate_age_days)
            });
            if curve.is_none() {
                reasons.push("missing_prior_rate_curve");
            }
            let tau = days.unwrap_or(0) as f64 / 365.0;
            let rate = curve.map(|(_, curve)| yield_proxy(curve, tau));
            if rate.is_some_and(|r| !r.is_finite()) {
                reasons.push("invalid_rate_proxy");
            }
            if c.representation == Representation::Lognormal && rate.is_some_and(|r| r < 0.0) {
                reasons.push("negative_rate_upper_bound_policy");
            }
            let rv = window.map(|(_, rv)| *rv);
            if rv.is_some_and(|v| !v.is_finite()) {
                reasons.push("invalid_realized_volatility");
            }
            if !reasons.is_empty() {
                for reason in &reasons {
                    *reason_counts.entry((*reason).into()).or_default() += 1;
                }
                rejections.push(id, date, "rejected", &reasons);
                scope.push(id, date, "rejected", &reasons);
                *scope_counts.get_mut("rejected").unwrap() += 1;
                continue;
            }
            let contract = contract.unwrap();
            let key = (contract.clone(), d);
            let seq = if let Some(index) = states.get(&key) {
                sequences[*index].id
            } else {
                let index = sequences.len();
                let id = u32::try_from(index).context("Too many sequences")?;
                let end = calendar.partition_point(|x| *x < d);
                sequences.push(Sequence {
                    id,
                    date: d,
                    contract: contract.clone(),
                    first: calendar[end - c.lookback - 1],
                    last: calendar[end - 1],
                    returns: candidate.unwrap().clone(),
                    rv: rv.unwrap(),
                });
                states.insert(key, index);
                id
            };
            let decoder = decoder.unwrap();
            samples.push(Sample {
                row_id: id,
                source_file_id: c.source_file_id.clone(),
                date: d,
                expiry: expiry.unwrap(),
                contract_id: contract,
                option_year: year.unwrap(),
                option_month: month.unwrap(),
                is_call: call,
                strike: strike.unwrap(),
                option_price: premium.unwrap(),
                futures_price: future.unwrap(),
                tau,
                rate: rate.unwrap(),
                rate_date: *curve.unwrap().0,
                sequence_id: seq,
                realized_volatility: sequences[seq as usize].rv,
                representation: c.representation.name().into(),
                normalization_scale: c.normalization_scale.unwrap_or(future.unwrap()),
                moneyness: moneyness.unwrap(),
                strike_decoder_regime_id: decoder.id.clone(),
                premium_decoder_regime_id: decoder.id.clone(),
                mapping_regime_id: mapping.unwrap().id.clone(),
                source_strike: raw_strike.unwrap(),
                source_settlement: raw_premium.unwrap(),
                source_open_interest: frame.column("source_open_interest")?.f64()?.get(i),
                source_volume: frame.column("source_volume")?.f64()?.get(i),
                source_ttm: frame.column("source_ttm")?.f64()?.get(i),
                source_strike_unit: decoder.source_strike_unit.clone(),
                source_premium_unit: decoder.source_premium_unit.clone(),
                price_unit: decoder.price_unit.clone(),
            });
            scope.push(id, date, "eligible", &[]);
            *scope_counts.get_mut("eligible").unwrap() += 1;
        }
        rejection_writer.write_batch(&rejections.frame(&c.source_file_id)?)?;
        scope_writer.write_batch(&scope.frame(&c.source_file_id)?)?;
        if !samples.is_empty() {
            write(
                &staging.join(format!("samples/part-{part:05}.parquet")),
                sample_frame(&samples)?,
                &["date", "expiry", "supplied_expiry", "rate_date"],
            )?;
            part += 1;
        }
        offset += frame.height();
        println!("Accounted for {offset}/{total} source rows");
    }
    if part == 0 {
        write(
            &staging.join("samples/part-00000.parquet"),
            sample_frame(&[])?,
            &["date", "expiry", "supplied_expiry", "rate_date"],
        )?;
    }
    rejection_writer.finish()?;
    scope_writer.finish()?;
    ensure!(
        scope_counts.values().sum::<u64>() == total as u64,
        "Incomplete source scope accounting"
    );
    write(
        &staging.join("sequences.parquet"),
        sequences_frame(&sequences, &c, &histories)?,
        &["date", "first_price_date", "last_price_date"],
    )?;
    write(
        &staging.join("rejection_counts.parquet"),
        df!("reason"=>reason_counts.keys().cloned().collect::<Vec<_>>(),"rows"=>reason_counts.values().copied().collect::<Vec<_>>())?,
        &[],
    )?;
    write(
        &staging.join("scope_counts.parquet"),
        df!("status"=>scope_counts.keys().cloned().collect::<Vec<_>>(),"rows"=>scope_counts.values().copied().collect::<Vec<_>>())?,
        &[],
    )?;
    let series: Vec<_> = expiries
        .iter()
        .flat_map(|((y, m), dates)| {
            dates
                .iter()
                .map(move |(d, n)| (*y, *m, *d, *n, dates.len() > 1))
        })
        .collect();
    write(
        &staging.join("option_series.parquet"),
        df!("option_year"=>series.iter().map(|r|r.0).collect::<Vec<_>>(),
        "option_month"=>series.iter().map(|r|r.1).collect::<Vec<_>>(),"source_expiry"=>series.iter().map(|r|r.2).collect::<Vec<_>>(),
        "rows"=>series.iter().map(|r|r.3).collect::<Vec<_>>(),"conflicting"=>series.iter().map(|r|r.4).collect::<Vec<_>>())?,
        &["source_expiry"],
    )?;
    // Rehash before publishing: no accepted bundle can refer to changed input bytes.
    for (path, initial) in paths.iter().zip(&hashes) {
        ensure!(
            hash(path)? == *initial,
            "Input/code changed during preprocessing: {}",
            path.display()
        );
    }
    write(
        &staging.join("provenance.parquet"),
        df!("role"=>roles.to_vec(),"input"=>paths.iter().map(|p|p.to_string_lossy().into_owned()).collect::<Vec<_>>(),"sha256"=>hashes.clone())?,
        &[],
    )?;
    let feature_order = [
        if c.representation == Representation::Normal {
            "scaled_moneyness"
        } else {
            "log_moneyness"
        },
        "tau",
        "rate",
        "is_call",
        "realized_volatility",
    ];
    write(
        &staging.join("run.parquet"),
        df!("schema_version"=>[2_u32],"source_file_id"=>[c.source_file_id.clone()],
        "representation"=>[c.representation.name()],"normalization_scale"=>[c.normalization_scale],
        "feature_order_json"=>[serde_json::to_string(&feature_order)?],
        "scale"=>[c.normalization_scale],"scale_policy"=>[if c.representation == Representation::Normal {"fixed"} else {"per_row_futures"}],
        "total_source_rows"=>[total as u64],"selected_rows"=>[scope_counts["eligible"]+scope_counts["rejected"]],
        "eligible_rows"=>[scope_counts["eligible"]],"rejected_rows"=>[scope_counts["rejected"]],
        "outside_period_rows"=>[scope_counts["outside_period"]],"null_date_rows"=>[scope_counts["null_date"]],
        "provisional"=>[c.provisional],"approved_for_preprocessing"=>[product.approved_for_preprocessing],
        "approval_evidence"=>[product.approval_evidence],"source_verification_evidence"=>[c.source_verification.evidence],
        "config_json"=>[config_text],"product_config_json"=>[product_text],"assumptions"=>[c.assumptions],
        "source_sha256"=>[hashes[0].clone()],"futures_sha256"=>[hashes[1].clone()],"rates_sha256"=>[hashes[2].clone()],
        "product_config_sha256"=>[hashes[3].clone()],"config_sha256"=>[hashes[4].clone()],"code_sha256"=>[hashes[5].clone()],
        "created_at_utc"=>[chrono::Utc::now().to_rfc3339()],"preprocessor_version"=>[env!("CARGO_PKG_VERSION")])?,
        &[],
    )?;
    fs::rename(&staging, out)?;
    println!(
        "Completed v2: {} eligible, {} rejected, {} outside, {} null dates",
        scope_counts["eligible"],
        scope_counts["rejected"],
        scope_counts["outside_period"],
        scope_counts["null_date"]
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_eighths_rejects_bad_tokens_and_does_not_guess_scale() {
        let d = Decoder::PackedEighths { multiplier: 1.0 };
        assert_eq!(d.decode(Some(1237.0)), Some(123.875));
        assert_eq!(d.decode(Some(0.0)), Some(0.0));
        for bad in [-1.0, 1238.0, 1239.0, 123.5, f64::NAN, f64::INFINITY, 1e20] {
            assert!(d.decode(Some(bad)).is_none());
        }
        assert!(d.decode(None).is_none());
        assert_eq!(
            Decoder::Linear { multiplier: 2.0 }.decode(Some(-3.0)),
            Some(-6.0)
        );
    }
    #[test]
    fn signed_windows_exclude_today_and_preserve_bad_session_gaps() {
        let mut h = BTreeMap::from([
            (1, Some(-2.0)),
            (2, Some(0.0)),
            (3, Some(3.0)),
            (4, Some(9999.0)),
        ]);
        assert_eq!(
            lagged_increments(&h, &[1, 2, 3, 4], 4, 2, Representation::Normal, Some(2.0)),
            Some(vec![1.0, 1.5])
        );
        assert!(
            lagged_increments(&h, &[1, 2, 3, 4], 4, 2, Representation::Lognormal, None).is_none()
        );
        h.insert(2, None);
        assert!(
            lagged_increments(&h, &[1, 2, 3, 4], 4, 2, Representation::Normal, Some(2.0)).is_none()
        );
        h.remove(&2);
        assert!(
            lagged_increments(&h, &[1, 2, 3, 4], 4, 2, Representation::Normal, Some(2.0)).is_none()
        );
    }
    #[test]
    fn named_month_bounds_are_not_observation_dates() {
        assert_eq!(
            named_month("2016-04").unwrap() - named_month("2016-03").unwrap(),
            1
        );
        for bad in ["2016-13", "201604", "2016-4", "0000-01"] {
            assert!(named_month(bad).is_err());
        }
    }
}
