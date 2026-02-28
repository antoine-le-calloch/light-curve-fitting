use std::collections::HashMap;
use std::fs;

use schemars::_private::serde_json;
use serde::{Deserialize, Serialize};
use serde_with::{serde_as, skip_serializing_none};

// Deserialize data
fn deserialize_ssnamenr<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<String>::deserialize(deserializer)?;
    match opt {
        Some(s) if s.trim().is_empty() => Ok(None),
        _ => Ok(opt),
    }
}

fn deserialize_isdiffpos_option<'de, D>(deserializer: D) -> Result<Option<bool>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let opt = Option::<serde_json::Value>::deserialize(deserializer)?;
    match opt {
        Some(serde_json::Value::String(s)) => {
            if s.eq_ignore_ascii_case("t")
                || s.eq_ignore_ascii_case("true")
                || s.eq_ignore_ascii_case("1")
            {
                Ok(Some(true))
            } else {
                Ok(Some(false))
            }
        }
        Some(serde_json::Value::Number(n)) => Ok(Some(
            n.as_i64().ok_or(serde::de::Error::custom(
                "Failed to convert isdiffpos to i64",
            ))? == 1,
        )),
        Some(serde_json::Value::Bool(b)) => Ok(Some(b)),
        _ => Ok(None),
    }
}

fn deserialize_isdiffpos<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_isdiffpos_option(deserializer).map(|x| x.unwrap())
}

/// avro alert schema
#[serde_as]
#[skip_serializing_none]
#[derive(Debug, PartialEq, Clone, Deserialize, Serialize, Default, schemars::JsonSchema)]
#[serde(default)]
pub struct Candidate {
    pub jd: f64,
    pub fid: i32,
    pub pid: i64,
    pub diffmaglim: Option<f32>,
    pub programpi: Option<String>,
    pub programid: i32,
    pub candid: i64,
    #[serde(deserialize_with = "deserialize_isdiffpos")]
    pub isdiffpos: bool,
    pub nid: Option<i32>,
    pub rcid: Option<i32>,
    pub field: Option<i32>,
    pub ra: f64,
    pub dec: f64,
    pub magpsf: f32,
    pub sigmapsf: f32,
    pub chipsf: Option<f32>,
    pub magap: Option<f32>,
    pub sigmagap: Option<f32>,
    pub distnr: Option<f32>,
    pub magnr: Option<f32>,
    pub sigmagnr: Option<f32>,
    pub chinr: Option<f32>,
    pub sharpnr: Option<f32>,
    pub sky: Option<f32>,
    pub fwhm: Option<f32>,
    pub classtar: Option<f32>,
    pub mindtoedge: Option<f32>,
    pub seeratio: Option<f32>,
    pub aimage: Option<f32>,
    pub bimage: Option<f32>,
    pub elong: Option<f32>,
    pub nneg: Option<i32>,
    pub nbad: Option<i32>,
    pub rb: Option<f32>,
    pub ssdistnr: Option<f32>,
    pub ssmagnr: Option<f32>,
    #[serde(deserialize_with = "deserialize_ssnamenr")]
    pub ssnamenr: Option<String>,
    pub ranr: f64,
    pub decnr: f64,
    pub sgmag1: Option<f32>,
    pub srmag1: Option<f32>,
    pub simag1: Option<f32>,
    pub szmag1: Option<f32>,
    pub sgscore1: Option<f32>,
    pub distpsnr1: Option<f32>,
    pub ndethist: i32,
    pub ncovhist: i32,
    pub jdstarthist: Option<f64>,
    pub scorr: Option<f64>,
    pub sgmag2: Option<f32>,
    pub srmag2: Option<f32>,
    pub simag2: Option<f32>,
    pub szmag2: Option<f32>,
    pub sgscore2: Option<f32>,
    pub distpsnr2: Option<f32>,
    pub sgmag3: Option<f32>,
    pub srmag3: Option<f32>,
    pub simag3: Option<f32>,
    pub szmag3: Option<f32>,
    pub sgscore3: Option<f32>,
    pub distpsnr3: Option<f32>,
    pub nmtchps: i32,
    pub dsnrms: Option<f32>,
    pub ssnrms: Option<f32>,
    pub dsdiff: Option<f32>,
    pub magzpsci: Option<f32>,
    pub magzpsciunc: Option<f32>,
    pub magzpscirms: Option<f32>,
    pub zpmed: Option<f32>,
    pub exptime: Option<f32>,
    pub drb: Option<f32>,

    pub clrcoeff: Option<f32>,
    pub clrcounc: Option<f32>,
    pub neargaia: Option<f32>,
    pub maggaia: Option<f32>,
    pub neargaiabright: Option<f32>,
    pub maggaiabright: Option<f32>,
}

#[derive(Debug, PartialEq, Clone, Deserialize, Serialize, Eq, Hash, schemars::JsonSchema)]
pub enum Band {
    #[serde(rename = "g")]
    G,
    #[serde(rename = "r")]
    R,
    #[serde(rename = "i")]
    I,
    #[serde(rename = "z")]
    Z,
    #[serde(rename = "y")]
    Y,
    #[serde(rename = "u")]
    U,
}

#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
pub struct PhotometryMag {
    #[serde(alias = "jd")]
    pub time: f64,
    #[serde(alias = "magpsf")]
    pub mag: f32,
    #[serde(alias = "sigmapsf")]
    pub mag_err: f32,
    pub band: Band,
}

#[serde_as]
#[skip_serializing_none]
#[derive(Debug, PartialEq, Clone, Deserialize, Serialize, schemars::JsonSchema)]
pub struct ZtfCandidate {
    #[serde(flatten)]
    pub candidate: Candidate,
    #[serde(rename = "psfFlux")]
    pub psf_flux: f32,
    #[serde(rename = "psfFluxErr")]
    pub psf_flux_err: f32,
    pub snr: f32,
    pub band: Band,
}

#[serde_as]
#[skip_serializing_none]
#[derive(Debug, PartialEq, Clone, Deserialize, Serialize)]
pub struct BandRateProperties {
    pub rate: f32,
    pub r_squared: f32,
    pub nb_data: i32,
}

#[serde_as]
#[skip_serializing_none]
#[derive(Debug, PartialEq, Clone, Deserialize, Serialize)]
pub struct BandProperties {
    pub peak_jd: f64,
    pub peak_mag: f32,
    pub peak_mag_err: f32,
    pub rising: Option<BandRateProperties>,
    pub fading: Option<BandRateProperties>,
}

#[serde_as]
#[skip_serializing_none]
#[derive(Debug, PartialEq, Clone, Deserialize, Serialize)]
pub struct PerBandProperties {
    pub g: Option<BandProperties>,
    pub r: Option<BandProperties>,
    pub i: Option<BandProperties>,
    pub z: Option<BandProperties>,
    pub y: Option<BandProperties>,
    pub u: Option<BandProperties>,
}

#[serde_as]
#[skip_serializing_none]
#[derive(Debug, PartialEq, Clone, Deserialize, Serialize)]
pub struct AllBandsProperties {
    pub peak_jd: f64,
    pub peak_mag: f32,
    pub peak_mag_err: f32,
    pub peak_band: Band,
    pub faintest_jd: f64,
    pub faintest_mag: f32,
    pub faintest_mag_err: f32,
    pub faintest_band: Band,
    pub first_jd: f64,
    pub last_jd: f64,
}

pub struct LinearFitResult {
    pub slope: f32,
    pub r_squared: f32,
    pub nb_data: i32,
}

#[derive(Debug)]
pub struct BandData {
    pub times: Vec<f64>,
    pub mags: Vec<f64>,
    pub errors: Vec<f64>,
}

pub fn read_ztf_lightcurve(path: &str, convert_to_mag: bool) -> Result<HashMap<String, BandData>, Box<dyn std::error::Error>> {
    let contents = fs::read_to_string(path)?;
    let mut bands: HashMap<String, BandData> = HashMap::new();

    let mut mjd_min = f64::INFINITY;
    let lines_vec: Vec<_> = contents.lines().skip(1).collect();
    for line in &lines_vec {
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() >= 4 {
            if let Ok(mjd) = parts[0].parse::<f64>() { mjd_min = mjd_min.min(mjd); }
        }
    }

    let mut epoch_best: HashMap<(String, u64), (f64, f64, f64)> = HashMap::new();
    for line in &lines_vec {
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() >= 4 {
            let mjd: f64 = parts[0].parse()?;
            let flux: f64 = parts[1].parse()?;
            let flux_err: f64 = parts[2].parse()?;
            let filter = parts[3].trim().to_string();
            if flux_err > 0.0 && (flux > 0.0 || !convert_to_mag) {
                let mjd_rounded = (mjd * 1e6).round() as u64;
                let key = (filter, mjd_rounded);
                epoch_best.entry(key)
                    .and_modify(|entry| { if flux_err < entry.2 { *entry = (flux, mjd, flux_err); } })
                    .or_insert((flux, mjd, flux_err));
            }
        }
    }

    let mut all_times: Vec<f64> = epoch_best.values().map(|(_, mjd, _)| *mjd).collect();
    all_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let bulk_start = if all_times.len() > 0 { all_times[all_times.len() / 2] - 50.0 } else { mjd_min };

    for ((filter, _), (flux, mjd, flux_err)) in epoch_best.iter() {
        if mjd < &bulk_start { continue; }
        let delta_t = mjd - mjd_min;
        
        let (value, error) = if convert_to_mag {
            // Convert flux to magnitude
            let log_flux10 = flux.log10();
            let log_sigma = flux_err / flux;
            let mag = -2.5 * log_flux10 + 23.9;
            let mag_err = 1.0857 * log_sigma;
            (mag, mag_err)
        } else {
            // Keep as flux
            (*flux, *flux_err)
        };
        
        let band = bands.entry(filter.clone()).or_insert_with(|| BandData { times: Vec::new(), mags: Vec::new(), errors: Vec::new() });
        band.times.push(delta_t);
        band.mags.push(value);
        band.errors.push(error);
    }

    Ok(bands)
}

/// Read an LSST-format lightcurve CSV file.
///
/// Supports two sub-formats (auto-detected from header):
///   1. night,band,expMidptMJD,mag,magerr,flux_corrected,flux_corrected_err,fluxlim,magLim
///   2. night,band,expMidptMJD,psfDiffFlux,psfDiffFluxErr,fluxlim,flux_corrected,flux_corrected_err
///
/// Uses flux_corrected / flux_corrected_err (nJy) as the primary data columns.
/// When convert_to_mag is true and format 1 has valid mag/magerr, those are used directly;
/// otherwise flux_corrected is converted with ZP = 31.4 (AB mag for nJy).
pub fn read_lsst_lightcurve(path: &str, convert_to_mag: bool) -> Result<HashMap<String, BandData>, Box<dyn std::error::Error>> {
    let contents = fs::read_to_string(path)?;
    let mut lines_iter = contents.lines();

    // Parse header to find column indices
    let header = lines_iter.next().ok_or("Empty file")?;
    let cols: Vec<&str> = header.split(',').collect();
    let col_idx = |name: &str| cols.iter().position(|c| *c == name);

    let idx_mjd = col_idx("expMidptMJD").ok_or("Missing expMidptMJD column")?;
    let idx_band = col_idx("band").ok_or("Missing band column")?;
    let idx_flux = col_idx("flux_corrected");
    let idx_flux_err = col_idx("flux_corrected_err");
    let idx_mag = col_idx("mag");
    let idx_magerr = col_idx("magerr");

    let lines_vec: Vec<&str> = lines_iter.collect();

    // First pass: find minimum MJD
    let mut mjd_min = f64::INFINITY;
    for line in &lines_vec {
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() > idx_mjd {
            if let Ok(mjd) = parts[idx_mjd].parse::<f64>() {
                mjd_min = mjd_min.min(mjd);
            }
        }
    }

    // Dedup: keep lowest-error observation per (band, MJD_rounded)
    // value stored: (flux_or_mag, mjd, error, band, has_direct_mag)
    let mut epoch_best: HashMap<(String, u64), (f64, f64, f64, bool)> = HashMap::new();

    for line in &lines_vec {
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() <= idx_mjd || parts.len() <= idx_band {
            continue;
        }

        let mjd: f64 = match parts[idx_mjd].parse() {
            Ok(v) => v,
            Err(_) => continue,
        };
        let band = parts[idx_band].trim().to_string();

        // Try to get flux_corrected and flux_corrected_err
        let flux_val = idx_flux.and_then(|i| parts.get(i)).and_then(|s| s.parse::<f64>().ok());
        let flux_err_val = idx_flux_err.and_then(|i| parts.get(i)).and_then(|s| s.parse::<f64>().ok());

        // Try to get direct mag/magerr (format 1)
        let mag_val = idx_mag.and_then(|i| parts.get(i)).and_then(|s| s.parse::<f64>().ok());
        let magerr_val = idx_magerr.and_then(|i| parts.get(i)).and_then(|s| s.parse::<f64>().ok());

        // Decide which value to use
        let (value, error, has_direct_mag) = if convert_to_mag {
            // Prefer direct mag if available and valid
            if let (Some(mag), Some(magerr)) = (mag_val, magerr_val) {
                if magerr > 0.0 && mag.is_finite() {
                    (mag, magerr, true)
                } else if let (Some(flux), Some(ferr)) = (flux_val, flux_err_val) {
                    if flux > 0.0 && ferr > 0.0 {
                        let mag = -2.5 * flux.log10() + 31.4;
                        let mag_err = 1.0857 * (ferr / flux);
                        (mag, mag_err, false)
                    } else {
                        continue;
                    }
                } else {
                    continue;
                }
            } else if let (Some(flux), Some(ferr)) = (flux_val, flux_err_val) {
                if flux > 0.0 && ferr > 0.0 {
                    let mag = -2.5 * flux.log10() + 31.4;
                    let mag_err = 1.0857 * (ferr / flux);
                    (mag, mag_err, false)
                } else {
                    continue;
                }
            } else {
                continue;
            }
        } else {
            // Flux mode: use flux_corrected
            if let (Some(flux), Some(ferr)) = (flux_val, flux_err_val) {
                if ferr > 0.0 && (flux > 0.0 || !convert_to_mag) {
                    (flux, ferr, false)
                } else {
                    continue;
                }
            } else {
                continue;
            }
        };

        let mjd_rounded = (mjd * 1e6).round() as u64;
        let key = (band, mjd_rounded);
        epoch_best
            .entry(key)
            .and_modify(|entry| {
                if error < entry.2 {
                    *entry = (value, mjd, error, has_direct_mag);
                }
            })
            .or_insert((value, mjd, error, has_direct_mag));
    }

    // Bulk-start filter: discard early observations before median_time - 50 days
    let mut all_times: Vec<f64> = epoch_best.values().map(|(_, mjd, _, _)| *mjd).collect();
    all_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let bulk_start = if !all_times.is_empty() {
        all_times[all_times.len() / 2] - 50.0
    } else {
        mjd_min
    };

    let mut bands: HashMap<String, BandData> = HashMap::new();
    for ((filter, _), (value, mjd, error, _)) in &epoch_best {
        if mjd < &bulk_start {
            continue;
        }
        let delta_t = mjd - mjd_min;
        let band = bands.entry(filter.clone()).or_insert_with(|| BandData {
            times: Vec::new(),
            mags: Vec::new(),
            errors: Vec::new(),
        });
        band.times.push(delta_t);
        band.mags.push(*value);
        band.errors.push(*error);
    }

    Ok(bands)
}

/// Auto-detect lightcurve format and read accordingly.
///
/// Checks the CSV header to determine whether the file is ZTF format
/// (mjd,flux,flux_err,filter) or LSST format (night,band,expMidptMJD,...).
pub fn read_lightcurve_auto(path: &str, convert_to_mag: bool) -> Result<HashMap<String, BandData>, Box<dyn std::error::Error>> {
    let contents = fs::read_to_string(path)?;
    let header = contents.lines().next().unwrap_or("");

    if header.starts_with("night,band,") || header.contains("expMidptMJD") {
        drop(contents); // release before re-reading in sub-function
        read_lsst_lightcurve(path, convert_to_mag)
    } else {
        drop(contents);
        read_ztf_lightcurve(path, convert_to_mag)
    }
}

/// Detect the flux zero-point for a lightcurve file.
/// Returns 31.4 for LSST (nJy) files, 23.9 for ZTF (μJy) files.
pub fn detect_flux_zeropoint(path: &str) -> f64 {
    if let Ok(contents) = fs::read_to_string(path) {
        let header = contents.lines().next().unwrap_or("");
        if header.starts_with("night,band,") || header.contains("expMidptMJD") {
            return 31.4; // LSST nJy
        }
    }
    23.9 // ZTF μJy
}

pub fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() { return None; }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = values.len() / 2;
    if values.len() % 2 == 0 { Some((values[mid - 1] + values[mid]) / 2.0) } else { Some(values[mid]) }
}

pub fn extract_rise_timescale(times: &[f64], mags: &[f64], peak_idx: usize) -> f64 {
    if peak_idx == 0 || peak_idx >= mags.len() { return f64::NAN; }
    let peak_mag = mags[peak_idx];
    let baseline = if peak_idx > 1 { mags[..peak_idx.min(3)].iter().sum::<f64>() / mags[..peak_idx.min(3)].len() as f64 } else { peak_mag + 0.5 };
    let target_amp = baseline + (peak_mag - baseline) * (1.0 - (-1.0_f64).exp());
    let mut closest_t_before = f64::NAN; let mut closest_diff = f64::INFINITY;
    for i in 0..peak_idx { let diff = (mags[i] - target_amp).abs(); if diff < closest_diff { closest_diff = diff; closest_t_before = times[i]; } }
    if closest_t_before.is_nan() { return f64::NAN; }
    times[peak_idx] - closest_t_before
}

pub fn extract_decay_timescale(times: &[f64], mags: &[f64], peak_idx: usize) -> f64 {
    if peak_idx >= mags.len() - 1 { return f64::NAN; }
    let peak_mag = mags[peak_idx];
    let baseline = if peak_idx < mags.len() - 1 {
        let end_idx = (peak_idx + mags.len()) / 2;
        let end_idx = end_idx.min(mags.len() - 1);
        let count = (end_idx - peak_idx).max(1);
        mags[peak_idx + 1..=end_idx].iter().sum::<f64>() / count as f64
    } else { peak_mag + 0.5 };
    let target_amp = baseline + (peak_mag - baseline) * (-1.0_f64).exp();
    let mut closest_t_after = f64::NAN; let mut closest_diff = f64::INFINITY;
    for i in (peak_idx + 1)..mags.len() { let diff = (mags[i] - target_amp).abs(); if diff < closest_diff { closest_diff = diff; closest_t_after = times[i]; } }
    if closest_t_after.is_nan() { return f64::NAN; }
    closest_t_after - times[peak_idx]
}

pub fn compute_fwhm(times: &[f64], mags: &[f64], peak_idx: usize) -> (f64, f64, f64) {
    if peak_idx >= mags.len() { return (f64::NAN, f64::NAN, f64::NAN); }
    let peak_mag = mags[peak_idx];
    let half_max_mag = peak_mag + 0.75;
    let mut t_before = f64::NAN;
    for i in (0..peak_idx).rev() { if mags[i] >= half_max_mag { t_before = times[i]; break; } }
    let mut t_after = f64::NAN;
    for i in (peak_idx + 1)..mags.len() { if mags[i] >= half_max_mag { t_after = times[i]; break; } }
    if t_before.is_nan() || t_after.is_nan() { return (f64::NAN, f64::NAN, f64::NAN); }
    (t_after - t_before, t_before, t_after)
}

pub fn compute_rise_rate(times: &[f64], mags: &[f64]) -> f64 {
    if times.len() < 2 { return f64::NAN; }
    let n_early = (times.len() as f64 * 0.25).ceil() as usize;
    let n_early = n_early.max(2).min(times.len() - 1);
    let early_times = &times[0..n_early]; let early_mags = &mags[0..n_early];
    let n = early_times.len() as f64; let sum_t = early_times.iter().sum::<f64>(); let sum_m = early_mags.iter().sum::<f64>();
    let sum_tt = early_times.iter().map(|t| t * t).sum::<f64>(); let sum_tm = early_times.iter().zip(early_mags.iter()).map(|(t,m)| t*m).sum::<f64>();
    let denominator = n * sum_tt - sum_t * sum_t; if denominator.abs() < 1e-10 { return f64::NAN; }
    (n * sum_tm - sum_t * sum_m) / denominator
}

pub fn compute_decay_rate(times: &[f64], mags: &[f64]) -> f64 {
    if times.len() < 2 { return f64::NAN; }
    let n_late = (times.len() as f64 * 0.25).ceil() as usize;
    let n_late = n_late.max(2).min(times.len());
    let start_idx = times.len() - n_late;
    let late_times = &times[start_idx..]; let late_mags = &mags[start_idx..];
    let n = late_times.len() as f64; let sum_t = late_times.iter().sum::<f64>(); let sum_m = late_mags.iter().sum::<f64>();
    let sum_tt = late_times.iter().map(|t| t * t).sum::<f64>(); let sum_tm = late_times.iter().zip(late_mags.iter()).map(|(t,m)| t*m).sum::<f64>();
    let denominator = n * sum_tt - sum_t * sum_t; if denominator.abs() < 1e-10 { return f64::NAN; }
    (n * sum_tm - sum_t * sum_m) / denominator
}
