use crate::lightcurve_common::{read_lightcurve_auto};
use std::collections::HashMap;
///---------------------------------------------------------------------------
/// Approimations and helper functions
/// --------------------------------------------------------------------------
/// Approximate erf(x) using Abramowitz & Stegun 7.1.26.
#[inline]
pub fn erf_approx(x: f64) -> f64 {
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let val = 1.0 - poly * (-a * a).exp();
    if x >= 0.0 { val } else { -val }
}

/// Approximate log(Phi(x)) where Phi is the standard normal CDF.
/// Uses the identity Phi(x) = 0.5 * erfc(-x/sqrt(2)) and a rational
/// approximation for erfc, accurate to ~1e-7.
#[inline]
pub fn log_normal_cdf(x: f64) -> f64 {
    if x > 8.0 { return 0.0; } // Phi(x) ≈ 1
    if x < -30.0 { return -0.5 * x * x - 0.5 * (2.0 * std::f64::consts::PI).ln() - (-x).ln(); }
    // Use erfc approximation (Abramowitz & Stegun 7.1.26)
    let z = -x * std::f64::consts::FRAC_1_SQRT_2; // erfc(z) = 2*Phi(x) when z = -x/sqrt(2)
    let t = 1.0 / (1.0 + 0.3275911 * z.abs());
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let erfc_z = poly * (-z * z).exp();
    let phi = if z >= 0.0 { 0.5 * erfc_z } else { 1.0 - 0.5 * erfc_z };
    (phi.max(1e-300)).ln()
}

#[inline]
pub fn linspace(start: f64, end: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![start];
    }
    let step = (end - start) / (n - 1) as f64;
    (0..n).map(|i| start + i as f64 * step).collect()
}

#[inline]
pub fn flux_to_mag(flux: f64, zp: f64) -> f64 {
    -2.5 * flux.log10() + zp
}

#[inline]
pub fn median_f64(xs: &mut [f64]) -> Option<f64> {
    if xs.is_empty() {
        return None;
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = xs.len() / 2;
    if xs.len() % 2 == 0 {
        Some((xs[mid - 1] + xs[mid]) / 2.0)
    } else {
        Some(xs[mid])
    }
}

pub fn read_lightcurve(
    path: &str,
) -> Result<HashMap<String, (Vec<f64>, Vec<f64>, Vec<f64>)>, Box<dyn std::error::Error>> {
    let bands = read_lightcurve_auto(path, false)?;
    let result = bands
        .into_iter()
        .map(|(filter, bd)| (filter, (bd.times, bd.mags, bd.errors)))
        .collect();
    Ok(result)
}