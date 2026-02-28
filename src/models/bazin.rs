
#[inline]
pub(super) fn flux(params: &[f64], t: f64) -> f64 {
    let a = params[0].exp();
    let b = params[1];
    let t0 = params[2];
    let tau_rise = params[3].exp();
    let tau_fall = params[4].exp();
    let dt = t - t0;
    let e_fall = (-dt / tau_fall).exp();
    let sig = 1.0 / (1.0 + (-dt / tau_rise).exp());
    a * e_fall * sig + b
}

/// Analytical d(flux)/d(theta_j) for Bazin.
/// params: [log_a, b, t0, log_tau_rise, log_tau_fall]
#[inline]
pub(super) fn flux_grad(params: &[f64], t: f64, out: &mut [f64]) {
    let a = params[0].exp();
    let t0 = params[2];
    let tau_rise = params[3].exp();
    let tau_fall = params[4].exp();
    let dt = t - t0;
    let e_fall = (-dt / tau_fall).exp();
    let sig = 1.0 / (1.0 + (-dt / tau_rise).exp());
    let base = a * e_fall * sig; // = flux - b

    // d(flux)/d(log_a) = a * e_fall * sig = base
    let d_log_a = base;
    // d(flux)/d(b) = 1
    let d_b = 1.0;
    // d(flux)/d(t0): d(dt)/d(t0) = -1
    //   d(e_fall)/d(t0) = e_fall / tau_fall
    //   d(sig)/d(t0) = -sig*(1-sig) / tau_rise
    let d_t0 = base * (1.0 / tau_fall - (1.0 - sig) / tau_rise);
    // d(flux)/d(log_tau_rise) = a * e_fall * sig*(1-sig) * (-dt/tau_rise)
    let d_log_tau_rise = -base * (1.0 - sig) * dt / tau_rise;
    // d(flux)/d(log_tau_fall) = a * sig * e_fall * dt / tau_fall = base * dt / tau_fall
    let d_log_tau_fall = base * dt / tau_fall;

    // d(flux)/d(log_sigma_extra) = 0 (sigma_extra affects likelihood, not flux prediction)
    out[0] = d_log_a;
    out[1] = d_b;
    out[2] = d_t0;
    out[3] = d_log_tau_rise;
    out[4] = d_log_tau_fall;
    out[5] = 0.0;
}