
/// TDE model: sigmoid rise + power-law decay + baseline.
/// params: [log_a, b, t0, log_tau_rise, log_tau_fall, alpha, log_sigma_extra]
/// flux = a * sig(phase/tau_rise) * (1 + softplus(phase)/tau_fall)^(-alpha) + b
#[inline]
pub(super) fn flux(params: &[f64], t: f64) -> f64 {
    let a = params[0].exp();
    let b = params[1];
    let t0 = params[2];
    let tau_rise = params[3].exp();
    let tau_fall = params[4].exp();
    let alpha = params[5];
    let phase = t - t0;

    // Sigmoid rise
    let sig = 1.0 / (1.0 + (-phase / tau_rise).exp());
    // Softplus for smooth max(0, phase)
    let phase_soft = (1.0 + phase.exp()).ln() + 1e-6;
    // Power-law decay
    let w = 1.0 + phase_soft / tau_fall;
    let decay = w.powf(-alpha);

    a * sig * decay + b
}

/// Analytical d(flux)/d(theta_j) for TDE model.
/// params: [log_a, b, t0, log_tau_rise, log_tau_fall, alpha, log_sigma_extra]
#[inline]
pub(super) fn flux_grad(params: &[f64], t: f64, out: &mut [f64]) {
    let a = params[0].exp();
    let t0 = params[2];
    let tau_rise = params[3].exp();
    let tau_fall = params[4].exp();
    let alpha = params[5];
    let phase = t - t0;

    let sig = 1.0 / (1.0 + (-phase / tau_rise).exp());
    let phase_soft = (1.0 + phase.exp()).ln() + 1e-6;
    let sig_phase = phase.exp() / (1.0 + phase.exp()); // d(softplus)/d(phase)
    let w = 1.0 + phase_soft / tau_fall;
    let decay = w.powf(-alpha);
    let base = a * sig * decay; // flux - b

    // d(flux)/d(log_a) = a * sig * decay  (chain: d(a)/d(log_a) = a)
    let d_log_a = base;

    // d(flux)/d(b) = 1
    let d_b = 1.0;

    // d(flux)/d(t0): d(phase)/d(t0) = -1
    //   d(sig)/d(t0) = -sig*(1-sig)/tau_rise
    //   d(decay)/d(t0) = alpha * w^(-alpha-1) * sig_phase / tau_fall
    let dsig_dt0 = -sig * (1.0 - sig) / tau_rise;
    let ddecay_dt0 = alpha * w.powf(-alpha - 1.0) * sig_phase / tau_fall;
    let d_t0 = a * (dsig_dt0 * decay + sig * ddecay_dt0);

    // d(flux)/d(log_tau_rise) = a * decay * d(sig)/d(log_tau_rise)
    //   d(sig)/d(log_tau_rise) = sig*(1-sig) * (-phase/tau_rise) * tau_rise = -sig*(1-sig)*phase/tau_rise
    //   but d(tau_rise)/d(log_tau_rise) = tau_rise, so total:
    //   = -sig*(1-sig) * phase/tau_rise  (the tau_rise in numerator from chain cancels with denominator)
    let d_log_tau_rise = a * decay * (-sig * (1.0 - sig) * phase / tau_rise);

    // d(flux)/d(log_tau_fall) = a * sig * d(decay)/d(log_tau_fall)
    //   d(w)/d(tau_fall) = -phase_soft/tau_fall^2, d(tau_fall)/d(log_tau_fall) = tau_fall
    //   d(w)/d(log_tau_fall) = -phase_soft/tau_fall
    //   d(decay)/d(log_tau_fall) = -alpha * w^(-alpha-1) * (-phase_soft/tau_fall)
    //                            = alpha * w^(-alpha-1) * phase_soft / tau_fall
    let d_log_tau_fall = a * sig * alpha * w.powf(-alpha - 1.0) * phase_soft / tau_fall;

    // d(flux)/d(alpha) = a * sig * d(decay)/d(alpha)
    //   decay = w^(-alpha) = exp(-alpha * ln(w))
    //   d(decay)/d(alpha) = -ln(w) * decay
    let d_alpha = a * sig * (-w.ln()) * decay;

    // d(flux)/d(log_sigma_extra) = 0
    out[0] = d_log_a;
    out[1] = d_b;
    out[2] = d_t0;
    out[3] = d_log_tau_rise;
    out[4] = d_log_tau_fall;
    out[5] = d_alpha;
    out[6] = 0.0;
}