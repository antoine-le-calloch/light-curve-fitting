
/// Afterglow model: smoothly broken power law (Beuermann+1999).
/// params: [log_a, t0, log_t_b, alpha1, alpha2, log_sigma_extra]
/// flux = a * [(phase/t_b)^(2*alpha1) + (phase/t_b)^(2*alpha2)]^(-1/2)
/// alpha1 < alpha2: pre-break slope vs post-break (steeper) slope.
/// For t << t_b: flux ~ a * (t/t_b)^(-alpha1)
/// For t >> t_b: flux ~ a * (t/t_b)^(-alpha2)
#[inline]
pub(super) fn flux(params: &[f64], t: f64) -> f64 {
    let a = params[0].exp();
    let t0 = params[1];
    let t_b = params[2].exp();
    let alpha1 = params[3];
    let alpha2 = params[4];

    let phase = t - t0;
    let phase_soft = (1.0 + phase.exp()).ln() + 1e-6;

    let r = phase_soft / t_b;
    let ln_r = r.ln();
    let u1 = (2.0 * alpha1 * ln_r).exp();
    let u2 = (2.0 * alpha2 * ln_r).exp();
    let u = u1 + u2;

    a * u.powf(-0.5)
}

#[inline]
pub(super) fn flux_grad(params: &[f64], t: f64, out: &mut [f64]) {
    let a = params[0].exp();
    let t0 = params[1];
    let t_b = params[2].exp();
    let alpha1 = params[3];
    let alpha2 = params[4];

    let phase = t - t0;
    let phase_soft = (1.0 + phase.exp()).ln() + 1e-6;
    let sig_p = phase.exp() / (1.0 + phase.exp()); // d(softplus)/d(phase)

    let r = phase_soft / t_b;
    let ln_r = r.ln();
    let u1 = (2.0 * alpha1 * ln_r).exp();
    let u2 = (2.0 * alpha2 * ln_r).exp();
    let u = u1 + u2;
    let flux = a * u.powf(-0.5);

    // d(flux)/d(log_a) = flux
    let d_log_a = flux;

    // d(flux)/d(t0): chain through softplus, d(phase)/d(t0) = -1
    // du/d(phase) = (2*alpha1/phase_soft)*u1 + (2*alpha2/phase_soft)*u2
    let du_dps = (2.0 * alpha1 * u1 + 2.0 * alpha2 * u2) / phase_soft;
    // d(flux)/d(phase_soft) = a * (-0.5) * u^(-1.5) * du/d(phase_soft)
    let dflux_dps = a * (-0.5) * u.powf(-1.5) * du_dps;
    let d_t0 = dflux_dps * (-sig_p); // d(phase)/d(t0) = -1, d(phase_soft)/d(phase) = sig_p

    // d(flux)/d(log_t_b): d(r)/d(log_t_b) = -r, d(ln_r)/d(log_t_b) = -1
    // du/d(log_t_b) = -2*alpha1*u1 + -2*alpha2*u2
    let du_dlog_tb = -(2.0 * alpha1 * u1 + 2.0 * alpha2 * u2);
    let d_log_t_b = a * (-0.5) * u.powf(-1.5) * du_dlog_tb;

    // d(flux)/d(alpha1) = a * (-0.5) * u^(-1.5) * du/d(alpha1)
    // du/d(alpha1) = 2 * ln(r) * u1
    let d_alpha1 = a * (-0.5) * u.powf(-1.5) * 2.0 * ln_r * u1;

    // d(flux)/d(alpha2) = a * (-0.5) * u^(-1.5) * du/d(alpha2)
    // du/d(alpha2) = 2 * ln(r) * u2
    let d_alpha2 = a * (-0.5) * u.powf(-1.5) * 2.0 * ln_r * u2;

    // d(flux)/d(log_sigma_extra) = 0
    out[0] = d_log_a;
    out[1] = d_t0;
    out[2] = d_log_t_b;
    out[3] = d_alpha1;
    out[4] = d_alpha2;
    out[5] = 0.0;
}