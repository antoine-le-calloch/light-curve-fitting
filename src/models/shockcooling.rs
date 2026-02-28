
/// Shock cooling model: power-law cooling with Gaussian transparency cutoff.
/// params: [log_a, t0, n, log_tau_tr, log_sigma_extra]
/// flux = a * sigmoid(5*phase) * phase_soft^(-n) * exp(-(phase_soft/τ_tr)²)
#[inline]
pub(super) fn flux(params: &[f64], t: f64) -> f64 {
    let a = params[0].exp();
    let t0 = params[1];
    let n = params[2];
    let tau_tr = params[3].exp();

    let phase = t - t0;
    let sig5 = 1.0 / (1.0 + (-phase * 5.0).exp());
    let phase_soft = (1.0 + phase.exp()).ln() + 1e-6;

    let cooling = phase_soft.powf(-n);
    let ratio = phase_soft / tau_tr;
    let cutoff = (-ratio * ratio).exp();

    a * sig5 * cooling * cutoff
}

#[inline]
pub(super) fn flux_grad(params: &[f64], t: f64, out: &mut [f64]) {
    let a = params[0].exp();
    let t0 = params[1];
    let n = params[2];
    let tau_tr = params[3].exp();

    let phase = t - t0;
    let sig5 = 1.0 / (1.0 + (-phase * 5.0).exp());
    let phase_soft = (1.0 + phase.exp()).ln() + 1e-6;
    let sig_p = phase.exp() / (1.0 + phase.exp());

    let cooling = phase_soft.powf(-n);
    let ratio = phase_soft / tau_tr;
    let cutoff = (-ratio * ratio).exp();
    let base = cooling * cutoff; // without sig5
    let flux = a * sig5 * base;

    let d_log_a = flux;

    // d/d(t0): d(phase)/d(t0) = -1
    let d_t0 = a * base * (
        -5.0 * sig5 * (1.0 - sig5)
        + sig5 * sig_p * (n / phase_soft + 2.0 * phase_soft / (tau_tr * tau_tr))
    );

    // d/d(n)
    let d_n = -flux * phase_soft.ln();

    // d/d(log_tau_tr)
    let d_log_tau_tr = flux * 2.0 * ratio * ratio;

    out[0] = d_log_a;
    out[1] = d_t0;
    out[2] = d_n;
    out[3] = d_log_tau_tr;
    out[4] = 0.0;
}