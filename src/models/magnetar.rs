
/// Magnetar model: spindown luminosity with diffusion trapping.
/// params: [log_a, t0, log_tau_sd, log_tau_diff, log_sigma_extra]
/// flux = a * (1 + t/τ_sd)^(-2) * (1 - exp(-(t/τ_diff)²))
#[inline]
pub(super) fn flux(params: &[f64], t: f64) -> f64 {
    let a = params[0].exp();
    let t0 = params[1];
    let tau_sd = params[2].exp();
    let tau_diff = params[3].exp();

    let phase = t - t0;
    let phase_soft = (1.0 + phase.exp()).ln() + 1e-6;

    let w = 1.0 + phase_soft / tau_sd;
    let spindown = w.powi(-2);

    let x = phase_soft / tau_diff;
    let trap = 1.0 - (-x * x).exp();

    a * spindown * trap
}

#[inline]
pub(super) fn flux_grad(params: &[f64], t: f64, out: &mut [f64]) {
    let a = params[0].exp();
    let t0 = params[1];
    let tau_sd = params[2].exp();
    let tau_diff = params[3].exp();

    let phase = t - t0;
    let phase_soft = (1.0 + phase.exp()).ln() + 1e-6;
    let sig_p = phase.exp() / (1.0 + phase.exp());

    let w = 1.0 + phase_soft / tau_sd;
    let spindown = w.powi(-2);

    let x = phase_soft / tau_diff;
    let exp_x2 = (-x * x).exp();
    let trap = 1.0 - exp_x2;

    let flux = a * spindown * trap;

    let d_log_a = flux;

    // d/d(t0)
    let dspindown_dps = -2.0 * w.powi(-3) / tau_sd;
    let dtrap_dps = 2.0 * phase_soft * exp_x2 / (tau_diff * tau_diff);
    let d_t0 = a * (-sig_p) * (dspindown_dps * trap + spindown * dtrap_dps);

    // d/d(log_tau_sd): increasing tau_sd → spindown decays slower → more flux
    let d_log_tau_sd = a * trap * 2.0 * phase_soft * w.powi(-3) / tau_sd;

    // d/d(log_tau_diff): increasing tau_diff → less escapes → less flux
    let d_log_tau_diff = -2.0 * a * spindown * exp_x2 * x * x;

    out[0] = d_log_a;
    out[1] = d_t0;
    out[2] = d_log_tau_sd;
    out[3] = d_log_tau_diff;
    out[4] = 0.0;
}