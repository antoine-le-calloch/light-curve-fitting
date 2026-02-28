/// Arnett model: Ni-56/Co-56 radioactive decay with diffusion trapping.
/// params: [log_a, t0, log_tau_m, logit_f, log_sigma_extra]
/// flux = a * heat(t) * trap(t)
///   heat = f*exp(-t/τ_Ni) + (1-f)*exp(-t/τ_Co)  (radioactive heating)
///   trap = 1 - exp(-(t/τ_m)²)                    (diffusion trapping)

const TAU_NI: f64 = 8.8;
const TAU_CO: f64 = 111.3;

#[inline]
pub(super) fn flux(params: &[f64], t: f64) -> f64 {
    let a = params[0].exp();
    let t0 = params[1];
    let tau_m = params[2].exp();
    let logit_f = params[3];

    let phase = t - t0;
    let phase_soft = (1.0 + phase.exp()).ln() + 1e-6;

    let f = 1.0 / (1.0 + (-logit_f).exp());

    let e_ni = (-phase_soft / TAU_NI).exp();
    let e_co = (-phase_soft / TAU_CO).exp();
    let heat = f * e_ni + (1.0 - f) * e_co;

    let x = phase_soft / tau_m;
    let trap = 1.0 - (-x * x).exp();

    a * heat * trap
}

#[inline]
pub(super) fn flux_grad(params: &[f64], t: f64, out: &mut [f64]) {
    let a = params[0].exp();
    let t0 = params[1];
    let tau_m = params[2].exp();
    let logit_f = params[3];

    let phase = t - t0;
    let phase_soft = (1.0 + phase.exp()).ln() + 1e-6;
    let sig_p = phase.exp() / (1.0 + phase.exp());

    let f = 1.0 / (1.0 + (-logit_f).exp());

    const TAU_NI: f64 = 8.8;
    const TAU_CO: f64 = 111.3;

    let e_ni = (-phase_soft / TAU_NI).exp();
    let e_co = (-phase_soft / TAU_CO).exp();
    let heat = f * e_ni + (1.0 - f) * e_co;

    let x = phase_soft / tau_m;
    let exp_x2 = (-x * x).exp();
    let trap = 1.0 - exp_x2;

    let flux = a * heat * trap;

    let d_log_a = flux;

    // d/d(t0): chain through softplus
    let dheat_dps = -f * e_ni / TAU_NI - (1.0 - f) * e_co / TAU_CO;
    let dtrap_dps = 2.0 * phase_soft * exp_x2 / (tau_m * tau_m);
    let d_t0 = a * (-sig_p) * (dheat_dps * trap + heat * dtrap_dps);

    // d/d(log_tau_m): increasing tau_m decreases trap
    let d_log_tau_m = -2.0 * a * heat * exp_x2 * x * x;

    // d/d(logit_f): sigmoid derivative
    let d_logit_f = a * trap * (e_ni - e_co) * f * (1.0 - f);

    out[0] = d_log_a;
    out[1] = d_t0;
    out[2] = d_log_tau_m;
    out[3] = d_logit_f;
    out[4] = 0.0;
}