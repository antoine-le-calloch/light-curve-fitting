
#[inline]
pub(super) fn flux(params: &[f64], t: f64) -> f64 {
    let a = params[0].exp();
    let beta = params[1];
    let gamma = params[2].exp();
    let t0 = params[3];
    let tau_rise = params[4].exp();
    let tau_fall = params[5].exp();
    let phase = t - t0;
    let sig_rise = 1.0 / (1.0 + (-phase / tau_rise).exp());
    let k = 10.0;
    let w = 1.0 / (1.0 + (-k * (phase - gamma)).exp());
    let piece_left = 1.0 - beta * phase;
    let piece_right = (1.0 - beta * gamma) * ((gamma - phase) / tau_fall).exp();
    let piece = (1.0 - w) * piece_left + w * piece_right;
    a * sig_rise * piece
}

/// Analytical d(flux)/d(theta_j) for Villar.
/// params: [log_a, beta, log_gamma, t0, log_tau_rise, log_tau_fall, log_sigma_extra]
#[inline]
pub(super) fn flux_grad(params: &[f64], t: f64, out: &mut [f64]) {
    let a = params[0].exp();
    let beta = params[1];
    let gamma = params[2].exp();
    let t0 = params[3];
    let tau_rise = params[4].exp();
    let tau_fall = params[5].exp();
    let phase = t - t0;
    let k = 10.0;

    let sig_rise = 1.0 / (1.0 + (-phase / tau_rise).exp());
    let w = 1.0 / (1.0 + (-k * (phase - gamma)).exp());
    let piece_left = 1.0 - beta * phase;
    let e_decay = ((gamma - phase) / tau_fall).exp();
    let piece_right = (1.0 - beta * gamma) * e_decay;
    let piece = (1.0 - w) * piece_left + w * piece_right;
    let flux = a * sig_rise * piece;

    // d(flux)/d(log_a) = flux
    let d_log_a = flux;

    // d(flux)/d(beta)
    let d_pl_dbeta = -phase;
    let d_pr_dbeta = -gamma * e_decay;
    let d_piece_dbeta = (1.0 - w) * d_pl_dbeta + w * d_pr_dbeta;
    let d_beta = a * sig_rise * d_piece_dbeta;

    // d(flux)/d(log_gamma): gamma = exp(log_gamma), chain rule with d(gamma)/d(log_gamma) = gamma
    let dw_dgamma = -k * w * (1.0 - w); // d(w)/d(gamma)
    let dw_dloggamma = dw_dgamma * gamma;
    let dpr_dgamma = e_decay * (-beta + (1.0 - beta * gamma) / tau_fall);
    let dpr_dloggamma = dpr_dgamma * gamma;
    let d_piece_dloggamma = dw_dloggamma * (piece_right - piece_left) + w * dpr_dloggamma;
    let d_log_gamma = a * sig_rise * d_piece_dloggamma;

    // d(flux)/d(t0): d(phase)/d(t0) = -1
    let dsig_dphase = sig_rise * (1.0 - sig_rise) / tau_rise;
    let dsig_dt0 = -dsig_dphase;
    let dw_dphase = k * w * (1.0 - w);
    let dw_dt0 = -dw_dphase;
    let dpl_dt0 = beta; // d(1-beta*phase)/d(t0) = beta
    let dpr_dt0 = (1.0 - beta * gamma) * e_decay / tau_fall; // d((gamma-phase)/tau_fall)/d(t0)=1/tau_fall
    let d_piece_dt0 = dw_dt0 * (piece_right - piece_left) + (1.0 - w) * dpl_dt0 + w * dpr_dt0;
    let d_t0 = a * (dsig_dt0 * piece + sig_rise * d_piece_dt0);

    // d(flux)/d(log_tau_rise) = a * piece * sig_rise*(1-sig_rise)*(-phase/tau_rise)
    let d_log_tau_rise = a * piece * sig_rise * (1.0 - sig_rise) * (-phase / tau_rise);

    // d(flux)/d(log_tau_fall): only piece_right depends on tau_fall
    // d(piece_right)/d(log_tau_fall) = piece_right * (phase - gamma) / tau_fall
    let d_pr_dlogtf = piece_right * (phase - gamma) / tau_fall;
    let d_log_tau_fall = a * sig_rise * w * d_pr_dlogtf;

    // d(flux)/d(log_sigma_extra) = 0 (not used in prediction)
    out[0] = d_log_a;
    out[1] = d_beta;
    out[2] = d_log_gamma;
    out[3] = d_t0;
    out[4] = d_log_tau_rise;
    out[5] = d_log_tau_fall;
    out[6] = 0.0;
}
