/// Run SVI fit and associated functions

use rand;

use crate::models::{ParametricModel, eval_model, eval_model_grad, eval_model_batch, metzger_kn_eval_batch, metzger_kn_grad_batch_into};
use crate::pso::prior_params;
use crate::approx_helper::{log_normal_cdf, erf_approx,flux_to_mag};

// Models for SVI
pub struct ManualAdam {
    m: Vec<f64>,
    v: Vec<f64>,
    lr: f64,
    beta1: f64,
    beta2: f64,
    eps: f64,
    t: usize,
}

/// Result from fitting one band of one object.
pub struct SVIBandFitOutput {
    pub object: String,
    pub band: String,
    pub model: ParametricModel,
    pub pso_params: Vec<f64>,
    pub pso_chi2: f64,
    pub svi_mu: Vec<f64>,
    pub svi_log_sigma: Vec<f64>,
    pub svi_elbo: f64,
    pub pso_time_s: f64,
    pub svi_time_s: f64,
    pub n_obs: usize,
    /// Reduced chi² in magnitude space: sum((mag_obs - mag_pred)² / mag_err²) / N
    pub mag_chi2: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RefFit {
    params: Vec<f64>,
    variant: ParametricModel,
}

impl ManualAdam {
    pub fn new(n_params: usize, lr: f64) -> Self {
        Self {
            m: vec![0.0; n_params],
            v: vec![0.0; n_params],
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            t: 0,
        }
    }

    pub fn step(&mut self, params: &mut [f64], grads: &[f64]) {
        self.t += 1;
        let bc1 = 1.0 - self.beta1.powi(self.t as i32);
        let bc2 = 1.0 - self.beta2.powi(self.t as i32);
        for i in 0..params.len() {
            let g = grads[i];
            if !g.is_finite() {
                continue;
            }
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g;
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * g * g;
            let m_hat = self.m[i] / bc1;
            let v_hat = self.v[i] / bc2;
            params[i] -= self.lr * m_hat / (v_hat.sqrt() + self.eps);
        }
    }
}
pub struct BandFitData {
    pub times: Vec<f64>,
    pub flux: Vec<f64>,
    pub flux_err: Vec<f64>,
    /// true = upper limit (SNR < 3); false = detection
    pub is_upper: Vec<bool>,
    /// For upper limits: 3-sigma flux ceiling (normalized); for detections: unused (0.0)
    pub upper_flux: Vec<f64>,
    #[allow(dead_code)]
    pub noise_frac_median: f64,
    pub peak_flux_obs: f64,
}

// ---------------------------------------------------------------------------
// Heuristic initialization for variational means
// ---------------------------------------------------------------------------


pub fn init_variational_means(model: ParametricModel, data: &BandFitData) -> Vec<f64> {
    // Find approximate peak time and amplitude
    let mut peak_idx = 0;
    let mut peak_val = f64::NEG_INFINITY;
    for (i, &f) in data.flux.iter().enumerate() {
        if f > peak_val {
            peak_val = f;
            peak_idx = i;
        }
    }
    let t_peak = data.times[peak_idx];

    match model {
        ParametricModel::Bazin => {
            // log_a, b, t0, log_tau_rise, log_tau_fall, log_sigma_extra
            let log_a = peak_val.max(0.01).ln();
            let b = 0.0;
            let t0 = t_peak;
            let log_tau_rise = 2.0_f64.ln(); // ~2 days
            let log_tau_fall = 20.0_f64.ln(); // ~20 days
            let log_sigma_extra = -3.0; // small extra noise
            vec![log_a, b, t0, log_tau_rise, log_tau_fall, log_sigma_extra]
        }
        ParametricModel::Villar => {
            // log_a, beta, log_gamma, t0, log_tau_rise, log_tau_fall, log_sigma_extra
            let log_a = peak_val.max(0.01).ln();
            let beta = 0.01;
            let log_gamma = 10.0_f64.ln(); // ~10 days
            let t0 = t_peak;
            let log_tau_rise = 2.0_f64.ln();
            let log_tau_fall = 20.0_f64.ln();
            let log_sigma_extra = -3.0_f64; // small extra noise
            vec![log_a, beta, log_gamma, t0, log_tau_rise, log_tau_fall, log_sigma_extra]
        }
        ParametricModel::MetzgerKN => {
            // log10_mej, log10_vej, log10_kappa_r, t0, log_sigma_extra
            let log10_mej = -2.0;  // 0.01 Msun
            let log10_vej = -0.7;  // ~0.2c
            let log10_kappa_r = 0.5; // ~3 cm^2/g
            let t0 = t_peak - 2.0; // merger ~2 days before peak
            let log_sigma_extra = -3.0;
            vec![log10_mej, log10_vej, log10_kappa_r, t0, log_sigma_extra]
        }
        ParametricModel::Tde => {
            // log_a, b, t0, log_tau_rise, log_tau_fall, alpha, log_sigma_extra
            let log_a = peak_val.max(0.01).ln();
            let b = 0.0;
            let t0 = t_peak - 10.0;        // onset ~10 days before peak for TDEs
            let log_tau_rise = 2.0_f64.ln(); // ~2 day rise
            let log_tau_fall = 20.0_f64.ln(); // ~20 day fallback timescale
            let alpha = 1.67;               // TDE canonical t^(-5/3)
            let log_sigma_extra = -3.0;
            vec![log_a, b, t0, log_tau_rise, log_tau_fall, alpha, log_sigma_extra]
        }
        ParametricModel::Arnett => {
            // log_a, t0, log_tau_m, logit_f, log_sigma_extra
            let log_a = peak_val.max(0.01).ln();
            let t0 = t_peak - 15.0;         // explosion ~15 days before peak
            let log_tau_m = 10.0_f64.ln();   // ~10 day diffusion timescale
            let logit_f = 0.0;              // f = 0.5 (equal Ni/Co)
            let log_sigma_extra = -3.0;
            vec![log_a, t0, log_tau_m, logit_f, log_sigma_extra]
        }
        ParametricModel::Magnetar => {
            // log_a, t0, log_tau_sd, log_tau_diff, log_sigma_extra
            let log_a = peak_val.max(0.01).ln();
            let t0 = t_peak - 10.0;         // explosion ~10 days before peak
            let log_tau_sd = 20.0_f64.ln();  // ~20 day spindown timescale
            let log_tau_diff = 10.0_f64.ln(); // ~10 day diffusion timescale
            let log_sigma_extra = -3.0;
            vec![log_a, t0, log_tau_sd, log_tau_diff, log_sigma_extra]
        }
        ParametricModel::ShockCooling => {
            // log_a, t0, n, log_tau_tr, log_sigma_extra
            let log_a = peak_val.max(0.01).ln();
            let t0 = t_peak - 2.0;          // shock breakout ~2 days before peak
            let n = 0.5;                     // canonical power-law index
            let log_tau_tr = 5.0_f64.ln();   // ~5 day transparency timescale
            let log_sigma_extra = -3.0;
            vec![log_a, t0, n, log_tau_tr, log_sigma_extra]
        }
        ParametricModel::Afterglow => {
            // log_a, t0, log_t_b, alpha1, alpha2, log_sigma_extra
            let log_a = peak_val.max(0.01).ln();
            let t0 = t_peak - 5.0;          // GRB trigger ~5 days before optical peak
            let log_t_b = 10.0_f64.ln();     // jet break ~10 days
            let alpha1 = 0.8;               // pre-break: shallow decay
            let alpha2 = 2.2;               // post-break: steep decay (~ -p)
            let log_sigma_extra = -3.0;
            vec![log_a, t0, log_t_b, alpha1, alpha2, log_sigma_extra]
        }
    }
}

/// Sigma inflation factor to calibrate mean-field VI posteriors.
///
/// Mean-field Gaussian VI systematically underestimates posterior variance
/// because it cannot capture parameter correlations. This constant inflates
/// the variational sigma by a fixed factor, calibrated via P-P plots on
/// synthetic lightcurves from Arnett and Tde models.
///
/// Calibration method: generate 100+ synthetic lightcurves with known true
/// parameters, fit with SVI, compute z = (true - mu) / sigma for each param,
/// then set factor = median(MAD-based std(z)) across parameters and models.
/// A perfectly calibrated posterior yields factor = 1.0.
///
/// Current value: 4.0 (calibrated from all 7 models: Bazin, Villar, Tde,
/// Arnett, Magnetar, ShockCooling, Afterglow P-P plots, excluding t0 which
/// has fundamental multi-modality issues beyond width calibration).
/// Verified: at 4.0x, median MAD*1.48 = 0.904 (10% overcalibrated);
/// at 3.7x, median MAD*1.48 = 1.141 (14% undercalibrated).
/// 4.0x preferred: closer to ideal and slightly conservative (wider posteriors).
const SIGMA_INFLATION_FACTOR: f64 = 4.0;

pub fn svi_fit(
    model: ParametricModel,
    data: &BandFitData,
    n_steps: usize,
    n_samples: usize,
    lr: f64,
    pso_init: Option<&[f64]>,
    ref_log_sigma: Option<&[f64]>,
) -> FitResult {
    let n_params = model.n_params();
    let n_variational = 2 * n_params;
    let n_obs = data.times.len();

    let mut var_params = vec![0.0; n_variational];
    let init_mu = if let Some(pso_params) = pso_init {
        pso_params.to_vec()
    } else {
        init_variational_means(model, data)
    };
    for i in 0..n_params {
        var_params[i] = init_mu[i];
        var_params[n_params + i] = ref_log_sigma
            .map(|ls| ls[i] - SIGMA_INFLATION_FACTOR.ln())
            .unwrap_or(-1.0);
    }

    let mut adam = ManualAdam::new(n_variational, lr);

    // Precompute observational variance (sigma_obs^2) for each data point
    let obs_var: Vec<f64> = data.flux_err.iter().map(|e| e * e + 1e-10).collect();

    // Index of log_sigma_extra in the parameter vector
    let se_idx = model.sigma_extra_idx();

    // Precompute priors (constant for the model)
    let priors = prior_params(model);

    // Pre-allocate ALL buffers outside loops (eliminates heap allocations in hot path)
    let mut eps = vec![0.0; n_params];
    let mut theta = vec![0.0; n_params];
    let mut sigma = vec![0.0; n_params];
    let mut preds = vec![0.0; n_obs];
    let mut grad_buf = vec![0.0; n_params]; // reusable per-observation gradient
    // Flat gradient buffer for MetzgerKN batch gradients (n_obs * n_params, row-major)
    let mut kn_grads_flat = if model.is_sequential() {
        vec![0.0; n_obs * n_params]
    } else {
        Vec::new()
    };
    let mut grad_mu = vec![0.0; n_params];
    let mut grad_log_sigma = vec![0.0; n_params];
    let mut dll_dtheta = vec![0.0; n_params];
    let mut neg_elbo_grad = vec![0.0; n_variational];

    let mut final_elbo = f64::NEG_INFINITY;

    let mut best_elbo = f64::NEG_INFINITY;
    let mut best_var_params = var_params.clone();

    for step in 0..n_steps {
        let mu = &var_params[..n_params];
        let log_sigma = &var_params[n_params..];
        for j in 0..n_params {
            sigma[j] = log_sigma[j].exp();
        }

        // Zero accumulators
        for j in 0..n_params {
            grad_mu[j] = 0.0;
            grad_log_sigma[j] = 0.0;
        }
        let mut elbo_sum = 0.0;

        for _ in 0..n_samples {
            // Draw epsilon ~ N(0, 1) and compute theta via reparameterization
            for j in 0..n_params {
                let u1: f64 = rand::random::<f64>().max(1e-10);
                let u2: f64 = rand::random::<f64>();
                eps[j] = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
                theta[j] = mu[j] + sigma[j] * eps[j];
            }

            // sigma_extra = exp(log_sigma_extra); total_var_i = obs_var_i + sigma_extra^2
            let sigma_extra = theta[se_idx].exp();
            let sigma_extra_sq = sigma_extra * sigma_extra;

            // Compute predictions and gradients
            let mut _kn_scale = 1.0;
            if model.is_sequential() {
                let batch = metzger_kn_eval_batch(&theta, &data.times);
                preds.copy_from_slice(&batch);
                metzger_kn_grad_batch_into(&theta, &data.times, &mut kn_grads_flat);
            } else {
                for (i, &t) in data.times.iter().enumerate() {
                    preds[i] = eval_model(model, &theta, t);
                }
            }

            // Renormalize MetzgerKN
            if model == ParametricModel::MetzgerKN {
                let max_pred = preds.iter().zip(data.is_upper.iter())
                    .filter(|(_, is_up)| !**is_up)
                    .map(|(p, _)| *p)
                    .fold(f64::NEG_INFINITY, f64::max);
                if max_pred > 1e-10 && max_pred.is_finite() {
                    let raw_scale = 1.0 / max_pred;
                    let scale = raw_scale.clamp(0.1, 10.0);
                    if (raw_scale - scale).abs() / raw_scale > 0.5 {
                        continue;
                    }
                    _kn_scale = scale;
                    for pred in preds.iter_mut() { *pred *= scale; }
                    for g in kn_grads_flat.iter_mut() { *g *= scale; }
                }
            }

            let mut log_lik = 0.0;
            for j in 0..n_params { dll_dtheta[j] = 0.0; }

            for i in 0..n_obs {
                let pred = preds[i];
                if !pred.is_finite() { continue; }
                let total_var = obs_var[i] + sigma_extra_sq;
                let sigma_total = total_var.sqrt();

                // Compute gradient for this observation into grad_buf
                if model.is_sequential() {
                    let base = i * n_params;
                    grad_buf.copy_from_slice(&kn_grads_flat[base..base + n_params]);
                } else {
                    eval_model_grad(model, &theta, data.times[i], &mut grad_buf);
                }

                if data.is_upper[i] {
                    let z = (data.upper_flux[i] - pred) / sigma_total;
                    log_lik += log_normal_cdf(z);

                    let phi_z = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
                    let cdf_z = (0.5 * (1.0 + erf_approx(z * std::f64::consts::FRAC_1_SQRT_2))).max(1e-300);
                    let dll_dpred = -phi_z / (cdf_z * sigma_total);

                    for j in 0..n_params {
                        if j != se_idx && grad_buf[j].is_finite() {
                            dll_dtheta[j] += dll_dpred * grad_buf[j];
                        }
                    }

                    let dz_dlse = -(data.upper_flux[i] - pred) * sigma_extra_sq / (sigma_total * total_var);
                    dll_dtheta[se_idx] += (phi_z / cdf_z) * dz_dlse;
                } else {
                    let residual = data.flux[i] - pred;
                    let inv_total = 1.0 / total_var;
                    let r2 = residual * residual;
                    log_lik += -0.5 * (r2 * inv_total + (2.0 * std::f64::consts::PI * total_var).ln());

                    for j in 0..n_params {
                        if j != se_idx && grad_buf[j].is_finite() {
                            dll_dtheta[j] += residual * inv_total * grad_buf[j];
                        }
                    }

                    dll_dtheta[se_idx] += (r2 * inv_total * inv_total - inv_total) * sigma_extra_sq;
                }
            }

            // Log-prior: per-model Gaussian priors
            let mut log_prior = 0.0;
            for j in 0..n_params {
                let (center, width) = priors[j];
                let var = width * width;
                log_prior += -0.5 * (theta[j] - center).powi(2) / var;
                let dlp = -(theta[j] - center) / var;
                // Accumulate reparameterization trick gradients inline
                let df_dtheta = dll_dtheta[j] + dlp;
                grad_mu[j] += df_dtheta;
                grad_log_sigma[j] += df_dtheta * sigma[j] * eps[j];
            }

            elbo_sum += log_lik + log_prior;
        }

        // Average over samples
        let ns = n_samples as f64;
        for j in 0..n_params {
            grad_mu[j] /= ns;
            grad_log_sigma[j] /= ns;
        }
        elbo_sum /= ns;

        // Add entropy: H[q] = sum(log_sigma_j) + 0.5 * P * ln(2*pi*e)
        let entropy: f64 = log_sigma.iter().sum::<f64>()
            + 0.5 * n_params as f64 * (2.0 * std::f64::consts::PI * std::f64::consts::E).ln();
        final_elbo = elbo_sum + entropy;

        // d(entropy)/d(log_sigma_j) = 1
        // Build the full gradient of -ELBO (we minimize -ELBO)
        for j in 0..n_params {
            neg_elbo_grad[j] = -(grad_mu[j]);
            neg_elbo_grad[n_params + j] = -(grad_log_sigma[j] + 1.0);
        }

        // Adam step
        adam.step(&mut var_params, &neg_elbo_grad);

        // Clamp log_sigma to prevent collapse or explosion
        for i in 0..n_params {
            var_params[n_params + i] = var_params[n_params + i].clamp(-6.0, 2.0);
        }

        if final_elbo > best_elbo {
            best_elbo = final_elbo;
            best_var_params.clone_from(&var_params);
        }

        if step % 100 == 0 || step == n_steps - 1 {
            eprintln!(
                "  [{}] step {:>4}/{}: ELBO = {:.4}",
                model.name(),
                step,
                n_steps,
                final_elbo,
            );
        }
    }

    let mu = best_var_params[..n_params].to_vec();
    // Apply sigma inflation to calibrate mean-field VI posteriors.
    let log_inflation = SIGMA_INFLATION_FACTOR.ln();
    let log_sigma: Vec<f64> = best_var_params[n_params..]
        .iter()
        .map(|ls| ls + log_inflation)
        .collect();

    // Compute chi2 at posterior mean
    let preds = eval_model_batch(model, &mu, &data.times);
    let se_sq = mu[se_idx].exp().powi(2);
    let nll = {
        let mut sum = 0.0;
        let mut n = 0usize;
        for i in 0..data.times.len() {
            if data.is_upper[i] || !preds[i].is_finite() { continue; }
            let total_var = data.flux_err[i] * data.flux_err[i] + se_sq + 1e-10;
            let residual = data.flux[i] - preds[i];
            sum += residual * residual / total_var + total_var.ln();
            n += 1;
        }
        if n > 0 { sum / n as f64 } else { f64::NAN }
    };

    FitResult {
        model,
        mu,
        log_sigma,
        nll,
        elbo: final_elbo,
    }
}


// ---------------------------------------------------------------------------
// Post-SVI t0 profile refinement
// ---------------------------------------------------------------------------

/// Cheap 1D profile-likelihood sweep to refine t0 estimate and uncertainty.
///
/// After SVI converges, this sweeps t0 on a grid while holding other params
/// at their SVI posterior means, evaluating the log-likelihood at each point.
/// The profile peak gives a bias-corrected t0, and the profile width (where
/// LL drops by 0.5 from peak) gives a proper 1-sigma uncertainty.
///
/// Cost: ~50 * n_obs model evaluations = negligible vs SVI.
pub fn profile_t0_refine(result: &mut FitResult, data: &BandFitData) {
    let model = result.model;
    let t0_idx = model.t0_idx();
    let se_idx = model.sigma_extra_idx();

    let mu_t0 = result.mu[t0_idx];
    let sigma_t0 = result.log_sigma[t0_idx].exp();

    // Use a data-driven sweep range rather than centering on SVI mean,
    // since the SVI mean may have converged to the wrong mode entirely.
    // Sweep from 30 days before first detection to the peak time.
    let t_first = data.times.iter().cloned().fold(f64::INFINITY, f64::min);
    let mut peak_idx = 0;
    let mut peak_val = f64::NEG_INFINITY;
    for (i, &f) in data.flux.iter().enumerate() {
        if f > peak_val { peak_val = f; peak_idx = i; }
    }
    let t_peak = data.times[peak_idx];
    let t0_lo = t_first - 30.0;
    let t0_hi = t_peak + 5.0;
    if t0_lo >= t0_hi { return; }

    let n_grid: usize = 50;
    let obs_var: Vec<f64> = data.flux_err.iter().map(|e| e * e + 1e-10).collect();
    let sigma_extra = result.mu[se_idx].exp();
    let sigma_extra_sq = sigma_extra * sigma_extra;

    let n_obs = data.times.len();
    let mut params = result.mu.clone();
    let mut best_t0 = mu_t0;
    let mut best_ll = f64::NEG_INFINITY;
    let mut t0_vals = Vec::with_capacity(n_grid);
    let mut ll_vals = Vec::with_capacity(n_grid);

    // Index of log_a (always param 0 for all models)
    let log_a_idx = 0;
    // Models with a baseline offset b (Bazin, TDE have b at index 1)
    let has_baseline = matches!(model, ParametricModel::Bazin | ParametricModel::Tde);

    for gi in 0..n_grid {
        let t0 = t0_lo + (t0_hi - t0_lo) * gi as f64 / (n_grid - 1).max(1) as f64;

        // Reset to SVI means with this t0
        for j in 0..params.len() {
            params[j] = result.mu[j];
        }
        params[t0_idx] = t0;

        // Analytically re-fit amplitude (and baseline for Bazin/TDE).
        // All models are linear in a = exp(log_a): flux = a * shape(t) [+ b]
        // This is the optimal adjustment for each t0, stable and fast.
        {
            // Evaluate shape function with log_a = 0 (a = 1) and b = 0
            let saved_log_a = params[log_a_idx];
            params[log_a_idx] = 0.0;
            let saved_b = if has_baseline { let v = params[1]; params[1] = 0.0; v } else { 0.0 };

            let shapes = eval_model_batch(model, &params, &data.times);

            if has_baseline {
                // Weighted linear regression: flux = a * shape + b
                // Minimize sum_i w_i * (flux_i - a*shape_i - b)^2
                let mut sw = 0.0; let mut sy = 0.0; let mut sf = 0.0;
                let mut syf = 0.0; let mut sff = 0.0;
                for i in 0..n_obs {
                    if data.is_upper[i] || !shapes[i].is_finite() { continue; }
                    let w = 1.0 / (obs_var[i] + sigma_extra_sq);
                    sw += w;
                    sy += w * data.flux[i];
                    sf += w * shapes[i];
                    syf += w * data.flux[i] * shapes[i];
                    sff += w * shapes[i] * shapes[i];
                }
                let det = sw * sff - sf * sf;
                if det.abs() > 1e-20 {
                    let a_opt = (sw * syf - sf * sy) / det;
                    let b_opt = (sff * sy - sf * syf) / det;
                    if a_opt > 1e-10 {
                        params[log_a_idx] = a_opt.ln();
                        params[1] = b_opt;
                    } else {
                        params[log_a_idx] = saved_log_a;
                        params[1] = saved_b;
                    }
                } else {
                    params[log_a_idx] = saved_log_a;
                    params[1] = saved_b;
                }
            } else {
                // Simple weighted least squares: flux = a * shape
                // a_opt = sum(w_i * flux_i * shape_i) / sum(w_i * shape_i^2)
                let mut num = 0.0;
                let mut den = 0.0;
                for i in 0..n_obs {
                    if data.is_upper[i] || !shapes[i].is_finite() { continue; }
                    let w = 1.0 / (obs_var[i] + sigma_extra_sq);
                    num += w * data.flux[i] * shapes[i];
                    den += w * shapes[i] * shapes[i];
                }
                if den > 1e-20 && num / den > 1e-10 {
                    params[log_a_idx] = (num / den).ln();
                } else {
                    params[log_a_idx] = saved_log_a;
                }
            }
        }

        let mut preds = eval_model_batch(model, &params, &data.times);

        // MetzgerKN renormalization
        if model == ParametricModel::MetzgerKN {
            let max_pred = preds.iter().zip(data.is_upper.iter())
                .filter(|(_, is_up)| !**is_up)
                .map(|(p, _)| *p)
                .fold(f64::NEG_INFINITY, f64::max);
            if max_pred > 1e-10 && max_pred.is_finite() {
                let scale = (1.0 / max_pred).clamp(0.1, 10.0);
                for pred in preds.iter_mut() { *pred *= scale; }
            }
        }

        let se = params[se_idx].exp();
        let se_sq = se * se;
        let mut ll = 0.0;
        for i in 0..n_obs {
            let pred = preds[i];
            if !pred.is_finite() { continue; }
            let total_var = obs_var[i] + se_sq;
            if data.is_upper[i] {
                let z = (data.upper_flux[i] - pred) / total_var.sqrt();
                ll += log_normal_cdf(z);
            } else {
                let residual = data.flux[i] - pred;
                ll += -0.5 * (residual * residual / total_var
                    + (2.0 * std::f64::consts::PI * total_var).ln());
            }
        }

        t0_vals.push(t0);
        ll_vals.push(ll);

        if ll > best_ll {
            best_ll = ll;
            best_t0 = t0;
        }
    }

    // Profile width: where LL drops by 0.5 from peak (1-sigma for chi2 with 1 dof)
    let threshold = best_ll - 0.5;
    let mut lo_bound = t0_vals[0];
    let mut hi_bound = *t0_vals.last().unwrap();

    for i in 0..n_grid {
        if ll_vals[i] >= threshold {
            lo_bound = t0_vals[i];
            break;
        }
    }
    for i in (0..n_grid).rev() {
        if ll_vals[i] >= threshold {
            hi_bound = t0_vals[i];
            break;
        }
    }

    let profile_sigma = ((hi_bound - lo_bound) / 2.0).max(0.01);

    eprintln!(
        "    profile_t0: {:.2} -> {:.2} (sigma: {:.3} -> {:.3})",
        mu_t0, best_t0, sigma_t0, profile_sigma
    );

    result.mu[t0_idx] = best_t0;
    result.log_sigma[t0_idx] = profile_sigma.ln();
}


// ---------------------------------------------------------------------------
// Posterior sampling and prediction
// ---------------------------------------------------------------------------

pub struct PosteriorPrediction {
    pub times: Vec<f64>,
    pub mags_median: Vec<f64>,
    pub mags_lower: Vec<f64>,   // 16th percentile
    pub mags_upper: Vec<f64>,   // 84th percentile
    pub sample_times: Vec<f64>, 
    pub posterior_sample: Vec<Vec<f64>> // Piano plot
}


pub fn posterior_predict(
    model: ParametricModel,
    mu: &[f64],
    log_sigma: &[f64],
    times: &[f64],
    peak_flux: f64,
    n_posterior_samples: usize,
    zp: f64,
) -> PosteriorPrediction {
    let sub_sample = 10;
    let n_params = model.n_params();
    let n_times = times.len();

    // Draw posterior samples
    let mut all_mags: Vec<Vec<f64>> = vec![Vec::with_capacity(n_posterior_samples); n_times];

    for _ in 0..n_posterior_samples {
        // Sample parameters from q(theta) = N(mu, diag(sigma^2))
        let mut params = vec![0.0; n_params];
        for j in 0..n_params {
            let sigma = log_sigma[j].exp();
            let u1: f64 = rand::random::<f64>().max(1e-10);
            let u2: f64 = rand::random::<f64>();
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            params[j] = mu[j] + sigma * z;
        }

        // Evaluate model at all times (batch for sequential models)
        let flux_norms = eval_model_batch(model, &params, times);
        for (ti, flux_norm) in flux_norms.iter().enumerate() {
            let flux_abs = flux_norm * peak_flux;
            let mag = flux_to_mag(flux_abs.max(1e-12), zp);
            all_mags[ti].push(mag);
        }
    }

    // Compute percentiles
    let mut mags_median = Vec::with_capacity(n_times);
    let mut mags_lower = Vec::with_capacity(n_times);
    let mut mags_upper = Vec::with_capacity(n_times);

    for ti in 0..n_times {
        all_mags[ti].sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = all_mags[ti].len();
        let p16 = (n as f64 * 0.16) as usize;
        let p50 = n / 2;
        let p84 = (n as f64 * 0.84) as usize;

        mags_median.push(all_mags[ti][p50.min(n - 1)]);
        mags_lower.push(all_mags[ti][p16.min(n - 1)]);
        mags_upper.push(all_mags[ti][p84.min(n - 1)]);
    }

    let sample_times: Vec<f64> = times.iter().step_by(sub_sample).copied().collect();
    let n_sample_times = sample_times.len();
    let mut all_mags_sample: Vec<Vec<f64>> = vec![Vec::with_capacity(n_posterior_samples); n_sample_times];

    for _ in 0..n_posterior_samples {
        // Sample parameters from q(theta) = N(mu, diag(sigma^2))
        let mut params = vec![0.0; n_params];
        for j in 0..n_params {
            let sigma = log_sigma[j].exp();
            let u1: f64 = rand::random::<f64>().max(1e-10);
            let u2: f64 = rand::random::<f64>();
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            params[j] = mu[j] + sigma * z;
        }

        // Evaluate model at all times (batch for sequential models)
        let flux_norms = eval_model_batch(model, &params, &sample_times);
        for (ti, flux_norm) in flux_norms.iter().enumerate() {
            let flux_abs = flux_norm * peak_flux;
            let mag = flux_to_mag(flux_abs.max(1e-12), zp);
            all_mags_sample[ti].push(mag);
        }
    }

    PosteriorPrediction {
        times: times.to_vec(),
        mags_median,
        mags_lower,
        mags_upper,
        sample_times,
        posterior_sample: all_mags_sample
    }
}

// ---------------------------------------------------------------------------
// Fitting
// ---------------------------------------------------------------------------

pub struct FitResult {
    pub model: ParametricModel,
    pub mu: Vec<f64>,        // variational means (unconstrained space)
    pub log_sigma: Vec<f64>, // log of variational stds (calibrated)
    pub nll: f64,
    pub elbo: f64,           // final ELBO estimate
}

/// ------------------------------------------------------------------------
/// Fit only amplitude parameters for every model except MetzgerKN
/// -------------------------------------------------------------------------

pub fn fit_amplitude_only(
    model: ParametricModel,
    ref_params: &[f64],
    ref_log_sigma: &[f64],
    data: &BandFitData,
) -> FitResult {
    let has_baseline = matches!(model, ParametricModel::Bazin | ParametricModel::Tde);
    let n_params = model.n_params();

    let se_sq = ref_params[model.sigma_extra_idx()].exp().powi(2);
    let weights: Vec<f64> = data
        .flux_err
        .iter()
        .map(|e| 1.0 / (e * e + 1e-10 + se_sq))
        .collect();

    let mut params = ref_params.to_vec();
    params[0] = 0.0;
    if has_baseline { params[1] = 0.0; }

    let shapes = eval_model_batch(model, &params, &data.times);
    let valid_indices: Vec<usize> = (0..data.times.len())
        .filter(|&i| !data.is_upper[i] && shapes[i].is_finite())
        .collect();

    let mut log_sigma = ref_log_sigma.to_vec();

    let solve_amplitude = |shapes: &[f64]| -> Option<(f64, f64)> {
        let (mut sff, mut num) = (0.0, 0.0);
        for &i in &valid_indices {
            let (w, f, s) = (weights[i], data.flux[i], shapes[i]);
            sff += w * s * s;
            num += w * f * s;
        }
        if sff > 1e-20 && num / sff > 1e-10 { Some((num / sff, sff)) } else { None }
    };

    let solve_amplitude_baseline = |shapes: &[f64]| -> Option<(f64, f64, f64, f64, f64, f64)> {
        let (mut sw, mut sy, mut sf, mut syf, mut sff) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for &i in &valid_indices {
            let (w, f, s) = (weights[i], data.flux[i], shapes[i]);
            sw += w; sy += w * f; sf += w * s; syf += w * f * s; sff += w * s * s;
        }
        let det = sw * sff - sf * sf;
        let a = (sw * syf - sf * sy) / det;
        let b = (sff * sy - sf * syf) / det;
        if det.abs() > 1e-20 && a > 1e-10 { Some((a, b, det, sw, sf, sff)) } else { None }
    };

    let start_idx = if has_baseline { 2 } else { 1 };

    let propagate_shape_var = |a_opt: f64, current_params: &mut [f64]| -> f64 {
        let mut var_shape = 0.0;
        for j in start_idx..n_params {
            if ref_log_sigma[j].is_nan() { continue; }
            let ref_sigma_j = ref_log_sigma[j].exp();
            
            let mut params_hi = current_params.to_vec();
            params_hi[j] += ref_sigma_j;
            let shapes_hi = eval_model_batch(model, &params_hi, &data.times);

            let a_hi = if has_baseline {
                solve_amplitude_baseline(&shapes_hi).map(|(a, _, _, _, _, _)| a)
            } else {
                solve_amplitude(&shapes_hi).map(|(a, _)| a)
            };
            if let Some(a_hi) = a_hi {
                let d_log_a = (a_hi - a_opt) / (a_opt * ref_sigma_j);
                var_shape += d_log_a * d_log_a * ref_sigma_j * ref_sigma_j;
            }
        }
        var_shape
    };

    let (mut final_sw, mut final_sf, mut final_sff) = (0.0, 0.0, 0.0);
    let a_opt_final: f64;
    let mut b_opt_final = 0.0;

    if has_baseline {
        if let Some((a_opt, b_opt, det, sw, sf, sff)) = solve_amplitude_baseline(&shapes) {
            final_sw = sw; final_sf = sf; final_sff = sff;
            a_opt_final = a_opt; b_opt_final = b_opt;
            
            let var_data = sw / (det * a_opt * a_opt);
            let var_shape = propagate_shape_var(a_opt, &mut params);
            params[0] = a_opt.ln();
            params[1] = b_opt;
            log_sigma[0] = (var_data + var_shape).sqrt().ln().clamp(-6.0, 2.0);
            log_sigma[1] = (sff / det).sqrt().ln().clamp(-6.0, 2.0);
        } else {
            params[0] = ref_params[0];
            params[1] = ref_params[1];
            a_opt_final = params[0].exp();
            b_opt_final = params[1];
        }
    } else {
        if let Some((a_opt, sff)) = solve_amplitude(&shapes) {
            final_sff = sff;
            a_opt_final = a_opt;
            
            let var_data = 1.0 / (sff * a_opt * a_opt);
            let var_shape = propagate_shape_var(a_opt, &mut params);
            params[0] = a_opt.ln();
            log_sigma[0] = (var_data + var_shape).sqrt().ln().clamp(-6.0, 2.0);
        } else {
            params[0] = ref_params[0];
            a_opt_final = params[0].exp();
        }
    }

    let mut nll_sum = 0.0;
    let n = valid_indices.len();

    for &i in &valid_indices {
        let w = weights[i];
        let pred = a_opt_final * shapes[i] + b_opt_final;
        let residual = data.flux[i] - pred;
        nll_sum += 0.5 * (residual * residual * w - w.ln() + std::f64::consts::TAU.ln()); 
    }

    let nll = if n > 0 { nll_sum / n as f64 } else { f64::NAN };

    let elbo = if n > 0 {
        let free_entropy = if has_baseline {
            let det = final_sw * final_sff - final_sf * final_sf;
            if det > 1e-20 {
                1.0 + std::f64::consts::TAU.ln() - 0.5 * det.ln()
            } else {
                f64::NEG_INFINITY
            }
        } else {
            if final_sff > 1e-20 {
                0.5 * (1.0 + (std::f64::consts::TAU / final_sff)).ln()
            } else {
                f64::NEG_INFINITY
            }
        };

        let shape_entropy: f64 = (start_idx..n_params)
            .filter(|&j| !ref_log_sigma[j].is_nan())
            .map(|j| 0.5 * std::f64::consts::TAU.ln() + ref_log_sigma[j])
            .sum();

        (-nll_sum + free_entropy + shape_entropy) / n as f64
    } else {
        f64::NEG_INFINITY
    };

    FitResult {
        model,
        mu: params,
        log_sigma,
        nll,
        elbo,
    }
}