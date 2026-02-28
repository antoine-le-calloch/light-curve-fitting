// ---------------------------------------------------------------------------
// PSO cost function for quick model selection
// ---------------------------------------------------------------------------

use argmin::core::{CostFunction, Error as ArgminError, Executor, State};
use argmin::solver::particleswarm::ParticleSwarm;
use std::cell::RefCell;

use crate::models::{ParametricModel, eval_model_batch_into};
use crate::approx_helper::{log_normal_cdf, linspace};
use crate::svi::{BandFitData};


#[derive(Clone)]
pub struct PsoCost<'a> {
    pub times: &'a [f64],
    pub flux: &'a [f64],
    pub flux_err: &'a [f64],
    pub is_upper: &'a [bool],
    pub upper_flux: &'a [f64],
    pub flux_err_sq: Vec<f64>,
    pub det_indices: Vec<usize>, 
    pub upper_indices: Vec<usize>,
    pub preds_buf: RefCell<Vec<f64>>,
    pub model: ParametricModel,
}

impl<'a> PsoCost<'a> {
    pub fn new(
        times: &'a [f64],
        flux: &'a [f64],
        flux_err: &'a [f64],
        is_upper: &'a [bool],
        upper_flux: &'a [f64],
        model: ParametricModel,
    ) -> Self {
        let flux_err_sq = flux_err.iter().map(|e| e * e).collect();
        let det_indices = (0..times.len()).filter(|&i| !is_upper[i]).collect();
        let upper_indices = (0..times.len()).filter(|&i| is_upper[i]).collect();
        let preds_buf = RefCell::new(vec![0.0; times.len()]);
        Self {
            times,
            flux,
            flux_err,
            is_upper,
            upper_flux,
            flux_err_sq,
            det_indices,
            upper_indices,
            model,
            preds_buf,
        }
    }
}

impl CostFunction for PsoCost<'_> {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, p: &Self::Param) -> Result<Self::Output, ArgminError> {
        let se_idx = self.model.sigma_extra_idx();
        let sigma_extra = p[se_idx].exp();
        let sigma_extra_sq = sigma_extra * sigma_extra;

        let mut preds = self.preds_buf.borrow_mut();
        eval_model_batch_into(self.model, p, self.times, &mut preds);

        // Renormalize MetzgerKN: model peaks at phase~0.01d but observations
        // are normalized by max(observed flux) which occurs later.
        // Clamp scale factor to [0.1, 10.0] to prevent numerical instability.
        if self.model == ParametricModel::MetzgerKN {
            let max_pred = self.det_indices.iter()
                .map(|&i| preds[i])
                .fold(f64::NEG_INFINITY, f64::max);
            if max_pred > 1e-10 && max_pred.is_finite() {
                let scale = (1.0 / max_pred).clamp(0.1, 10.0);
                for pred in preds.iter_mut() { *pred *= scale; }
            }
        }

        let n = self.times.len().max(1) as f64;
        let mut neg_ll = 0.0;

        for &i in &self.det_indices {
            let pred = preds[i];
            if !pred.is_finite() { return Ok(1e99); }
            let total_var = self.flux_err_sq[i] + sigma_extra_sq + 1e-10;
            let diff = pred - self.flux[i];
            neg_ll += diff * diff / total_var + total_var.ln();
        }

        for &i in &self.upper_indices {
            let pred = preds[i];
            if !pred.is_finite() { return Ok(1e99); }
            let total_var = self.flux_err_sq[i] + sigma_extra_sq + 1e-10;
            let z = (self.upper_flux[i] - pred) / total_var.sqrt();
            neg_ll -= log_normal_cdf(z);
        }
        Ok(neg_ll / n)
    }
}

// ---------------------------------------------------------------------------
// Profile likelihood for t0
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct FixedT0PsoCost<'a> {
    inner: PsoCost<'a>,
    t0: f64,
    t0_idx: usize,
}

impl CostFunction for FixedT0PsoCost<'_> {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, p: &Self::Param) -> Result<Self::Output, ArgminError> {
        let mut full = Vec::with_capacity(p.len() + 1);
        for (i, &val) in p.iter().enumerate() {
            if i == self.t0_idx {
                full.push(self.t0);
            }
            full.push(val);
        }
        if self.t0_idx >= p.len() {
            full.push(self.t0);
        }
        self.inner.cost(&full)
    }
}

fn pso_bounds_no_t0(model: ParametricModel, reference_params: Option<&[f64]>, rf: f64) -> (Vec<f64>, Vec<f64>) {
    let (mut lower, mut upper) = pso_bounds(model, reference_params, rf);
    let idx = model.t0_idx();
    lower.remove(idx);
    upper.remove(idx);
    (lower, upper)
}

/// Two-stage grid search over t0 (coarse 10 + fine 5 points).
/// For each candidate t0, optimize all other parameters via PSO.
/// Returns improved (params, cost) or the original if no improvement found.
pub fn profile_t0_search(
    data: &BandFitData,
    model: ParametricModel,
    pilot_params: &[f64],
    pilot_cost: f64,
    rf: f64
) -> (Vec<f64>, f64) {
    let t0_idx = model.t0_idx();
    let pilot_t0 = pilot_params[t0_idx];
    let t_first = data.times.iter().cloned().fold(f64::INFINITY, f64::min);
    let t0_min = (pilot_t0 - 5.0).max(t_first - 10.0);
    let t0_max = pilot_t0 + 5.0;

    let run_at_t0 = |t0: f64| -> (Vec<f64>, f64) {
        let (lower, upper) = pso_bounds_no_t0(model, Some(pilot_params), rf);
        let inner = PsoCost::new(
            &data.times,
            &data.flux,
            &data.flux_err,
            &data.is_upper,
            &data.upper_flux,
            model,
        );
        let problem = FixedT0PsoCost { inner, t0, t0_idx };
        let solver = ParticleSwarm::new((lower, upper), 200);
        match Executor::new(problem, solver)
            .configure(|state| state.max_iters(300))
            .run()
        {
            Ok(res) => {
                let best = res.state().get_best_param().unwrap();
                let cost = res.state().get_cost();
                let mut full = Vec::with_capacity(best.position.len() + 1);
                for (i, &val) in best.position.iter().enumerate() {
                    if i == t0_idx {
                        full.push(t0);
                    }
                    full.push(val);
                }
                if t0_idx >= best.position.len() {
                    full.push(t0);
                }
                (full, cost)
            }
            Err(_) => (vec![], f64::INFINITY),
        }
    };

    let mut best_params = pilot_params.to_vec();
    let mut best_cost = pilot_cost;
    let mut best_t0 = pilot_t0;

    // Coarse grid: 10 points
    for &t0 in &linspace(t0_min, t0_max, 10) {
        let (params, cost) = run_at_t0(t0);
        if cost < best_cost && !params.is_empty() {
            best_cost = cost;
            best_params = params;
            best_t0 = t0;
        }
    }

    // Fine grid: 5 points around best ± 0.5 days
    let fine_min = (best_t0 - 0.5).max(t0_min);
    let fine_max = (best_t0 + 0.5).min(t0_max);
    for &t0 in &linspace(fine_min, fine_max, 5) {
        let (params, cost) = run_at_t0(t0);
        if cost < best_cost && !params.is_empty() {
            best_cost = cost;
            best_params = params;
        }
    }

    if best_cost < pilot_cost {
        let new_t0 = best_params[t0_idx];
        eprintln!(
            "    profile_t0: cost {:.4} -> {:.4}, t0 {:.2} -> {:.2}",
            pilot_cost, best_cost, pilot_t0, new_t0
        );
    }

    (best_params, best_cost)
}

/// PSO model selection: try models one at a time in priority order,
/// stop as soon as one fits well enough (cost < EARLY_STOP_THRESHOLD).
///
/// Order (cheapest/broadest first):
///   Bazin → Arnett → Tde → Afterglow → Villar → Magnetar → ShockCooling → MetzgerKN
///
/// Returns (best_model, best_params, best_cost).
pub fn pso_model_select(data: &BandFitData) -> (ParametricModel, Vec<f64>, f64) {
    const EARLY_STOP: f64 = -3.0;
    let models: &[ParametricModel] = &[
        ParametricModel::Bazin,
        ParametricModel::Arnett,
        ParametricModel::Tde,
        ParametricModel::Afterglow,
        ParametricModel::Villar,
        ParametricModel::Magnetar,
        ParametricModel::ShockCooling,
        ParametricModel::MetzgerKN,
    ];

    let mut best_model = ParametricModel::Bazin;
    let mut best_params = vec![];
    let mut best_chi2 = f64::INFINITY;

    for &model in models {
        let (lower, upper) = pso_bounds(model, None, 1.0);
        let problem = PsoCost::new(
            &data.times,
            &data.flux,
            &data.flux_err,
            &data.is_upper,
            &data.upper_flux,
            model,
        );
        let solver = ParticleSwarm::new((lower, upper), 200);
        let res = Executor::new(problem, solver)
            .configure(|state| state.max_iters(300))
            .run();
        match res {
            Ok(res) => {
                let chi2 = res.state().get_cost();
                if chi2 < best_chi2 {
                    best_chi2 = chi2;
                    best_model = model;
                    best_params = res.state().get_best_param().unwrap().position.clone();
                }
            }
            Err(e) => {
                eprintln!("  PSO error for {}: {}", model.name(), e);
            }
        }
        // Early stop: if current best is good enough, don't try more models
        if best_chi2 < EARLY_STOP {
            break;
        }
    }

    (best_model, best_params, best_chi2)
}

/// Per-model Gaussian prior: returns (center, half_width) for each parameter.
/// The SVI log-prior is N(center, half_width^2) for each param.
/// For phenomenological models, wide priors (center=0, width=2).
/// For MetzgerKN, tight priors from NMMA Me2017.prior.
pub fn prior_params(model: ParametricModel) -> Vec<(f64, f64)> {
    match model {
        ParametricModel::Bazin => {
            // log_a, b, t0, log_tau_rise, log_tau_fall, log_sigma_extra
            vec![(0.0, 2.0), (0.0, 2.0), (0.0, 200.0), (0.0, 2.0), (0.0, 2.0), (0.0, 2.0)]
        }
        ParametricModel::Villar => {
            vec![(0.0, 2.0), (0.0, 2.0), (0.0, 200.0), (0.0, 2.0), (0.0, 2.0), (0.0, 2.0), (0.0, 2.0)]
        }
        ParametricModel::MetzgerKN => {
            // Tight priors from NMMA: center of prior range, width = half-range
            // log10_mej: U[-3, -0.5] → center=-1.75, width=1.25
            // log10_vej: U[-2, -0.5] → center=-1.25, width=0.75
            // log10_kappa_r: U[-1, 2] → center=0.5, width=1.5
            // t0: U[-2, 1] → center=-0.5, width=1.5
            // log_sigma_extra: wide
            vec![(-1.75, 1.25), (-1.25, 0.75), (0.5, 1.5), (-0.5, 1.5), (0.0, 2.0)]
        }
        ParametricModel::Tde => {
            // log_a, b, t0, log_tau_rise, log_tau_fall, alpha, log_sigma_extra
            // alpha centered at 5/3 (TDE theoretical), width 1.0
            vec![(0.0, 2.0), (0.0, 2.0), (0.0, 200.0), (0.0, 2.0), (0.0, 2.0), (1.67, 1.0), (0.0, 2.0)]
        }
        ParametricModel::Arnett => {
            // log_a, t0, log_tau_m, logit_f, log_sigma_extra
            // tau_m ~10 days typical for SNe
            vec![(0.0, 2.0), (0.0, 200.0), (2.3, 1.0), (0.0, 2.0), (0.0, 2.0)]
        }
        ParametricModel::Magnetar => {
            // log_a, t0, log_tau_sd, log_tau_diff, log_sigma_extra
            vec![(0.0, 2.0), (0.0, 200.0), (3.0, 1.5), (2.3, 1.0), (0.0, 2.0)]
        }
        ParametricModel::ShockCooling => {
            // log_a, t0, n, log_tau_tr, log_sigma_extra
            // n ~ 0.5-1.0 typical for shock cooling
            vec![(0.0, 2.0), (0.0, 200.0), (0.5, 1.0), (1.0, 2.0), (0.0, 2.0)]
        }
        ParametricModel::Afterglow => {
            // log_a, t0, log_t_b, alpha1, alpha2, log_sigma_extra
            // alpha1 ~ 0.8 (pre-break, shallow decay), alpha2 ~ 2.0 (post-break, steep)
            vec![(0.0, 2.0), (0.0, 200.0), (1.0, 2.0), (0.8, 1.0), (2.0, 1.0), (0.0, 2.0)]
        }
    }
}

pub fn pso_bounds(model: ParametricModel, base: Option<&[f64]>, rf: f64) -> (Vec<f64>, Vec<f64>) {
    match model {
        ParametricModel::Bazin => {
            // log_a, b, t0, log_tau_rise, log_tau_fall, log_sigma_extra
            let mut lower = vec![-3.0, -1.0, -100.0, -2.0, -2.0, -5.0];
            let mut upper = vec![3.0, 1.0, 100.0, 5.0, 6.0, 0.0];
            if let Some(b) = base {
                let span = [4.0, 0.5*rf, 0.01, 1.75*rf, 2.0*rf, 1.25*rf];
                for i in 0..b.len() {
                    lower[i] = (b[i] - span[i]).max(lower[i]);
                    upper[i] = (b[i] + span[i]).min(upper[i]);
                }
            }
            (lower, upper)
        }
        ParametricModel::Villar => {
            // log_a, beta, log_gamma, t0, log_tau_rise, log_tau_fall, log_sigma_extra
            let mut lower = vec![-3.0, -0.05, -3.0, -100.0, -2.0, -2.0, -5.0];
            let mut upper = vec![3.0, 0.1, 5.0, 100.0, 5.0, 7.0, 0.0];
            if let Some(b) = base {
                let span = [4.0, 0.025*rf, 2.0*rf, 0.01, 1.75*rf, 2.25*rf, 1.25*rf];
                for i in 0..b.len() {
                    lower[i] = (b[i] - span[i]).max(lower[i]);
                    upper[i] = (b[i] + span[i]).min(upper[i]);
                }
            }
            (lower, upper)
        }
        ParametricModel::MetzgerKN => {
            // log10_mej, log10_vej, log10_kappa_r, t0, log_sigma_extra
            // Bounds from NMMA Me2017.prior (physically motivated)
            let mut lower = vec![-3.0, -2.0, -1.0, -2.0, -5.0];
            let mut upper = vec![-0.5, -0.5,  2.0,  1.0,  0.0];
            if let Some(b) = base {
                let span = [1.25, 1.0*rf, 1.5*rf, 0.01, 1.25*rf];
                for i in 0..b.len() {
                    lower[i] = (b[i] - span[i]).max(lower[i]);
                    upper[i] = (b[i] + span[i]).min(upper[i]);
                }
            }
            (lower, upper)
        }
        ParametricModel::Tde => {
            // log_a, b, t0, log_tau_rise, log_tau_fall, alpha, log_sigma_extra
            let mut lower = vec![-3.0, -1.0, -100.0, -2.0, -1.0, 0.5, -5.0];
            let mut upper = vec![ 3.0,  1.0,  100.0,  5.0,  6.0, 4.0,  0.0];
            if let Some(b) = base {
                let span = [4.0, 0.5*rf, 0.01, 1.75*rf, 1.75*rf, 0.875*rf, 1.25*rf];
                for i in 0..b.len() {
                    lower[i] = (b[i] - span[i]).max(lower[i]);
                    upper[i] = (b[i] + span[i]).min(upper[i]);
                }
            }
            (lower, upper)
        }
        ParametricModel::Arnett => {
            // log_a, t0, log_tau_m, logit_f, log_sigma_extra
            let mut lower = vec![-3.0, -100.0, 0.5, -3.0, -5.0];
            let mut upper = vec![ 3.0,  100.0, 4.5,  3.0,  0.0];
            if let Some(b) = base {
                let span = [4.0, 0.01, 1.0*rf, 1.5*rf, 1.25*rf];
                for i in 0..b.len() {
                    lower[i] = (b[i] - span[i]).max(lower[i]);
                    upper[i] = (b[i] + span[i]).min(upper[i]);
                }
            }
            (lower, upper)
        }
        ParametricModel::Magnetar => {
            // log_a, t0, log_tau_sd, log_tau_diff, log_sigma_extra
            let mut lower = vec![-3.0, -100.0, 0.0, 0.5, -5.0];
            let mut upper = vec![ 3.0,  100.0, 6.0, 4.5,  0.0];
            if let Some(b) = base {
                let span = [4.0, 0.01, 1.5*rf, 1.0*rf, 1.25*rf];
                for i in 0..b.len() {
                    lower[i] = (b[i] - span[i]).max(lower[i]);
                    upper[i] = (b[i] + span[i]).min(upper[i]);
                }
            }
            (lower, upper)
        }
        ParametricModel::ShockCooling => {
            // log_a, t0, n, log_tau_tr, log_sigma_extra
            let mut lower = vec![-3.0, -100.0, 0.1, -1.0, -5.0];
            let mut upper = vec![ 3.0,  100.0, 3.0,  4.0,  0.0];
            if let Some(b) = base {
                let span = [4.0, 0.01, 0.75*rf, 1.25*rf, 1.25*rf];
                for i in 0..b.len() {
                    lower[i] = (b[i] - span[i]).max(lower[i]);
                    upper[i] = (b[i] + span[i]).min(upper[i]);
                }
            }
            (lower, upper)
        }
        ParametricModel::Afterglow => {
            // log_a, t0, log_t_b, alpha1, alpha2, log_sigma_extra
            let mut lower = vec![-3.0, -100.0, -2.0, -2.0, 0.5, -5.0];
            let mut upper = vec![ 3.0,  100.0,  6.0,  3.0, 5.0,  0.0];
            if let Some(b) = base {
                let span = [4.0, 0.01, 2.0*rf, 1.25*rf, 1.20*rf, 1.25*rf];
                for i in 0..b.len() {
                    lower[i] = (b[i] - span[i]).max(lower[i]);
                    upper[i] = (b[i] + span[i]).min(upper[i]);
                }
            }
            (lower, upper)
        }
    }
}
