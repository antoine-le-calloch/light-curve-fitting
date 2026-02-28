mod bazin;
mod villar;
mod tde;
mod arnett;
mod magnetar;
mod shockcooling;
mod afterglow;
mod metzger_kn;
mod evaluate;

pub use evaluate::{eval_model, eval_model_grad, eval_model_batch, eval_model_batch_into}; 
pub use metzger_kn::{eval_batch as metzger_kn_eval_batch, grad_batch_into as metzger_kn_grad_batch_into};


// ---------------------------------------------------------------------------
// Model definitions
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ParametricModel {
    Bazin,
    Villar,
    MetzgerKN,
    Tde,
    Arnett,
    Magnetar,
    ShockCooling,
    Afterglow,
}

impl ParametricModel {
    pub fn n_params(self) -> usize {
        match self {
            ParametricModel::Bazin => 6,         // log_a, b, t0, log_tau_rise, log_tau_fall, log_sigma_extra
            ParametricModel::Villar => 7,        // log_a, beta, log_gamma, t0, log_tau_rise, log_tau_fall, log_sigma_extra
            ParametricModel::MetzgerKN => 5,     // log10_mej, log10_vej, log10_kappa_r, t0, log_sigma_extra
            ParametricModel::Tde => 7,           // log_a, b, t0, log_tau_rise, log_tau_fall, alpha, log_sigma_extra
            ParametricModel::Arnett => 5,        // log_a, t0, log_tau_m, logit_f, log_sigma_extra
            ParametricModel::Magnetar => 5,      // log_a, t0, log_tau_sd, log_tau_diff, log_sigma_extra
            ParametricModel::ShockCooling => 5,  // log_a, t0, n, log_tau_tr, log_sigma_extra
            ParametricModel::Afterglow => 6,    // log_a, t0, log_t_b, alpha1, alpha2, log_sigma_extra
        }
    }

    /// Index of log_sigma_extra in the parameter vector for this model.
    pub fn sigma_extra_idx(self) -> usize {
        match self {
            ParametricModel::Bazin => 5,
            ParametricModel::Villar => 6,
            ParametricModel::MetzgerKN => 4,
            ParametricModel::Tde => 6,
            ParametricModel::Arnett => 4,
            ParametricModel::Magnetar => 4,
            ParametricModel::ShockCooling => 4,
            ParametricModel::Afterglow => 5,
        }
    }

    pub fn param_names(self) -> Vec<&'static str> {
        match self {
            ParametricModel::Bazin => vec!["log_a", "b", "t0", "log_tau_rise", "log_tau_fall", "log_sigma_extra"],
            ParametricModel::Villar => vec!["log_a", "beta", "log_gamma", "t0", "log_tau_rise", "log_tau_fall", "log_sigma_extra"],
            ParametricModel::MetzgerKN => vec!["log10_mej", "log10_vej", "log10_kappa_r", "t0", "log_sigma_extra"],
            ParametricModel::Tde => vec!["log_a", "b", "t0", "log_tau_rise", "log_tau_fall", "alpha", "log_sigma_extra"],
            ParametricModel::Arnett => vec!["log_a", "t0", "log_tau_m", "logit_f", "log_sigma_extra"],
            ParametricModel::Magnetar => vec!["log_a", "t0", "log_tau_sd", "log_tau_diff", "log_sigma_extra"],
            ParametricModel::ShockCooling => vec!["log_a", "t0", "n", "log_tau_tr", "log_sigma_extra"],
            ParametricModel::Afterglow => vec!["log_a", "t0", "log_t_b", "alpha1", "alpha2", "log_sigma_extra"],
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ParametricModel::Bazin => "Bazin",
            ParametricModel::Villar => "Villar",
            ParametricModel::MetzgerKN => "MetzgerKN",
            ParametricModel::Tde => "Tde",
            ParametricModel::Arnett => "Arnett",
            ParametricModel::Magnetar => "Magnetar",
            ParametricModel::ShockCooling => "ShockCooling",
            ParametricModel::Afterglow => "Afterglow",
        }
    }

    /// Index of t0 in the parameter vector for this model.
    pub fn t0_idx(self) -> usize {
        match self {
            ParametricModel::Bazin => 2,        // log_a, b, t0, ...
            ParametricModel::Villar => 3,       // log_a, beta, log_gamma, t0, ...
            ParametricModel::MetzgerKN => 3,    // log10_mej, log10_vej, log10_kappa_r, t0, ...
            ParametricModel::Tde => 2,          // log_a, b, t0, ...
            ParametricModel::Arnett => 1,       // log_a, t0, ...
            ParametricModel::Magnetar => 1,     // log_a, t0, ...
            ParametricModel::ShockCooling => 1, // log_a, t0, ...
            ParametricModel::Afterglow => 1,    // log_a, t0, ...
        }
    }

    /// Whether this model requires batch (whole-lightcurve) evaluation.
    pub fn is_sequential(self) -> bool {
        matches!(self, ParametricModel::MetzgerKN)
    }
}

