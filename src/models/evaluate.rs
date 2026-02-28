use super::{bazin, villar, tde, arnett, magnetar, shockcooling, afterglow, metzger_kn};
use super::ParametricModel;

#[inline]
pub fn eval_model(model: ParametricModel, params: &[f64], t: f64) -> f64 {
    match model {
        ParametricModel::Bazin => bazin::flux(params, t),
        ParametricModel::Villar => villar::flux(params, t),
        ParametricModel::Tde => tde::flux(params, t),
        ParametricModel::Arnett => arnett::flux(params, t),
        ParametricModel::Magnetar => magnetar::flux(params, t),
        ParametricModel::ShockCooling => shockcooling::flux(params, t),
        ParametricModel::Afterglow => afterglow::flux(params, t),
        ParametricModel::MetzgerKN => panic!("MetzgerKN requires batch evaluation"),
    }
}

#[inline]
pub fn eval_model_grad(model: ParametricModel, params: &[f64], t: f64, out: &mut [f64]) {
    match model {
        ParametricModel::Bazin => bazin::flux_grad(params, t, out),
        ParametricModel::Villar => villar::flux_grad(params, t, out),
        ParametricModel::Tde => tde::flux_grad(params, t, out),
        ParametricModel::Arnett => arnett::flux_grad(params, t, out),
        ParametricModel::Magnetar=> magnetar::flux_grad(params, t, out),
        ParametricModel::ShockCooling => shockcooling::flux_grad(params, t, out),
        ParametricModel::Afterglow => afterglow::flux_grad(params, t, out),
        ParametricModel::MetzgerKN => panic!("MetzgerKN requires batch evaluation"),
    }
}

// ---------------------------------------------------------------------------
// Batch evaluation dispatch (works for all models)
// ---------------------------------------------------------------------------

/// Evaluate model at all observation times. For pointwise models this just
/// loops; for MetzgerKN it runs the full integration.
#[inline]
pub fn eval_model_batch(model: ParametricModel, params: &[f64], times: &[f64]) -> Vec<f64> {
    if model.is_sequential() {
        metzger_kn::eval_batch(params, times)
    } else {
        times.iter().map(|&t| eval_model(model, params, t)).collect()
    }
}

#[inline]
pub fn eval_model_batch_into(model: ParametricModel, params: &[f64], times: &[f64], out: &mut Vec<f64>) {
    out.clear();
    if model.is_sequential() {
        metzger_kn::eval_batch_into(params, times, out);
    } else {
        out.extend(times.iter().map(|&t| eval_model(model, params, t)));
    }
}