use crate::models::{ParametricModel, eval_model_batch_into};
use crate::approx_helper::{log_normal_cdf};

pub fn param_lbfgs_refine(
    params: &[f64],
    times: &[f64],
    flux: &[f64],
    flux_err: &[f64],
    is_upper: &[bool],
    model: ParametricModel,
) -> (Vec<f64>, f64) {
    let n = params.len();
    let (lower, upper) = crate::pso::pso_bounds(model, None, 1.0);

    let nll = |x: &[f64]| -> f64 {
        neg_log_likelihood(x, times, flux, flux_err, is_upper, model)
    };

    let h_vec: Vec<f64> = (0..n)
        .map(|i| 1e-4 * (upper[i] - lower[i]).max(1e-6))
        .collect();

    let grad = |x: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|i| {
                let h = h_vec[i];
                let mut xp = x.to_vec();
                let mut xm = x.to_vec();
                xp[i] += h;
                xm[i] -= h;
                (nll(&xp) - nll(&xm)) / (2.0 * h)
            })
            .collect()
    };

    let project = |x: &mut Vec<f64>| {
        for i in 0..n {
            x[i] = x[i].clamp(lower[i], upper[i]);
        }
    };

    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };

    let norm = |a: &[f64]| -> f64 { dot(a, a).sqrt() };

    const M: usize = 10;      // history size
    const MAX_ITER: usize = 150;
    const GTOL: f64 = 1e-8;
    const C1: f64 = 1e-4;     // Armijo sufficient-decrease constant
    const MAX_LS: usize = 30;  // max backtracking steps

    let mut s_buf: Vec<Vec<f64>> = Vec::with_capacity(M);
    let mut y_buf: Vec<Vec<f64>> = Vec::with_capacity(M);
    let mut rho_buf: Vec<f64> = Vec::with_capacity(M);

    let mut x = params.to_vec();
    project(&mut x);

    let f0_orig = nll(&x);
    let mut fx = f0_orig;

    let mut gx = grad(&x);

    let mut best_x = x.clone();
    let mut best_fx = fx;

    for iter in 0..MAX_ITER {
        if norm(&gx) < GTOL {
            break;
        }

        let k = s_buf.len();
        let mut q = gx.clone();
        let mut alpha_buf = vec![0.0f64; k];

        for i in (0..k).rev() {
            alpha_buf[i] = rho_buf[i] * dot(&s_buf[i], &q);
            for j in 0..n {
                q[j] -= alpha_buf[i] * y_buf[i][j];
            }
        }

        let gamma = if k > 0 {
            let sy = dot(&s_buf[k - 1], &y_buf[k - 1]);
            let yy = dot(&y_buf[k - 1], &y_buf[k - 1]);
            if sy > 1e-14 && yy > 1e-14 { sy / yy } else { 1.0 }
        } else {
            1.0
        };
        
        let mut r: Vec<f64> = q.iter().map(|v| v * gamma).collect();

        for i in 0..k {
            let beta = rho_buf[i] * dot(&y_buf[i], &r);
            let diff = alpha_buf[i] - beta;
            for j in 0..n {
                r[j] += s_buf[i][j] * diff;
            }
        }

        let direction: Vec<f64> = r.iter().map(|v| -v).collect();

        let direction = if dot(&direction, &gx) < 0.0 {
            direction
        } else {
            gx.iter().map(|v| -v).collect()
        };

        let slope = dot(&gx, &direction); 
        let mut step = 1.0f64;
        let mut x_new = x.clone();

        let mut ls_success = false;
        for _ in 0..MAX_LS {
            x_new = x.iter().zip(&direction).map(|(xi, di)| xi + step * di).collect();
            project(&mut x_new);

            let fx_new = nll(&x_new);
            if fx_new.is_finite() && fx_new < 1e50 {
                if fx_new <= fx + C1 * step * slope {
                    ls_success = true;
                    if fx_new < best_fx {
                        best_fx = fx_new;
                        best_x = x_new.clone();
                    }
                    break;
                }
            }
            step *= 0.5;
        }

        if !ls_success {
            step = 1e-6;
            x_new = x.iter().zip(&direction).map(|(xi, di)| xi + step * di).collect();
            project(&mut x_new);
        }

        let s_new: Vec<f64> = x_new.iter().zip(&x).map(|(a, b)| a - b).collect();
        let gx_new = grad(&x_new);
        let y_new: Vec<f64> = gx_new.iter().zip(&gx).map(|(a, b)| a - b).collect();

        let sy = dot(&s_new, &y_new);
        if sy > 1e-10 * dot(&y_new, &y_new) {
            if s_buf.len() == M {
                s_buf.remove(0);
                y_buf.remove(0);
                rho_buf.remove(0);
            }
            s_buf.push(s_new);
            y_buf.push(y_new);
            rho_buf.push(1.0 / sy);
        }

        x = x_new;
        fx = nll(&x);
        gx = gx_new;

        if iter % 20 == 0 {
            println!("    polish [{:>3}]: NLL={:.6}  |g|={:.2e}", iter, fx, norm(&gx));
        }
    }

    println!(
        "    polish done: NLL {:.6} -> {:.6}  (Δ={:.2e})",
        f0_orig,
        best_fx,
        best_fx - f0_orig
    );

    if best_fx < f0_orig && best_fx.is_finite() {
        (best_x, best_fx)
    } else {
        (params.to_vec(), f0_orig)
    }
}

fn neg_log_likelihood(
    params: &[f64],
    times: &[f64],
    flux: &[f64],
    flux_err: &[f64],
    is_upper: &[bool],
    model: ParametricModel,
) -> f64 {
    let mut preds = vec![0.0; times.len()];
    eval_model_batch_into(model, params, times, &mut preds);

    let se_idx = model.sigma_extra_idx();
    let sigma_extra_sq = params[se_idx].exp().powi(2);

    let mut nll = 0.0;
    let n = times.len().max(1) as f64;

    for i in 0..times.len() {
        let pred = preds[i];
        if !pred.is_finite() { return 1e99; }

        let total_var = (flux_err[i] * flux_err[i]) + sigma_extra_sq + 1e-10;

        if is_upper[i] {
            let z = (flux[i] - pred) / total_var.sqrt();
            nll -= log_normal_cdf(z);
        } else {
            let diff = pred - flux[i];
            nll += (diff * diff / total_var) + total_var.ln();
        }
    }

    nll / n
}

pub fn laplace_stds(
    map_params: &[f64],
    times: &[f64],
    flux: &[f64],
    flux_err: &[f64],
    is_upper: &[bool],
    model: ParametricModel,
) -> Vec<f64> {
    let n = map_params.len();
    let (global_lower, global_upper) = crate::pso::pso_bounds(model, None, 1.0);

    let f0 = neg_log_likelihood(map_params, times, flux, flux_err, is_upper, model);

    let h_steps: Vec<f64> = (0..n)
        .map(|i| 1e-4 * (global_upper[i] - global_lower[i]).max(1e-6))
        .collect();

    let mut hessian = vec![vec![0.0f64; n]; n];
    let mut p_temp = map_params.to_vec();

    for i in 0..n {
        let hi = h_steps[i];

        for j in i..n {
            let hj = h_steps[j];

            let hij = if i == j {
                p_temp[i] = map_params[i] + hi;
                let fa = neg_log_likelihood(&p_temp, times, flux, flux_err, is_upper, model);

                p_temp[i] = map_params[i] - hi;
                let fb = neg_log_likelihood(&p_temp, times, flux, flux_err, is_upper, model);

                p_temp[i] = map_params[i];
                (fa - 2.0 * f0 + fb) / (hi * hi)
            } else {

                p_temp[i] = map_params[i] + hi; p_temp[j] = map_params[j] + hj;
                let fpp = neg_log_likelihood(&p_temp, times, flux, flux_err, is_upper, model);

                p_temp[i] = map_params[i] + hi; p_temp[j] = map_params[j] - hj;
                let fpm = neg_log_likelihood(&p_temp, times, flux, flux_err, is_upper, model);

                p_temp[i] = map_params[i] - hi; p_temp[j] = map_params[j] + hj;
                let fmp = neg_log_likelihood(&p_temp, times, flux, flux_err, is_upper, model);

                p_temp[i] = map_params[i] - hi; p_temp[j] = map_params[j] - hj;
                let fmm = neg_log_likelihood(&p_temp, times, flux, flux_err, is_upper, model);

                p_temp[i] = map_params[i]; p_temp[j] = map_params[j];
                (fpp - fpm - fmp + fmm) / (4.0 * hi * hj)
            };

            hessian[i][j] = hij;
            hessian[j][i] = hij;
        }
    }

    println!("  Hessian diag:");
    for i in 0..n {
        println!("    {}={:.3e}", model.param_names()[i], hessian[i][i]);
    }

    let mut final_stds = vec![f64::NAN; n];

    if let Some(cov) = invert_symmetric_pd(&hessian) {
        for i in 0..n {
            let var = cov[i][i];
            if var > 0.0 {
                final_stds[i] = var.sqrt();
            } else {
                println!("  ⚠️ non-positive var for {} ({:.3e})", model.param_names()[i], var);
            }
        }
    } else {
        println!("  ⚠️ invert_symmetric_pd returned None");
    }

    final_stds
}

fn invert_symmetric_pd(mat: &Vec<Vec<f64>>) -> Option<Vec<Vec<f64>>> {
    let n = mat.len();
    
    let mut a = mat.clone();
    let mut v = vec![vec![0.0f64; n]; n]; // eigenvectors
    for i in 0..n { v[i][i] = 1.0; }
    
    for _ in 0..100 * n * n {
        let mut max_val = 0.0;
        let mut p = 0;
        let mut q = 1;
        for i in 0..n {
            for j in i+1..n {
                if a[i][j].abs() > max_val {
                    max_val = a[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if max_val < 1e-12 { break; }
        
        let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if theta >= 0.0 {
            1.0 / (theta + (1.0 + theta * theta).sqrt())
        } else {
            1.0 / (theta - (1.0 + theta * theta).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = c*c*app - 2.0*s*c*apq + s*s*aqq;
        a[q][q] = s*s*app + 2.0*s*c*apq + c*c*aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..n {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c*arp - s*arq;
                a[p][r] = a[r][p];
                a[r][q] = s*arp + c*arq;
                a[q][r] = a[r][q];
            }
        }

        for r in 0..n {
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c*vrp - s*vrq;
            v[r][q] = s*vrp + c*vrq;
        }
    }
    
    let max_eigenvalue = (0..n).map(|i| a[i][i]).fold(0.0f64, f64::max);
    let floor = (max_eigenvalue * 1e-6).max(1e-12);
    let eigenvalues: Vec<f64> = (0..n).map(|i| a[i][i].max(floor)).collect();
    
    let mut inv = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                inv[i][j] += v[i][k] * (1.0 / eigenvalues[k]) * v[j][k];
            }
        }
    }
    
    Some(inv)
}